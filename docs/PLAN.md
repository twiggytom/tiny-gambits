# PLAN.md — Post-Training Methods for Chess Puzzle Solving

Research question: how do different post-training methods (SFT, GRPO with dense vs. sparse reward) affect a small LLM's ability to solve chess puzzles?

> **For Claude Code:** This file is the source of truth for the project. Everything under "Frozen Design Choices" is fixed — do not change these values without asking. Items under "Open Items" are set during the pilot and then frozen here.

---

## Frozen Design Choices

### Model & Training

| Setting | Value |
|---|---|
| Base model | `Qwen2.5-3B-Instruct` |
| Precision | 4-bit base weights (QLoRA) via Unsloth; compute in fp16 on T4, bf16 on L4 |
| LoRA | rank 16, alpha 32, dropout 0, bias none, all linear layers (q/k/v/o/gate/up/down) — identical for SFT and GRPO |
| Board representation | FEN |
| Move notation | UCI (e.g. `e2e4`, `e7e8q`) |
| Output | Moves only, no reasoning |
| Output cap | 16 tokens (output hitting the cap without a valid move = unparseable) |
| Output parsing | Strip whitespace, lowercase; entire output must be exactly one UCI move, otherwise unparseable. A UCI-shaped output that isn't a constructible move (same from/to square, e.g. `e4e4`) counts as **illegal** |

### SFT

- 1 epoch over the SFT split
- **One example per player move** (multi-move puzzles give several examples): 150,000 puzzles → 369,697 examples (nested `sft_50k`: 50,000 → 123,301). The target is the bare UCI move. Built by `src/sft_data.py` into `data/processed/`
- **Leakage rule (all training data, SFT and GRPO):** drop any training position whose first 4 FEN fields match any player-move position of a dev or test puzzle
- Run on Kaggle, single NVIDIA T4, fp16
- **Optimizer settings (all SFT runs):** effective batch 32 (16 per device × grad-accum 2), cosine schedule, 3% warmup, AdamW 8-bit (betas 0.9/0.999, eps 1e-8), weight decay 0, grad-norm clip 1.0, max sequence length 256, length grouping on; loss on the assistant move + `<|im_end|>` only. Steps: sft_5k 387, sft_15k 1,158, sft_50k 3,854, sft (150k) 11,554 (HF Trainer counts the trailing partial accumulation as a step). Seed 0. LR **2e-4** (set by the pilot sweep, Open Items). Code: `src/train_sft.py`, config `configs/sft.yaml`, runner `notebooks/kaggle_sft.ipynb`
- Every run pushes its **LoRA adapter only** to a private HF Hub repo `{user}/tiny-gambits-sft-{5k|15k|50k|150k}-lr{lr}`, plus the latest resumable checkpoint as `last-checkpoint/` every 100 steps. For eval, the adapter is merged into the 16-bit base locally
- Adapter is **merged** into the base model after training → this merged model is the starting point for all GRPO runs (only the final 150k model's merged copy is pushed to the Hub: **merged in bf16** (the base's storage dtype and the GRPO dtype on the L4), private repo `{user}/tiny-gambits-sft-150k-lr2e-4-merged-bf16`, with `merge_info.json` recording the adapter and base commits. On a T4, vLLM loads it as fp16. Before it is used for the pool filter or GRPO, it is checked against the fp16-merged dev eval (`src/compare_runs.py`; passed 2026-12-05: 498/500 identical, first moves 500/500). **This bf16-merged model is the SFT-only condition for all reported evals**, so condition 1 and the GRPO runs start from the same artifact (dev: 25.4% first-move / 9.8% full-solution))

### GRPO

| Setting | Value |
|---|---|
| Starting point | Merged SFT model (same checkpoint for every GRPO run) |
| Steps | 2,000 (final value confirmed by pilot) |
| Prompts per step | 8 (2,000 steps × 8 = 16,000 prompts = one pass over the 16,000-position pool) |
| Completions per prompt | 16 |
| Sampling | temperature **1.0**, top_p 1.0, top_k off (-1), min_p 0, repetition_penalty 1.0, presence/frequency penalty 0, max 16 tokens. Every parameter set explicitly (never the model's `generation_config.json`) and logged. Frozen 2026-12-05; the same settings drive the pool filter (`configs/grpo_pool.yaml`) |
| Checkpoints | Every 250 steps |
| Seeds | 2 per condition (seeds `1` and `2`) |
| Compute | Colab Pro, NVIDIA L4 (24 GB), bf16 |
| Trainer | TRL `GRPOTrainer` + Unsloth QLoRA (4-bit base, a fresh LoRA with the SFT settings on the merged SFT model); **completions sampled with vLLM colocated** in the same process (Unsloth `fast_inference`) (decided 2026-12-12). Code: `src/train_grpo.py`, config `configs/grpo.yaml`, env `requirements-grpo.txt` (= the SFT trainer stack + vllm 0.33.0; 0.34.0 can't be installed next to unsloth, see WRITEUP §6g.5) |
| KL penalty | **beta = 0** (no reference model) (decided 2026-12-12) |
| Batch | 128 completions per optimizer step (8 prompts × 16); micro-batch 32 × grad-accum 4 (throughput knob only) |
| Loss | **`dapo`** (TRL 1.15's default; token-level, normalized over the generation batch), `scale_rewards` group, ε 0.2 (TRL defaults) (frozen 2026-12-13) |
| Updates per generation batch (μ) | **1** (on-policy: one optimizer step per generation of 8 × 16), so optimizer steps = generation batches (frozen 2026-12-13) |
| LR schedule | **Constant with a 20-step linear warmup** (`constant_with_warmup`, `warmup_steps` 20); AdamW 8-bit (0.9/0.999, eps 1e-8), weight decay 0, grad clip 1.0 (frozen 2026-12-13) |
| LR | **1e-5** (frozen 2026-12-14 by the 500-step pilot's selection rule: step-500 dev first-move 25.0% / 25.6% / 25.2% for 3e-6 / 1e-5 / 3e-5, top two not separated (McNemar p = 0.89) → the lower of the two. All three were tied with the SFT model (25.6%)) |
| Still open | **Step count** (2,000 by default): on hold while further pilots (first: the 500-step dense-reward pilot) are run; frozen values may be revisited afterwards |

- **No checkpoint selection.** Every GRPO run uses the final checkpoint at the same step count.
- Intermediate checkpoints are used only for learning-curve plots.
- Training format: one position per prompt, one move per completion. Multi-move puzzles are split into one training position per player move.

### Rewards

| Reward | Definition |
|---|---|
| Stockfish (dense, continuous) | Checked in order (frozen 2026-12-12): illegal/unparseable → -1; the solution move → 1; **any checkmating move → 1**; a move that **ends the game in a draw** (stalemate, insufficient material, 75-move rule) → **0**; none of these use the engine. Otherwise `r = 1 + 2 · min(0, wp(model move) − wp(solution move))` in [-1, 1], `wp` = engine win probability for the model's side (see Stockfish), reference = the **puzzle solution move** (a move at least as good scores 1). Repetition draws can't be detected (positions are bare FENs) |
| Binary (sparse, discrete) | 1 if the move is the solution move **or any checkmating move**, 0 for any other legal move, -1 if illegal/unparseable (frozen 2026-12-12) |
| Binary 0/1 (sparse, discrete, no format penalty) | Identical to Binary except **illegal/unparseable → 0** (added 2026-12-13), so every output that isn't correct scores 0. Code: `binary01_reward` (reuses `binary_reward`, overrides only the illegal case); value `reward.binary01_illegal` |
| Illegal / unparseable | **-1** under the Binary and Stockfish rewards (frozen 2026-12-12), **0** under Binary 0/1. Code: `src/rewards.py` (`binary_reward`, `stockfish_reward`); values in `configs/rewards.yaml` `reward:` |

### Stockfish

- Run locally via `python-chess` (no external APIs)
- **Stockfish 19** (frozen 2026-12-12), official `sf_19` release `stockfish-linux-x86-64-universal.tar.gz` (sha256 `9defc0d4…611f`), the same binary on Colab and Kaggle; macOS universal build for local tests. Pinned in `src/stockfish.py` (`python -m src.stockfish --install`); local bench signature 2,497,913 nodes
- `Threads=1` everywhere (frozen 2026-12-12). Hash per use (decided 2026-12-12): **256 MB** for the pre-computed solution wp and the node-limit pilot, **16 MB** for live GRPO. Profiles `solution` / `pilot` / `live` in `configs/rewards.yaml`
- **wp(solution move) is pre-computed once** for all 16,000 GRPO-pool positions at **2,000,000 nodes** / 256 MB on the Mac (`src/solution_wp.py`; committed `results/stockfish/pool-solution-wp-2m/solution_wp.jsonl`). The node-limit pilot and both live GRPO conditions use these stored values; during GRPO only the model's move is searched
- Live model moves: **fixed node count, 250,000 nodes** / 16 MB (frozen 2026-12-12 from the node-limit pilot: 10k had a reward sign flip and 11 errors > 0.5; 250k had the lowest error, MAE 0.0044 vs. 10M, and the best agreement on the mid-range rewards where dense differs from binary, Spearman 0.86; ≈ 1.9 s of engine time per GRPO step on the Colab L4, ≈ 1.1 h per 2,000-step run; `configs/rewards.yaml` `live.nodes`). The two moves therefore get **different node budgets** (2M vs. N); accepted by the user 2026-12-12, and the pilot measures the bias (a good alternative scored at N vs. 2M)
- **Node-limit pilot (designed 2026-12-12):** 38 pool positions per band (**304**), drawn uniformly at random (seed 0) from pool positions with ≥ 1 distinct legal wrong move among their 16 screen samples (`data/splits/node_pilot_304.txt`). Wrong moves = distinct `wrong` screen samples (≈ 4.3 per position); wrong moves that end the game in a draw are excluded (fixed reward 0). **Reference:** the solution and every wrong move at **10M nodes / 256 MB**; true reward `1 + 2·min(0, wp_10M(move) − wp_10M(solution))`. **Candidates:** each wrong move at **10k / 50k / 100k / 250k nodes / 16 MB**, reward computed against the **10M solution value** (isolates the move-search error). The 2M anchor is checked against the 10M solution value. **Accuracy runs locally** on the Mac (`src/node_pilot.py`, parallel engines, results in `results/stockfish/node-pilot/`); **timing runs on a Colab L4 runtime** (`notebooks/colab_sf_timing.ipynb` → `src/sf_timing.py`: bench check vs. the Mac, 200 searches per candidate with one engine per vCPU, vCPU count recorded, then disconnect). N = 250k was picked from these results on 2026-12-12 (see Live model moves)
- **Colab check before every GRPO session:** the Linux binary's `bench` signature must equal the Mac's (2,497,913), and `python -m src.solution_wp --verify` re-searches 50 fixed pool positions at 2M nodes / 256 MB and requires identical W/D/L
- **Win probability = the engine's own WDL** (`UCI_ShowWDL=true`), expectation `W + D/2`, from the side to move = the model's side (changed 2026-12-12 from python-chess's `score.wdl(model="sf")` re-implementation)
- **Restricted root search:** each move (model's and solution) is scored by searching the puzzle position with `searchmoves` = that move only, so both share the root and side to move
- Every search starts from a cleared hash (`ucinewgame`) on a bare FEN (no move history): a result depends only on (FEN, move, nodes), deterministic and order-independent
- **Cache evaluations** keyed by (FEN, move) — many of the 16 completions repeat

### Compute & Hardware

| Platform | Hardware | Used for |
|---|---|---|
| Kaggle (free) | 2× NVIDIA T4 (16 GB each) | SFT, GRPO pool difficulty filtering, all evaluation |
| Colab Pro | 1× NVIDIA L4 (24 GB) | GRPO runs only |
| CPU (both platforms) | — | Stockfish |
| Hugging Face Hub | — | Storing LoRA adapters and moving them between platforms |

**Hardware rules:**

- **GRPO always runs on the L4.** It fits 3B QLoRA GRPO with 16-token outputs comfortably, supports bf16, and costs far fewer compute units per hour than an A100. All 6 GRPO runs use the same GPU type.
- **A100 is a fallback only** (if the L4 is unavailable for an extended period). If used, record it for that run.
- **SFT uses one T4.** Unsloth trains on a single GPU; the second T4 is free for running filtering or eval jobs in parallel.
- **T4 has no bf16** → SFT and Kaggle inference use fp16. GRPO on the L4 uses bf16.
- **Evaluation:** run one eval job per T4 in parallel (e.g., two models at once).
- **No TPUs.** Unsloth, bitsandbytes, and vLLM require NVIDIA GPUs (CUDA).
- Run `!nvidia-smi` at the start of every session and log the GPU name with each run.

---

## Data

Source: Lichess puzzle database (`Lichess/chess-puzzles` on Hugging Face, CC0), pinned to revision `461725966ea46898ec6481372a6326de3281bfbd` (6,157,341 puzzles). Pipeline: `src/data.py`, config `configs/data.yaml`, seed `0`.

### Columns Used

| Column | Role |
|---|---|
| `PuzzleId` | Tracing results; saved ID lists per split |
| `FEN` | Input. Position **before** the opponent's setup move |
| `Moves` | Target. UCI solution line; **the first move is the opponent's setup move** |
| `Rating` | Stratifying splits; rating-band analysis |
| `Themes` | Per-theme analysis (test set only) |
| `GameId` | Game ID (part before the first `/` or `#`) used to split by game. In this revision every game has exactly one puzzle |
| `RatingDeviation`, `NbPlays`, `Popularity` | Quality filtering only, then dropped |

### Preprocessing (in order)

1. **Quality filter:** RatingDeviation < 100, NbPlays > 300, Popularity > 0 (3,176,257 remain)
2. **Deduplicate** on the first four FEN fields (piece placement, side to move, castling, en passant), ignoring move counters, for **both** the raw `FEN` and the prompt position (after the setup move). Keep the most-played puzzle (3,158,250 remain)
3. **Split by game:** all puzzles from the same game go into the same split. Splits are drawn per rating band from one seeded shuffle, in the order test → dev → GRPO candidates → SFT
4. **Apply the setup move:** the prompt position is `FEN` after playing the first move in `Moves`; the model's first move is the second move in `Moves`

### Splits

All splits are disjoint. Save the list of PuzzleIds for each split to disk.

| Split | Size | Sampling |
|---|---|---|
| SFT | 150,000 | 18,750 per rating band; nested subsets `sft_50k` (= the original 50k split, identical ids), `sft_15k`, `sft_5k`. Raised from 50,000 on 2026-11-26: test, dev, GRPO candidates and the nested subsets are unchanged |
| GRPO pool | 16,000 **positions** | **2,000 kept positions per rating band**, filtered by difficulty (see below). The pool unit is the position, not the puzzle (decided 2026-12-11; raised from 8,000) |
| Dev | 500 | Evenly across bands (63 × 4 lower, 62 × 4 upper); pilot, sanity checks, tuning |
| Test | 2,000 | 8 rating bands × 250; **touched only for final evaluation** |

**GRPO pool filtering:** draw 40,000 candidates (5,000 per rating band; `data/splits/grpo_candidates.txt`), split each into one position per player move (leakage rule applied), sample the SFT model (`…-merged-bf16`) 16 times per position with the GRPO sampling settings, and keep positions it solves **sometimes but not always**. The **filter unit is the position** (1–15 of 16 samples correct, where correct = solution move or any mate; decided 2026-12-05); puzzle-level yield is reported too. **Full screen (decided 2026-12-11):** the first **1,500 candidates per band** (12,000 puzzles: the pilot's 250 plus 1,250 more per band; ≈ 29k positions). From the kept positions, draw **2,000 per band = 16,000 positions** for the pool: the cap counts positions, not puzzles. The keep rule stays at **1–15 of 16** (positions solved only 1/16 are kept; confirmed 2026-12-11 after the pilot). The pilot's yield projects ≈ 2,350 kept positions in band 0 (the lowest-yield band) up to ≈ 3,170 in band 7, so every band clears 2,000. The remaining 28,000 candidates (puzzles 1,501–5,000 per band) are not screened. The screen ids are saved as `data/splits/grpo_screen_12k.txt` (a per-band prefix of the candidates; the pilot's 250 per band are re-screened in the same run). **Pool draw (decided 2026-12-11):** within each band, 2,000 of the kept positions are drawn **uniformly at random without replacement, seeded** (several positions of one puzzle may be drawn); if any band has fewer than 2,000 kept positions, the draw stops and the fix is decided then. The pool is saved as `data/splits/grpo_pool.txt` (one `PuzzleId:ply` per line; draw: `src/grpo_pool_draw.py`, config `pool:` block). The same filtered pool is used for both reward conditions. Record the pool's rating distribution. Code: `src/grpo_pool.py`, config `configs/grpo_pool.yaml`, runner `notebooks/kaggle_grpo_pool.ipynb` (Kaggle T4, vLLM; the bf16 model runs as fp16 there).

**Pool-yield pilot (2026-12-05):** before the full 40k run, the filter runs on the first 250 candidates per band (2,000 puzzles, 4,870 positions; `data/splits/grpo_pilot_2k.txt`, a per-band prefix of the candidates, so a stratified random subset) to measure yield by rating band and decide which bands the pool covers. Every position is seeded from `(seed, PuzzleId, ply)`, so the full run gives the pilot positions the same samples (up to GPU batch numerics) and the pilot results carry over.

> Limitation: this filter removes always-failed puzzles, which is where dense reward should have its biggest advantage, so results may understate the Stockfish reward's benefit. (Alternative considered: keep always-failed puzzles.)

**Theme coverage:** pick ~8–10 themes to analyze (e.g. fork, pin, mateIn1, mateIn2, discoveredAttack, sacrifice). Each must appear in ≥100 test puzzles; otherwise drop the theme (the test set is not topped up). `backRankMate` (38) and `hangingPiece` (83) are dropped. Test-set counts for the rest: fork 256, mateIn2 213, sacrifice 197, mateIn1 167, pin 129, discoveredAttack 128; other eligible tactical themes: kingsideAttack 164, advancedPawn 136, defensiveMove 126, attraction 112.

---

## Independent Variable

**Post-training technique** (1 SFT run + 6 GRPO runs → 7 evaluated models; condition 4 added 2026-12-13):

| # | Condition | Runs |
|---|---|---|
| 1 | Base + SFT | 1 |
| 2 | Base + SFT + GRPO, Stockfish reward (dense) | 2 seeds |
| 3 | Base + SFT + GRPO, binary reward (sparse) | 2 seeds |
| 4 | Base + SFT + GRPO, binary 0/1 reward (sparse, illegal = 0) | 2 seeds |

Conditions 3 vs. 4 differ only in the reward for illegal/unparseable outputs (−1 vs. 0), so their comparison isolates the effect of the format penalty. Compute (WRITEUP §6g.6): ≈ 2.5 L4-h per binary-type run, ≈ 3.7 h per dense run, ≈ 95 CU for all 6 runs + the 500-step pilot at an assumed 4.8 CU/h.

The base instruct model (zero-shot) is not evaluated.

## Controlled Variables

Held constant across all conditions: model, LoRA settings, data splits, GRPO steps, prompts and completions per step, output cap, Stockfish version and node limit, prompt template, decoding settings.

---

## Evaluation

- **Protocol: interactive.** Model plays a move → opponent's reply from the solution is applied → repeat until the puzzle ends. Any checkmating move is accepted at any point in the puzzle and ends it as solved.
- **Decoding:** greedy (temperature 0)
- **Prompt template (v1, `src/prompts.py`):** one fixed template for all evaluated models (SFT and all GRPO runs), applied with Qwen's chat template
  - System: `You are a chess engine. Reply with a single move in UCI notation.`
  - User: `Position (FEN): {fen}` / `You are playing {White|Black}. Find the best move.` / `Answer with only the move in UCI notation (e.g. e2e4, e7e8q).` (three lines)
- **Compute:** Kaggle, 2× NVIDIA T4 (one eval job per GPU), vLLM, fp16
- **Harness:** `src/evaluate.py` (config `configs/eval.yaml`). Batched interactive loop (one generate call per ply across all active puzzles). It saves `puzzles.jsonl` (per puzzle, with every model move), `metrics.json` and `run_info.json` to `results/{run_name}/{split}/`, and **these are committed**. `results/raw/` is ignored scratch space
- **Test-set guard:** `--split test` is refused unless `--final` is passed

### Dependent Variables

1. First-move accuracy
2. Full-solution accuracy (every player move correct)
3. Illegal / unparseable rate: **per model move** (illegal or unparseable outputs ÷ all model moves attempted); the first-move-only rate is also reported
4. Accuracy by rating band
5. Accuracy by tactical theme
6. Stockfish win-probability evaluation of the model's moves (average centipawn loss as secondary). Computed **post hoc** from the saved per-move records (position + move), so models aren't re-run
7. GRPO learning curves (reward and dev accuracy every 250 steps)

### Statistics

- Bootstrap confidence intervals on all metrics
- McNemar's test for pairwise comparisons between models (same test puzzles)

---

## Hypotheses

Write these down **before** running the main experiment. Draft:

- H1: SFT + GRPO outperforms SFT alone.
- H2: Stockfish (dense) reward outperforms binary (sparse) reward, with the largest gap at higher rating bands.
- H3: Dense reward produces faster-rising learning curves than sparse reward.
- H4 (condition 4 vs. 3): **to be written by the user before the main runs** (open item).

---

## Pilot Phase (before main runs)

0. Kaggle bring-up: run the eval harness (vLLM, T4, fp16) on dev with the untrained `Qwen2.5-3B-Instruct` as an environment smoke test only (results in ignored `results/raw/`, not a reported condition)
1. SFT learning-rate sweep at **3B** on `sft_5k`: LR ∈ {1e-4, 2e-4, 5e-4}, picked by dev first-move accuracy (full-solution accuracy as tiebreak)
2. SFT data-scaling curve at **3B**: 5k / 15k / 50k / 150k at the chosen LR, evaluated on dev. The **150k** run **is** the final SFT model (condition 1); no separate main SFT run. (Changed 2026-11-26 from 50k: 50k reached only 16.2% dev first-move / 5.6% full-solution with the curve still rising, and a weak SFT model risks an under-filled, easy-skewed GRPO pool)
3. SFT sanity checks on dev
4. 20-step GRPO timing test at 3B on the L4 (check compute units used per hour in Colab's resource monitor). Built 2026-12-12: `notebooks/colab_grpo_timing.ipynb` runs `src.train_grpo` for 20 steps with the **dense reward** (250k nodes, Stockfish on one engine per vCPU), logging wall time per step split into reward time and the rest; the binary-reward step is estimated as step time minus reward time. It also runs the pre-session Stockfish check (`solution_wp --verify`). **Done 2026-12-13:** 6.64 s per dense step (2.21 s Stockfish) on the L4, so ≈ 3.7 h per dense and ≈ 2.5 h per binary 2,000-step run (WRITEUP §6g.6)
5. 500-step GRPO LR pilot (designed 2026-12-13) → set the GRPO LR and the final step count. **Binary −1/0/1 reward only** (the chosen values apply to all GRPO conditions); LR ∈ {3e-6, 1e-5, 3e-5}, 500 steps each, **seed 0** (same prompt order for every LR), loss `dapo`, μ 1, constant LR with 20 warmup steps. Adapters pushed every 250 steps; greedy vLLM dev eval (500 puzzles) at steps 250 and 500, in-session on the Colab L4 (bf16). **Selection:** highest step-500 dev first-move accuracy; if the top two are not separated (exact McNemar p ≥ 0.05), the lower LR; full-solution accuracy as the next tiebreak; training reward, illegal rate and grad norm are diagnostics. **Step count:** keep 2,000 unless the chosen LR's dev accuracy clearly peaks and falls by step 500, or collapse / rising illegal outputs appear. One Colab session for all 3 LRs (`notebooks/colab_grpo_pilot.ipynb`, ≈ 2.5 h). **Result (2026-12-14):** LR frozen at 1e-5 by the rule, but every LR tied with SFT on greedy dev while the sampled training reward rose. **Follow-up diagnostics before the step count is set** (`notebooks/colab_grpo_diagnostics.ipynb`): greedy first-move accuracy of the SFT model vs. the step-500 lr-1e-5 checkpoint on all 16,000 pool positions, split into the 4,000 seen in training vs. 12,000 unseen (memorization vs. generalization vs. sharpening); and a 500-step lr-1e-5 re-train (seed 0, same prompt order) that logs every group's outcome, to break the zero-advantage groups down into all-correct / all-wrong (legal) / all-illegal over training. **Diagnostics result (2026-12-14):** memorization-like greedy change (seen +3.2, unseen −1.4 points) and 60% zero-std groups by step 500 (32% all-wrong). **Next, more pilots before the step count or any frozen value is revisited:** (a) a 500-step **dense-reward pilot** with every frozen GRPO setting, seed 0 (same prompt order), Hub checkpoints every 250 steps, greedy dev eval at 250 / 500, and the same seen/unseen pool analysis at step 500 plus a head to head vs. the binary step-500 model (`notebooks/colab_grpo_dense_pilot.ipynb`). **Dense pilot result (2026-12-15):** dev 25.2% (= SFT and binary); pool seen +5.0 / unseen −0.6 points vs SFT, +1.1 vs binary; 57% zero-std groups by step 500, and the dense reward rescues only 2–4% of groups (wrong moves nearly always score −1, like illegal ones). (b) **Sampled-moves test (2026-12-15):** both pilots re-trained once (500 steps, seed 0, frozen settings) with every group's sampled moves logged, to tell whether all-wrong groups are one repeated wrong move or many different ones (`notebooks/colab_grpo_moves.ipynb`). **Result (2026-12-15):** mostly one repeated wrong move (16/16 identical in 41–45% of all-wrong groups, most frequent move 82% of samples, usually SFT's own greedy move); distinct moves per group fall from 7.2 to 2.2 over 500 steps, so the limiting factor is lost sampling diversity, not reward shape. (c) **Diversity ablations (2026-12-15):** four 500-step runs (in sequence on one L4), seed 0, full evals, each one change vs. the binary −1/0/1 pilot: binary 0/1 reward; KL beta 0.04; sampling temperature 1.2; 32 completions per prompt (8 prompts per step). Frozen values (beta 0, temperature 1.0, 16 completions) stay unless the user decides otherwise after these results (`notebooks/colab_grpo_ablations.ipynb`). **Result (2026-12-16):** no diversity fix stops the narrowing (2.3–2.4 distinct moves per group at step 500) or improves unseen positions; dev ties SFT for all; binary 0/1 beats binary −1/0/1 on the pool by +0.9 points (p 3e-4), like dense. (d) **Diversity ablations round 2 (2026-12-16):** 500 steps, seed 0, full evals, vs. the binary −1/0/1 pilot: KL beta 0.3; entropy bonus 0.03 (TRL `entropy_coef`, supported by Unsloth); all combined (temperature 1.2 + beta 0.3 + entropy 0.03 + 32 completions). Frozen values unchanged; `entropy_coef: 0.0` now explicit in `configs/grpo.yaml` (`notebooks/colab_grpo_ablations2.ipynb`)
6. Set the open items below, then freeze them in this file

## Open Items

- [x] SFT learning rate: **2e-4** (frozen 2026-11-25). The sft_5k sweep (1e-4 / 2e-4 / 5e-4) could not separate the LRs on dev: first-move 0.2% / 0.6% / 0.8%, all below the random-legal baseline, McNemar p ≥ 0.375 for every pair, full-solution 0 for all. The first-move rule was therefore uninformative; 2e-4 was chosen for the lowest training loss (1.31 vs 1.36 / 1.37, mean of the last 10 logged) and the most varied outputs (49 distinct first moves vs 10 / 25). Set in `configs/sft.yaml` `lr`
- [x] GRPO learning rate: **1e-5** (frozen 2026-12-14). 500-step pilot on the binary reward, LR ∈ {3e-6, 1e-5, 3e-5}: step-500 greedy dev first-move 25.0% / 25.6% / 25.2%, top two not separated (exact McNemar p = 0.89), so the rule picks the lower of the two (1e-5). None differs from the SFT model (25.6%, every p ≥ 0.08), while sampled training reward rose 0.07 → 0.33. Loss `dapo`, μ 1 and the schedule were frozen 2026-12-13. The final step count is still open (diagnostics first)
- [ ] H4 hypothesis for condition 4 (binary 0/1 vs. binary −1/0/1)
- [x] Stockfish node limit: **250,000 nodes** for the model's move, 16 MB hash (frozen 2026-12-12; solution wp pre-computed at 2M)
- [x] Stockfish version: **19** (frozen 2026-12-12), Threads 1, Hash 16 MB, engine WDL
- [x] Rating band boundaries: `<1000, 1000–1200, 1200–1400, 1400–1600, 1600–1800, 1800–2000, 2000–2200, ≥2200` (8 bands)
- [x] Illegal-move penalty value: **-1** under both rewards (frozen 2026-12-12)
- [ ] Final list of analyzed themes
- [x] Prompt template text: v1, see Evaluation → Prompt template

---

## Stack

- `chess` (python-chess): board logic, legality, UCI parsing, Stockfish control
- `unsloth`, `trl`, `transformers`, `peft`, `datasets`: training
- `vllm`: GRPO sampling and evaluation
- `pandas`, `scipy`, `statsmodels`: data prep and statistics
- Weights & Biases: training curves + dev metrics for every run (project `tiny-gambits`)
- Hugging Face Hub: private repos for adapters and resumable checkpoints
- Secrets (`HF_TOKEN`, `WANDB_API_KEY`) are read from environment variables only; notebooks copy them from Colab/Kaggle secrets into the environment, never hardcode them

## Rules for Development

- Never use the test set during development, tuning, or debugging — use dev.
- Never change a frozen value without updating this file.
- Push every adapter to the Hugging Face Hub immediately after training.
- Checkpoint often; Colab sessions disconnect.
- Disconnect Colab runtimes when idle; idle GPUs still use compute units.
