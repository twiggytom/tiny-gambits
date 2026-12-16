# CLAUDE.md

Research project comparing post-training methods (SFT vs. SFT + GRPO with Stockfish reward vs. SFT + GRPO with binary reward (−1/0/1) vs. SFT + GRPO with binary 0/1 reward (illegal = 0)) for solving Lichess chess puzzles with `Qwen2.5-3B-Instruct`.

## How we work: component by component

This project is built **one component at a time**: data pipeline → chess utils / rewards → SFT → GRPO → eval harness → analysis. Don't one-shot the whole project or scaffold components that weren't asked for. Finish, test, and agree on the current component before starting the next.

## Log everything in `docs/WRITEUP.md`

`docs/WRITEUP.md` is the user's local-only (gitignored) notes file for the final writeup. **After finishing any decision or action, record it there before ending the turn:**

- **Decisions** (a value chosen, an open item settled, a plan change, a design choice): add a row to the *Design decision log* with the date, the decision, and the rationale.
- **Actions** (a component built, a pipeline run, a test or validation done, an experiment or training run): add or update that component's section, or *Testing and validation*, with what was done, the exact numbers and results, config/seed/versions, and anything surprising.
- Keep *Known limitations*, *Open items and next steps*, *Reproducibility*, and the "Last updated" date current.
- Write in enough detail to be lifted into the writeup directly: real counts and tables, not summaries like "it worked". Report failures and caveats too.
- If the file is missing, recreate it with the same section structure and say so.

## Starting a session (context is cleared often)

Read `docs/WRITEUP.md` → *Open items and next steps* (and the latest component section, e.g. §6a *Pilot plan*) to see where things stand before doing anything. The user usually commits and pushes themselves, so check `git status` before offering to.

## When to read `docs/PLAN.md`

`docs/PLAN.md` is the full experimental design and the source of truth. Read it:

- At the start of work on a **new component** (data pipeline, rewards, SFT, GRPO, eval harness, analysis)
- Before touching anything that sets an experimental value (model, LoRA, splits, steps, rewards, decoding, prompt template)
- When unsure whether a choice is already decided

For routine edits within a component you've already read the plan for, you don't need to re-read it.

**Much of the experimental design is still tentative or unspecified.** Whenever something needs specification or clarification (a value isn't in the plan, the plan is ambiguous, or a choice would affect results), ask before deciding. Don't fill gaps with your own assumptions.

## Rules that apply to every change

- **Never use the test set** during development, tuning, or debugging. Use the dev split.
- **Never change a frozen value** from `docs/PLAN.md` without asking first. If a value is changed or an open item is decided, update `docs/PLAN.md` in the same change.
- **Apply the setup move.** A puzzle's `FEN` is the position *before* the opponent's move; the first move in `Moves` must be played before prompting. The model's first move is the second move in `Moves`.
- **Moves are UCI** (`e2e4`, `e7e8q`). Any checkmating move counts as correct at any point in a puzzle (ends it as solved).
- **Everything seeded.** Any script with randomness takes a `--seed` argument.
- **Never hardcode secrets.** Read `HF_TOKEN` and `WANDB_API_KEY` from environment variables / Colab and Kaggle secrets.

## Code conventions

- Logic lives in importable Python modules under `src/`. Notebooks are thin runners for Colab/Kaggle: install, import, call, log.
- Code must run on both platforms: Kaggle (T4, fp16) and Colab (L4, bf16). Don't hardcode GPU type or precision; detect or pass as config.
- Configs (hyperparameters, paths) go in config files, not scattered in code.
- Chess logic (setup move, move parsing, legality, rewards, solution checking) must have `pytest` tests. These are the easiest places to introduce silent bugs.
- Use `python-chess` for all board logic. Don't hand-roll move parsing or legality checks.
- Save split PuzzleId lists to `data/splits/`; downstream code loads splits from these files rather than re-sampling.

## Hard-won gotchas (keep these in mind)

- **Precision:** pick bf16 vs fp16 by compute capability (`src.evaluate.dtype_for_capability`: ≥ 8.0 → bf16). **Never use `torch.cuda.is_bf16_supported()`**: it returns True on a T4 (emulated bf16), and vLLM then refuses to start. Reuse this helper in SFT/GRPO.
- **Never inherit a model's `generation_config.json`.** Qwen2.5-Instruct ships `temperature 0.7, top_p 0.8, top_k 20, repetition_penalty 1.05`, and HF `generate()` applies the repetition penalty even with `do_sample=False`. This broke HF greedy decoding on 5/20 puzzles. Eval: the HF backend uses `greedy_generation_config()`; vLLM uses explicit `SamplingParams`. **GRPO sampling and the GRPO pool filter must set every sampling param explicitly** (temperature, `top_p=1`, top_k off, `repetition_penalty=1`) and log them, including inside TRL's generation config.
- **vLLM is the only backend for reported evals.** HF is for local CPU checks and parity tests. After the fix, parity was 20/20 vs vLLM for the untrained 3B model.
- **Debug locally before burning GPU time.** The Mac has 24 GB RAM, and `Qwen/Qwen2.5-3B-Instruct` (+ 0.5B, a tiny test Qwen) is in the local HF cache. 3B in fp32 on CPU is fine for logit/argmax checks on ~20 prompts.
- **Stockfish (`src/stockfish.py`):** win probability is the engine's own WDL (`UCI_ShowWDL`) expectation W + D/2 for the side to move, from a search restricted to the move (`root_moves`) in the pre-move position; every search clears the hash (`game=object()` → `ucinewgame`) on a bare FEN so results are deterministic and order-independent. Install the pinned binary with `python -m src.stockfish --install` (engine tests skip without it). Puzzle positions are nearly always winning (wp(solution) ≈ 1).
- **GRPO LR pilot (PLAN pilot step 5), done 2026-12-14:** LR frozen at **1e-5**, but all 3 LRs tied with SFT on greedy dev (25.6%) while sampled training reward rose 0.07 → 0.33 (suspected sharpening); step count on hold. Diagnostics (`src/grpo_diagnostics.py`): memorization-like greedy change, 60% zero-std groups by step 500 (32% all-wrong). Next: more pilots, first a 500-step dense pilot (`notebooks/colab_grpo_dense_pilot.ipynb`, seed 0); frozen values may be revisited after. Design: binary reward, LR ∈ {3e-6, 1e-5, 3e-5}, 500 steps, seed 0; loss `dapo`, μ 1, constant LR with 20 warmup steps are frozen. Local CPU smoke of save/resume: `--backend hf-cpu --offline --model trl-internal-testing/tiny-Qwen2ForCausalLM-2.5 --reward binary --max-steps 4 --save-steps 2 --limit 64` (then `--resume-from <out>/trainer/checkpoint-2`), via the scratch Triton stand-in runner.
- **TRL 1.15 GRPO needs Triton** (fused log-prob kernel, Linux only), so `src.train_grpo --backend hf-cpu` crashes on the Mac with `'NoneType' object has no attribute 'apply'`. For a local smoke test, patch `trl.trainer.utils._ChunkedLogProbFunction` with a pure-torch stand-in from a scratch runner. Don't put it in the repo. The `EnginePool` must be shut down with `terminate()`: workers never exit on their own while a python-chess engine thread is alive.
- **Reference numbers (dev):** untrained 3B = 0% first-move accuracy (it emits `d5`/`d7d6` regardless of board); random legal move ≈ 5.0%. A trained model should be far above 5%.

### Kaggle workflow

- Notebooks are thin runners: clone the public repo at a pinned `COMMIT` (Kaggle only sees **pushed** code), `nvidia-smi`, install pins, read secrets via `kaggle_secrets`, call `python -m src....`.
- **Run every shell command through the notebook's `run()` helper** (streams output, raises on nonzero exit), never `!cmd`. A failed `!cmd` doesn't stop the notebook, so later cells fail with misleading errors.
- Eval env pins live in `requirements-gpu.txt` (vllm 0.34.0, torch 2.14.0, transformers 5.20.2, tokenizers 0.23.3). Install them on top of the Kaggle image, not `requirements.txt`: Kaggle's pandas 2.3.3, numpy 2.1.3 and pyarrow 23 differ from the local pins and work fine. Kaggle runs Python 3.13.
- pip resolver warnings about unrelated preinstalled packages (gradio, litellm, cudf, ydata-profiling, google-adk) are expected and harmless.
- **Known conflict for training:** after the vLLM install, `datasets 4.8.5` wants `huggingface-hub<2.0` but gets 2.4.0. TRL needs `datasets`, so the SFT/GRPO notebooks need their own resolved install and pins (don't reuse the eval env blindly).
- Results come back as a zip that the user downloads from Kaggle's Output panel (`/kaggle/working/`) and hands over as a local path. Unzip it into `results/{run_name}/{split}/`. Each run's `run_info.json` must show the expected GPU and dtype (T4 → float16).

## Repo structure (tentative — update as built)

```
docs/PLAN.md          # full experimental design
docs/WRITEUP.md       # local-only writeup notes (gitignored); update after each component
src/
  data.py             # loading, quality filters, dedup, splitting by game
  prompts.py          # the single fixed prompt template
  sft_data.py         # SFT examples (one per player move) + dev/test leakage filter
  chess_utils.py      # setup move, UCI parsing, legality, solution checking
  stockfish.py        # engine wrapper (pinned SF 19 install, analyse_move / win_prob, cache, bench), engine_settings(profile)
  solution_wp.py      # pre-compute wp(solution) for the 16k GRPO pool at 2M nodes (resumable, multiprocess); --verify (run on Colab before GRPO)
  node_pilot.py       # node-limit pilot, local: --build-input (304 positions) / --run (10M ref + candidates, resumable) / --analyze
  sf_timing.py        # Colab L4 timing: bench check vs. Mac + 200 searches per candidate, one engine per vCPU
  rewards.py          # binary_reward (1 solution/any mate, 0 other, -1 illegal), binary01_reward (same, illegal = 0) and stockfish_reward (-1 illegal, 1 solution/mate, 0 game-ending draw, else 1 + 2·min(0, Δwp)); no engine call for terminal moves
  train_sft.py        # SFT (Unsloth QLoRA on GPU / peft on CPU), completion-only loss, Hub checkpoints, merge
  project_compute.py  # project Kaggle GPU-h for the other SFT splits from one measured run
  merge_adapter.py    # merge a (Hub) adapter into the 16-bit base for eval without retraining; --push uploads {run}-merged-{bf16|fp16}; GRPO: --config configs/grpo.yaml (base = the merged SFT model) --subfolder checkpoints/step-N
  compare_runs.py     # puzzle-by-puzzle output comparison of two eval runs (precision / backend / determinism checks)
  wandb_log.py        # attach dev metrics to the W&B run that trained the model
  grpo_pool.py        # GRPO pool difficulty filter: 16 samples/position (frozen GRPO sampling), keep 1–15/16 correct; per-band yield summary; --ids-only
  grpo_pool_draw.py   # draw the pool from a screen: 2,000 kept positions per band (seeded) -> data/splits/grpo_pool.txt
  train_grpo.py       # GRPO: TRL GRPOTrainer + Unsloth QLoRA, vLLM colocated; dense reward on a parallel Stockfish pool (two passes over stockfish_reward); vLLM sampling-param guard; per-step timing + reward cases + prompt ids; --hub (checkpoints every 250 → last-checkpoint/ + kept checkpoints/step-N/), --resume auto, --wandb; run names grpo[-pilot]-{reward}-lr{lr}-s{seed}; groups.jsonl = per step and prompt the 16 completions' cases + class (all_correct / all_wrong / all_illegal / zero_std_other / mixed; since 2026-12-14) + moves = {sampled move: n, case, reward} (since 2026-12-15); ablation overrides --beta / --temperature / --num-generations / --entropy-coef (recorded as `overrides`, checked against the built GRPOConfig; prompts per step fixed, grad_accum adjusted)
  grpo_pilot_analyze.py # 500-step LR pilot: table per LR × step, exact McNemar, selection rule (top step-500 first-move; top two not separated → lower LR), step-count flags, prompt-order check → results/grpo-pilot/summary.json, curves.csv
  grpo_diagnostics.py # pilot follow-up: greedy-pool (greedy first move on all 16k pool positions, dev-eval decoding) for SFT vs the step-500 lr-1e-5 checkpoint; analyze = seen (4k trained) vs unseen (12k) McNemar → memorization / generalization / sharpening pattern, per-50-step windows (sampled training solve vs screen vs greedy), zero-std group breakdown from groups.jsonl (+ binary_zero_std / signal_beyond_binary) → results/grpo-pilot/diagnostics/; --out dense --compare <label> for the dense pilot (→ diagnostics/dense/, head to head vs. the binary model); moves --runs run:greedy,... = distinct sampled moves per group / mode share / mode == greedy output → diagnostics/moves/
  evaluate.py         # batched interactive eval harness, metrics, saved per-puzzle results (vLLM / HF backends)
  analysis.py         # bootstrap CIs, McNemar, plots
configs/              # one config per run (data.yaml = data pipeline, eval.yaml = eval harness, sft.yaml = SFT (all scales; frozen LR), grpo_pool.yaml = pool filter + frozen GRPO sampling params + pool draw, rewards.yaml = Stockfish 19 + profiles solution (2M nodes, 256 MB) / pilot (256 MB) / live (250k nodes, 16 MB; frozen) + reward values, grpo.yaml = GRPO (beta 0, entropy_coef 0, 8×16 per step, loss dapo / μ 1 / constant LR + 20 warmup frozen, LR 1e-5 frozen 2026-12-14 by the pilot, save every 250, hub/wandb, pilot: block; sampling read from grpo_pool.yaml))
requirements-gpu.txt  # pinned GPU eval env (Kaggle), from the Step 0 pip freeze
requirements-train.txt # GPU training env (unsloth, wandb), installed in a venv on top of the eval env
requirements-grpo.txt # GRPO env on Colab, fully pinned: SFT trainer stack + vllm 0.33.0 (0.34.0 needs huggingface-hub>=2, impossible next to unsloth's datasets<5 cap). Check pin changes with `uv pip compile --python-platform x86_64-manylinux_2_28` (pip --platform evaluates markers against the Mac)
notebooks/            # thin Colab / Kaggle runners (kaggle_eval.ipynb = vLLM eval on one T4; kaggle_sft.ipynb = SFT train → merge → dev eval; kaggle_grpo_pool.ipynb = pool screen + draw; colab_sf_timing.ipynb = Stockfish timing on a Colab L4 runtime; colab_grpo_timing.ipynb = 20 GRPO steps on the L4, dense reward, step time split into reward / rest, zip to Drive, disconnect; colab_grpo_pilot.ipynb = the 500-step LR pilot: SFT step-0 eval, then per LR train → merge + vLLM dev eval at 250/500 → Drive, analysis, disconnect; colab_grpo_diagnostics.ipynb = greedy SFT + step-500 GRPO on the 16k pool, re-train lr 1e-5 × 500 with groups.jsonl (W&B only, no Hub), analyze, zip to Drive, disconnect; colab_grpo_dense_pilot.ipynb = dense reward × 500 steps, seed 0, Hub + resume, Stockfish verify, dev eval at 250/500, greedy pool at 500, analyze --out dense --compare binary, zip to Drive, disconnect; colab_grpo_moves.ipynb = binary + dense re-trains × 500 steps, seed 0, with move logging (W&B only, no Hub), grpo_diagnostics moves, zip to Drive, disconnect; colab_grpo_ablations.ipynb = four 500-step diversity ablations in sequence on one L4 (≈ 5 h, one zip per variant); colab_grpo_ablations2.ipynb = round 2: beta 0.3 / entropy 0.03 / all combined (≈ 4 h, no W&B) vs. the binary pilot (binary 0/1 / beta 0.04 / temperature 1.2 / 32 completions), Hub + resume, W&B only for binary01, dev at 250/500, pool at 500, analyze + moves → diagnostics/ablation-<variant>/, moves/<variant>/)
data/splits/          # saved PuzzleId lists per split
tests/
```

## Commands

```bash
pip install -r requirements.txt   # setup
python -m pytest                  # run tests (from repo root)
python -m src.stockfish --install   # pinned Stockfish 19 -> ~/.cache/tiny-gambits/stockfish/ (engine tests skip without it)
python -m src.solution_wp --config configs/rewards.yaml --workers 8   # pool solution wp, 2M nodes (Mac, resumable)
python -m src.solution_wp --config configs/rewards.yaml --verify      # 50 fixed positions must match exactly (Colab, before GRPO)
python -m src.node_pilot --config configs/rewards.yaml --build-input --seed 0   # pilot input (needs the 2M file); commit before Colab
python -m src.node_pilot --config configs/rewards.yaml --run --workers 8        # local accuracy (10M ref + candidates); --analyze re-runs analysis
python -m src.train_grpo --config configs/grpo.yaml --reward dense --max-steps 20 --seed 1 --out <dir>   # GRPO timing (Colab L4 via notebooks/colab_grpo_timing.ipynb; needs HF_TOKEN)
python -m src.train_grpo --config configs/grpo.yaml --reward binary --lr 1e-5 --max-steps 500 --seed 0 --pilot --hub --wandb --resume auto   # one LR-pilot run (Colab L4 via notebooks/colab_grpo_pilot.ipynb; HF_TOKEN with write access + WANDB_API_KEY)
python -m src.grpo_pilot_analyze --config configs/grpo.yaml   # LR pilot analysis + selection rule (reads results/grpo-pilot/)
python -m src.grpo_diagnostics greedy-pool --config configs/grpo.yaml --model <path|hub id> --label sft --seed 0   # greedy on the 16k pool (Colab via notebooks/colab_grpo_diagnostics.ipynb)
python -m src.grpo_diagnostics analyze --config configs/grpo.yaml --sft sft --grpo grpo-lr1e-5-step500 --train-run grpo-pilot-binary-lr1e-5-s0 --groups-run grpo-pilot-binary-lr1e-5-s0-groups   # CPU
python -m src.grpo_diagnostics analyze --config configs/grpo.yaml --sft sft --grpo grpo-dense-lr1e-5-step500 --train-run grpo-pilot-dense-lr1e-5-s0 --groups-run grpo-pilot-dense-lr1e-5-s0 --out dense --compare grpo-lr1e-5-step500   # dense pilot (CPU)
python -m src.grpo_diagnostics moves --config configs/grpo.yaml --runs grpo-pilot-binary-lr1e-5-s0-moves:sft,grpo-lr1e-5-step500 grpo-pilot-dense-lr1e-5-s0-moves:sft,grpo-dense-lr1e-5-step500   # sampled moves (CPU)
python -m src.data --config configs/data.yaml --seed 0   # build data/splits/ (~1 min)
python -m src.sft_data --config configs/data.yaml --split sft --seed 0   # build data/processed/sft.jsonl (150k puzzles; also sft_50k, sft_15k, sft_5k)
python -m src.evaluate --config configs/eval.yaml --model <path|hub id> --backend vllm --split dev --run-name <name> --seed 0   # GPU eval; test split needs --final
# Local CPU smoke test (needs `pip install torch`; writes to ignored results/raw/):
python -m src.evaluate --model Qwen/Qwen2.5-0.5B-Instruct --backend hf --split dev --limit 20 --run-name raw/smoke --seed 0
```

GRPO pool (Kaggle, vLLM, one T4): `notebooks/kaggle_grpo_pool.ipynb`. Defaults are the full screen + draw (`PER_BAND=1500`, `SPLIT_NAME=grpo_screen_12k`, `RUN_NAME=screen-12k`, `DRAW_POOL=True`; 12,000 puzzles, ≈ 29k positions, ≈ 2.6 T4-h). The pilot was `PER_BAND=250`, `SPLIT_NAME=grpo_pilot_2k`, `RUN_NAME=pilot-2k`, `DRAW_POOL=False`. The draw (`python -m src.grpo_pool_draw --config configs/grpo_pool.yaml --run-name screen-12k --seed 0`, CPU, re-runnable locally) takes 2,000 kept positions per band uniformly at random (seeded) = 16,000, fails loudly if a band is short, and writes `data/splits/grpo_pool.txt` (`PuzzleId:ply` per line) plus `pool.jsonl` / `pool_summary.json`. Screen id lists are made locally with `--ids-only` and committed before the Kaggle run (the script verifies them). Needs the `HF_TOKEN` secret (private model); run as a background job. Outputs go to `results/grpo_pool/{run}/` (`positions.jsonl`, `summary.json`, `run_info.json`). Local smoke test: `python -m src.grpo_pool --config configs/grpo_pool.yaml --model Qwen/Qwen2.5-0.5B-Instruct --backend hf --per-band 2 --limit 8 --run-name raw/pool_smoke --seed 0` (ignored `results/grpo_pool/raw/`). The script spawns multiprocessing workers (`load_split`), so ad-hoc analysis must run from a script file with an `if __name__ == "__main__":` guard, not `python - <<EOF`.

Kaggle eval: open `notebooks/kaggle_eval.ipynb`, set `MODEL` / `RUN_NAME` / `COMMIT` in the first cell, then Run All (GPU T4 x2, Internet on).

SFT (Kaggle, any scale): open `notebooks/kaggle_sft.ipynb`, set `SPLIT` (`sft_5k` | `sft_15k` | `sft_50k` | `sft` = 150k, the final model; 150k needs 2 sessions with `RESUME = True` in the second) / `LRS` (frozen `[2e-4]`) / `COMMIT` (and `RESUME` after a killed run, `EVAL_ONLY` if training finished but eval didn't; `CHECKS` adds vLLM determinism + vLLM/HF parity). Settings: GPU T4 x2, Internet on, secrets `HF_TOKEN` + `WANDB_API_KEY` attached. **Run it as a background job: Save Version → Save & Run All (Commit)**, not an interactive session (two interactive sessions died before the zip); download the zip from the version's Output tab. Local CPU smoke test:

```bash
python -m src.train_sft --config configs/sft.yaml --seed 0 --backend hf-cpu --offline \
  --model Qwen/Qwen2.5-0.5B-Instruct --limit 640 --output-dir /tmp/sft_smoke/adapter --merge /tmp/sft_smoke/merged
python -m src.merge_adapter --config configs/sft.yaml --run-name <run> --out /tmp/merged/<run> --from-hub   # re-eval a pushed adapter without retraining
python -m src.compare_runs <ref run dir> <other run dir> --out <json>   # e.g. results/sft-150k-lr2e-4/dev vs results/raw/<run>/dev
python -m src.project_compute --config configs/sft.yaml --train-info outputs/<run>/train_info.json --timings outputs/<run>/timings.json
```

- **Secrets:** `HF_TOKEN` and `WANDB_API_KEY` are environment variables in every training script/notebook (locally from `.env`, on Kaggle/Colab copied from platform secrets into `os.environ`). `--offline` skips both for local tests.
- The SFT LR is frozen at 2e-4 (`configs/sft.yaml` `lr`, the `--lr` default).
- `sft` is always the full (final) SFT split: 150k puzzles. The earlier 50k final split is now `sft_50k` (identical ids); its run is `sft-50k-lr2e-4` (its `train_info.json` still says split `sft`).
- A resumed session (`--resume`) continues the same W&B run: its id is stored in the Hub repo as `wandb_run.json` when the run starts.
- **The final SFT model** (GRPO starting point) is `{user}/tiny-gambits-sft-150k-lr2e-4-merged-bf16` (private; bf16 merge, cast to fp16 by vLLM on a T4). Pushed with `python -m src.merge_adapter --run-name sft-150k-lr2e-4 --out <dir> --from-hub --dtype bfloat16 --push` (CPU is fine).
- Run names are `sft-{5k|15k|50k|150k}-lr{lr}` everywhere: `outputs/`, Hub repo `{user}/tiny-gambits-{run}` (private), W&B run, `results/{run}/dev/`.
