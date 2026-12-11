"""GRPO pool difficulty filter: sample the SFT model n times per position, keep the mixed ones.

Each candidate puzzle is split into one position per player move (the GRPO
training format). The SFT model samples ``n`` completions per position with the
GRPO sampling settings (every parameter explicit, never the model's
``generation_config.json``). A sample is correct if it is the solution move or
any checkmating move. A position is kept if it is solved sometimes but not
always (``keep.min_correct`` .. ``keep.max_correct`` of ``n``).

Candidates are a per-band prefix of ``grpo_candidates`` (a stratified random
subset, see ``src.data.make_splits``), and every position gets its own seed
derived from ``(seed, PuzzleId, ply)``, so a smaller run (the 2k pilot) is a
subset of a larger one with the same samples, up to GPU batch numerics.

Run (full screen): python -m src.grpo_pool --config configs/grpo_pool.yaml --model <path|hub id> \
        --backend vllm --per-band 1500 --split-name grpo_screen_12k --run-name screen-12k --seed 0
Writes ``results/grpo_pool/{run}/positions.jsonl``, ``summary.json`` and ``run_info.json``.
``--ids-only`` just saves/verifies the candidate id list (no model). The pool itself
(``draw_pool``: N kept positions per band) is drawn by ``src.grpo_pool_draw``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import chess
import numpy as np
import pandas as pd
import yaml

from src.chess_utils import MoveStatus, check_move, is_correct_move, player_positions
from src.data import load_config, load_split, read_split_ids
from src.evaluate import _cuda_dtype, _gpu_name, _versions
from src.prompts import PROMPT_VERSION, build_messages
from src.sft_data import _position_key, eval_position_keys

Messages = list[dict[str, str]]
STATUSES = ("correct", "wrong", "illegal", "unparseable")
CANDIDATE_SPLIT = "grpo_candidates"


# --- candidates and positions -----------------------------------------------


def select_candidates(df: pd.DataFrame, per_band: int) -> pd.DataFrame:
    """First ``per_band`` puzzles of each band, in saved (shuffled) order. Raises if a band is short."""
    parts = []
    for band, group in df.groupby("band", sort=True):
        if len(group) < per_band:
            raise ValueError(f"Band {band} has only {len(group)} candidates (< {per_band})")
        parts.append(group.head(per_band))
    return pd.concat(parts).reset_index(drop=True)


def resolve_split_ids(selected: list[str], path: Path) -> list[str]:
    """Save the selected PuzzleIds to ``path``, or check they equal an existing saved list."""
    if path.exists():
        saved = path.read_text().split()
        if saved != selected:
            raise ValueError(f"{path} differs from the current selection; delete it deliberately to rebuild")
    else:
        path.write_text("\n".join(selected) + "\n")
    return selected


def build_positions(df: pd.DataFrame, exclude_keys: set[str]) -> tuple[pd.DataFrame, int]:
    """One row per player-move position (PuzzleId, ply, band, Rating, fen, target).

    Positions whose key (first 4 FEN fields) is in ``exclude_keys`` (dev/test player-move
    positions, the PLAN leakage rule) are dropped; returns the number dropped.
    """
    rows, dropped = [], 0
    for pid, fen, moves, band, rating in zip(df["PuzzleId"], df["FEN"], df["Moves"], df["band"], df["Rating"]):
        for ply, (board, move) in enumerate(player_positions(fen, moves)):
            if _position_key(board) in exclude_keys:
                dropped += 1
                continue
            rows.append(
                {"PuzzleId": pid, "ply": ply, "band": int(band), "Rating": int(rating),
                 "fen": board.fen(), "target": move.uci()}
            )
    return pd.DataFrame(rows, columns=["PuzzleId", "ply", "band", "Rating", "fen", "target"]), dropped


def position_seed(seed: int, puzzle_id: str, ply: int) -> int:
    """Stable per-position seed (independent of batch order, Python hash randomization, platform)."""
    digest = hashlib.sha256(f"{seed}:{puzzle_id}:{ply}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


# --- scoring ----------------------------------------------------------------


def score_sample(text: str, board: chess.Board, solution: chess.Move) -> str:
    """correct (solution or any mate) / wrong (legal) / illegal / unparseable."""
    status, move = check_move(text, board)
    if status is MoveStatus.UNPARSEABLE:
        return "unparseable"
    if status is MoveStatus.ILLEGAL:
        return "illegal"
    return "correct" if is_correct_move(board, move, solution) else "wrong"


def score_positions(positions: pd.DataFrame, completions: list[list[str]]) -> pd.DataFrame:
    """Add completions, statuses and per-status counts to ``positions``."""
    statuses, distinct = [], []
    for fen, target, texts in zip(positions["fen"], positions["target"], completions):
        board, sol = chess.Board(fen), chess.Move.from_uci(target)
        statuses.append([score_sample(t, board, sol) for t in texts])
        distinct.append(len({t.strip().lower() for t in texts}))
    out = positions.assign(completions=completions, statuses=statuses, n_distinct=distinct)
    for s in STATUSES:
        out[f"n_{s}"] = [st.count(s) for st in statuses]
    return out


# --- summary ----------------------------------------------------------------


def _bucket_stats(frame: pd.DataFrame, n: int, keep: dict) -> dict:
    k = frame["n_correct"]
    mixed = (k >= keep["min_correct"]) & (k <= keep["max_correct"])
    total = max(len(frame) * n, 1)
    return {
        "positions": int(len(frame)),
        "never_solved": int((k == 0).sum()),
        "mixed": int(mixed.sum()),
        "always_solved": int((k == n).sum()),
        "mixed_frac": float(mixed.mean()) if len(frame) else 0.0,
        "mean_pass_rate": float((k / n).mean()) if len(frame) else 0.0,
        "illegal_rate": float(frame["n_illegal"].sum() / total),
        "unparseable_rate": float(frame["n_unparseable"].sum() / total),
        "mean_distinct": float(frame["n_distinct"].mean()) if len(frame) else 0.0,
    }


def summarize(scored: pd.DataFrame, n: int, keep: dict, full_per_band: int | None = None) -> dict:
    """Per-band and overall yield, at position level (the filter unit) and puzzle level.

    ``full_per_band`` (candidates per band in the full pool) adds a projection of the
    number of kept positions a full run would give per band.
    """
    mixed = (scored["n_correct"] >= keep["min_correct"]) & (scored["n_correct"] <= keep["max_correct"])
    scored = scored.assign(mixed=mixed)

    def block(frame: pd.DataFrame) -> dict:
        puzzles = frame.groupby("PuzzleId")
        n_puzzles = int(puzzles.ngroups)
        first = frame[frame["ply"] == 0]
        out = {
            "puzzles": n_puzzles,
            **_bucket_stats(frame, n, keep),
            "puzzles_with_mixed_position": int(puzzles["mixed"].any().sum()),
            "first_position": _bucket_stats(first, n, keep),
            "n_correct_hist": [int(c) for c in np.bincount(frame["n_correct"], minlength=n + 1)],
        }
        if full_per_band is not None and n_puzzles:
            out["projected_mixed_positions_per_full_band"] = round(out["mixed"] / n_puzzles * full_per_band, 1)
        return out

    return {
        "n_samples": n,
        "keep": keep,
        "overall": block(scored),
        "by_band": {int(b): block(g) for b, g in scored.groupby("band", sort=True)},
        "by_ply": {int(p): _bucket_stats(g, n, keep) for p, g in scored.groupby("ply", sort=True)},
    }


def format_summary(summary: dict) -> str:
    lines = [
        f"{'band':>4} {'puz':>5} {'pos':>6} {'never':>6} {'mixed':>6} {'always':>6} "
        f"{'mixed%':>7} {'pass':>6} {'illeg':>6} {'unpar':>6} {'1st-mixed%':>10}"
    ]
    rows = [(str(b), s) for b, s in summary["by_band"].items()] + [("all", summary["overall"])]
    for name, s in rows:
        lines.append(
            f"{name:>4} {s['puzzles']:>5} {s['positions']:>6} {s['never_solved']:>6} {s['mixed']:>6} "
            f"{s['always_solved']:>6} {100 * s['mixed_frac']:>6.1f}% {s['mean_pass_rate']:>6.3f} "
            f"{s['illegal_rate']:>6.3f} {s['unparseable_rate']:>6.3f} {100 * s['first_position']['mixed_frac']:>9.1f}%"
        )
    return "\n".join(lines)


# --- pool draw --------------------------------------------------------------

POOL_COLUMNS = ["PuzzleId", "ply", "band", "Rating", "fen", "target", "n_correct"]


def position_id(puzzle_id: str, ply: int) -> str:
    """Pool id of a position: ``PuzzleId:ply`` (ply = index of the player move in the puzzle)."""
    return f"{puzzle_id}:{ply}"


def draw_pool(scored: pd.DataFrame, per_band: int, keep: dict, seed: int) -> pd.DataFrame:
    """``per_band`` kept positions per band, drawn uniformly at random (seeded) without replacement.

    Kept = ``keep.min_correct`` .. ``keep.max_correct`` correct samples. Each band is sorted by
    (PuzzleId, ply) before sampling, so the draw does not depend on input row order. Raises if
    any band has fewer than ``per_band`` kept positions (decided 2026-12-11: stop and decide).
    Output is ordered by band, then draw order.
    """
    k = scored["n_correct"]
    kept = scored[(k >= keep["min_correct"]) & (k <= keep["max_correct"])]
    counts = kept.groupby("band").size().reindex(sorted(scored["band"].unique()), fill_value=0)
    short = {int(b): int(c) for b, c in counts.items() if c < per_band}
    if short:
        raise ValueError(f"Bands with fewer than {per_band} kept positions (band: count): {short}")
    parts = []
    for band, group in kept.groupby("band", sort=True):
        group = group.sort_values(["PuzzleId", "ply"], kind="stable").reset_index(drop=True)
        parts.append(group.sample(n=per_band, random_state=seed + int(band)))
    return pd.concat(parts).reset_index(drop=True)


def pool_summary(pool: pd.DataFrame, n: int) -> dict:
    """Per-band and overall composition of the drawn pool (counts, rating distribution, plies)."""

    def block(frame: pd.DataFrame) -> dict:
        r = frame["Rating"]
        return {
            "positions": int(len(frame)),
            "puzzles": int(frame["PuzzleId"].nunique()),
            "rating": {"min": int(r.min()), "p25": float(r.quantile(0.25)), "median": float(r.median()),
                       "p75": float(r.quantile(0.75)), "max": int(r.max()), "mean": float(r.mean())},
            "by_ply": {int(p): int(c) for p, c in frame["ply"].value_counts().sort_index().items()},
            "n_correct_hist": [int(c) for c in np.bincount(frame["n_correct"], minlength=n + 1)],
            "mean_pass_rate": float((frame["n_correct"] / n).mean()),
        }

    return {
        "n_samples": n,
        "overall": block(pool),
        "by_band": {int(b): block(g) for b, g in pool.groupby("band", sort=True)},
    }


def format_pool_summary(summary: dict) -> str:
    lines = [f"{'band':>4} {'pos':>6} {'puz':>6} {'r_min':>6} {'r_med':>6} {'r_max':>6} {'pass':>6} {'1/16':>5} {'15/16':>5}"]
    rows = [(str(b), s) for b, s in summary["by_band"].items()] + [("all", summary["overall"])]
    for name, s in rows:
        h = s["n_correct_hist"]
        lines.append(
            f"{name:>4} {s['positions']:>6} {s['puzzles']:>6} {s['rating']['min']:>6} {s['rating']['median']:>6.0f} "
            f"{s['rating']['max']:>6} {s['mean_pass_rate']:>6.3f} {h[1]:>5} {h[-2]:>5}"
        )
    return "\n".join(lines)


# --- samplers ---------------------------------------------------------------


def sampling_kwargs(sampling: dict, n: int) -> dict:
    """Every vLLM SamplingParams field that affects sampling, explicit (never the model's defaults)."""
    required = ["temperature", "top_p", "top_k", "min_p", "repetition_penalty",
                "presence_penalty", "frequency_penalty", "max_tokens"]
    missing = [k for k in required if k not in sampling]
    if missing:
        raise ValueError(f"Sampling config must set every parameter explicitly; missing {missing}")
    return {k: sampling[k] for k in required} | {"n": n}


def _chat_prompts(tokenizer, batch: list[Messages]) -> list[str]:
    return [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch]


class VLLMSampler:
    """n samples per prompt with vLLM; one SamplingParams per request (its own seed)."""

    def __init__(self, model: str, sampling: dict, n: int, seed: int, dtype: str | None = None):
        from vllm import LLM, SamplingParams

        self._params_cls = SamplingParams
        self.dtype = dtype or _cuda_dtype()
        self.llm = LLM(model=model, dtype=self.dtype, seed=seed)
        self.tokenizer = self.llm.get_tokenizer()
        self.kwargs = sampling_kwargs(sampling, n)

    def params(self, seed: int):
        return self._params_cls(**self.kwargs, seed=seed)

    def sample(self, batch: list[Messages], seeds: list[int]) -> list[list[str]]:
        params = [self.params(s) for s in seeds]
        outs = self.llm.generate(_chat_prompts(self.tokenizer, batch), params, use_tqdm=False)
        return [[c.text for c in o.outputs] for o in outs]


def sampling_generation_config(model_config, sampling: dict, n: int):
    """A fresh HF GenerationConfig for sampling, keeping only the model's EOS/BOS/pad ids.

    Same reason as ``src.evaluate.greedy_generation_config``: Qwen's generation_config.json
    (top_p 0.8, top_k 20, repetition_penalty 1.05) must not leak in.
    """
    from transformers import GenerationConfig

    if sampling["min_p"] or sampling["presence_penalty"] or sampling["frequency_penalty"]:
        raise ValueError("HF sampler supports only min_p = presence_penalty = frequency_penalty = 0")
    return GenerationConfig(
        do_sample=True,
        temperature=sampling["temperature"],
        top_p=sampling["top_p"],
        top_k=0 if sampling["top_k"] in (-1, 0) else sampling["top_k"],
        repetition_penalty=sampling["repetition_penalty"],
        no_repeat_ngram_size=0,
        num_beams=1,
        num_return_sequences=n,
        max_new_tokens=sampling["max_tokens"],
        eos_token_id=model_config.eos_token_id,
        bos_token_id=model_config.bos_token_id,
        pad_token_id=model_config.pad_token_id,
    )


class HFSampler:
    """n samples per prompt with transformers, one prompt at a time (local CPU smoke tests only)."""

    def __init__(self, model: str, sampling: dict, n: int, seed: int, dtype: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = dtype or (_cuda_dtype() if self.device == "cuda" else "float32")
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=getattr(torch, self.dtype))
        self.model.to(self.device).eval()
        self.model.generation_config = sampling_generation_config(self.model.generation_config, sampling, n)
        self.kwargs = sampling_kwargs(sampling, n)

    def sample(self, batch: list[Messages], seeds: list[int]) -> list[list[str]]:
        import torch

        out = []
        for prompt, seed in zip(_chat_prompts(self.tokenizer, batch), seeds):
            torch.manual_seed(seed)
            enc = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            with torch.no_grad():
                gen = self.model.generate(**enc, pad_token_id=self.tokenizer.pad_token_id)
            out.append(self.tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True))
        return out


SAMPLERS = {"vllm": VLLMSampler, "hf": HFSampler}


def sample_positions(positions: pd.DataFrame, sampler, seed: int, batch_size: int) -> list[list[str]]:
    completions = []
    for start in range(0, len(positions), batch_size):
        chunk = positions.iloc[start:start + batch_size]
        batch = [build_messages(chess.Board(f)) for f in chunk["fen"]]
        seeds = [position_seed(seed, p, ply) for p, ply in zip(chunk["PuzzleId"], chunk["ply"])]
        completions.extend(sampler.sample(batch, seeds))
        print(f"sampled {min(start + batch_size, len(positions))}/{len(positions)} positions", flush=True)
    return completions


# --- CLI --------------------------------------------------------------------


def _git_commit() -> str | None:
    import subprocess

    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="GRPO pool difficulty filter (n samples per position).")
    ap.add_argument("--config", default="configs/grpo_pool.yaml")
    ap.add_argument("--model", default=None, help="Local path or HF Hub id")
    ap.add_argument("--backend", choices=sorted(SAMPLERS), default="vllm")
    ap.add_argument("--per-band", type=int, required=True, help="Candidates per rating band (prefix of grpo_candidates)")
    ap.add_argument("--split-name", default=None,
                    help="Save/verify the selected PuzzleIds as data/splits/{name}.txt (e.g. grpo_pilot_2k)")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--limit", type=int, default=None, help="Sample only the first N positions (smoke tests)")
    ap.add_argument("--ids-only", action="store_true",
                    help="Only save/verify data/splits/{split-name}.txt and exit (no model; --model not needed)")
    args = ap.parse_args(argv)
    if args.ids_only and not args.split_name:
        ap.error("--ids-only needs --split-name")
    if not args.ids_only and (args.model is None or args.run_name is None):
        ap.error("--model and --run-name are required (unless --ids-only)")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    data_cfg = load_config(cfg["data_config"])
    n, keep, sampling = cfg["n_samples"], cfg["keep"], cfg["sampling"]

    candidates = load_split(CANDIDATE_SPLIT, data_cfg)
    df = select_candidates(candidates, args.per_band)
    if args.split_name:
        path = Path(data_cfg["out_dir"]) / f"{args.split_name}.txt"
        resolve_split_ids(df["PuzzleId"].tolist(), path)
        if args.ids_only:
            print(f"{len(df)} candidate ids ({args.per_band} per band) saved/verified at {path}")
            return
    # Leakage rule: only the dev/test position keys are used (no outcomes, no model calls).
    exclude = eval_position_keys([load_split(s, data_cfg) for s in ("dev", "test")])
    positions, dropped = build_positions(df, exclude)
    print(f"{len(df)} puzzles -> {len(positions)} positions ({dropped} dropped by the leakage rule)", flush=True)
    if args.limit:
        positions = positions.head(args.limit)
        print(f"--limit: sampling the first {len(positions)} positions", flush=True)

    sampler = SAMPLERS[args.backend](args.model, sampling, n, args.seed)
    started = datetime.now(timezone.utc)
    completions = sample_positions(positions, sampler, args.seed, cfg["batch_size"])
    seconds = (datetime.now(timezone.utc) - started).total_seconds()

    scored = score_positions(positions, completions)
    full_per_band = len(read_split_ids(CANDIDATE_SPLIT, data_cfg["out_dir"])) // (len(data_cfg["band_edges"]) + 1)
    summary = summarize(scored, n, keep, full_per_band=full_per_band)
    summary["n_dropped_leakage"] = dropped
    run_info = {
        "run_name": args.run_name,
        "model": args.model,
        "backend": args.backend,
        "dtype": sampler.dtype,
        "gpu": _gpu_name(),
        "per_band": args.per_band,
        "split_name": args.split_name,
        "n_puzzles": int(len(df)),
        "n_positions": int(len(positions)),
        "limit": args.limit,
        "seed": args.seed,
        "position_seed": "sha256(f'{seed}:{PuzzleId}:{ply}')[:4] & 0x7fffffff",
        "prompt_version": PROMPT_VERSION,
        "sampling_params": sampler.kwargs,
        "batch_size": cfg["batch_size"],
        "commit": _git_commit(),
        "versions": _versions(),
        "started_utc": started.isoformat(),
        "seconds": seconds,
    }

    out = Path(cfg["results_dir"]) / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    scored.to_json(out / "positions.jsonl", orient="records", lines=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "run_info.json").write_text(json.dumps(run_info, indent=2) + "\n")
    print(format_summary(summary))
    print(f"status counts: {dict(Counter(s for st in scored['statuses'] for s in st))}")
    print(f"Saved to {out} ({seconds:.0f} s sampling)")


if __name__ == "__main__":
    main()
