"""Stockfish timing for the candidate node limits, on the machine that will run GRPO (Colab L4).

Decided 2026-12-12: the accuracy part of the node-limit pilot runs locally (src/node_pilot.py); on
the Colab L4 runtime we only (1) check the bench signature equals the Mac's and (2) time
``pilot.timing_per_candidate`` searches per candidate node limit with one engine per vCPU
(16 MB hash = the live GRPO setting, Threads 1), recording the vCPU count.

Run:  python -m src.sf_timing --config configs/rewards.yaml --seed 0 --out /content/out
Reads the committed ``{pilot.out_dir}/pilot_input.jsonl`` and the Mac's bench signature from
``{solution.out_dir}/run_info.json``. Writes ``timing.json`` and ``run_info.json``.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import platform
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import chess

from src.data import load_config
from src.solution_wp import _cpu_name, _git_commit, _read_jsonl
from src.stockfish import StockfishEvaluator, bench_signature, engine_settings, install_stockfish

GRPO_PROMPTS_PER_STEP = 8  # docs/PLAN.md GRPO table
GRPO_STEPS = 2000


def timing_pairs(rows: list[dict]) -> list[tuple[str, str]]:
    """All (fen, wrong move) pairs the engine would search, in a fixed order."""
    return sorted((r["fen"], m) for r in rows for m in r["wrong_moves"])


def sample_pairs(pairs: list[tuple[str, str]], n: int, seed: int, nodes: int) -> list[tuple[str, str]]:
    return random.Random(seed * 1_000_003 + nodes).sample(pairs, min(n, len(pairs)))


def check_bench(got: str, expected: str | None) -> None:
    if expected is None:
        raise RuntimeError("No expected bench signature (Mac run_info.json missing); pass --expected-bench")
    if got != expected:
        raise RuntimeError(f"Bench signature {got} != Mac's {expected}: this binary would not reproduce the Mac's searches")


_EV: StockfishEvaluator | None = None


def _init(settings: dict) -> None:
    global _EV
    _EV = StockfishEvaluator(settings)  # engine start + net load happen here, outside the timing


def _time_one(pair: tuple[str, str]) -> float:
    fen, move = pair
    t0 = time.perf_counter()
    _EV.analyse_move(chess.Board(fen), chess.Move.from_uci(move))
    return time.perf_counter() - t0


def time_candidate(settings: dict, pairs: list[tuple[str, str]], engines: int) -> dict:
    ctx = mp.get_context("spawn")
    with ctx.Pool(engines, _init, (settings,)) as pool:
        pool.map(_time_one, pairs[: min(len(pairs), engines)])  # warm-up: one search per engine, not timed
        t0 = time.perf_counter()
        secs = pool.map(_time_one, pairs, chunksize=1)
        wall = time.perf_counter() - t0
    s = sorted(secs)
    return {
        "n": len(secs),
        "engines": engines,
        "mean_s": statistics.fmean(secs),
        "p50_s": s[len(s) // 2],
        "p95_s": s[int(0.95 * (len(s) - 1))],
        "max_s": s[-1],
        "wall_s": wall,
        "throughput_per_s": len(secs) / wall,
    }


def _ram_gb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                return round(int(line.split()[1]) / 1024**2, 1)
    except OSError:
        pass
    return None


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Time Stockfish candidate node limits (Colab L4).")
    ap.add_argument("--config", default="configs/rewards.yaml")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=None, help="Override pilot.timing_per_candidate")
    ap.add_argument("--engines", type=int, default=None, help="Default: os.cpu_count() (one per vCPU)")
    ap.add_argument("--expected-bench", default=None, help="Default: the Mac's, from the solution run_info.json")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    sf = load_config(args.config)["stockfish"]
    pcfg = sf["pilot"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    vcpus = os.cpu_count()
    engines = args.engines or vcpus
    n = args.n or pcfg["timing_per_candidate"]

    binary = install_stockfish()
    mac_info = Path(sf["solution"]["out_dir"]) / "run_info.json"
    expected = args.expected_bench or (json.loads(mac_info.read_text())["bench_signature"] if mac_info.exists() else None)
    bench = bench_signature(binary)
    check_bench(bench, expected)
    print(f"bench signature {bench} == Mac's {expected}", flush=True)

    rows = _read_jsonl(Path(pcfg["out_dir"]) / "pilot_input.jsonl")
    pairs = timing_pairs(rows)
    moves_per_position = statistics.fmean(len(r["wrong_moves"]) for r in rows)
    per_step = moves_per_position * GRPO_PROMPTS_PER_STEP

    results = {}
    for nodes in pcfg["candidates"]:
        settings = engine_settings(sf, "live", nodes=nodes, hash_mb=pcfg["candidate_hash_mb"])
        r = time_candidate(settings, sample_pairs(pairs, n, args.seed, nodes), engines)
        r["projected_step_s"] = per_step / r["throughput_per_s"]
        r["projected_grpo_h"] = r["projected_step_s"] * GRPO_STEPS / 3600
        results[str(nodes)] = r
        print(f"{nodes:>8} nodes: {r['mean_s']:.4f} s/search (p95 {r['p95_s']:.4f}), "
              f"{r['throughput_per_s']:.1f} searches/s on {engines} engines, "
              f"≈ {r['projected_step_s']:.2f} s/step, ≈ {r['projected_grpo_h']:.2f} h per {GRPO_STEPS} steps", flush=True)

    timing = {
        "vcpus": vcpus,
        "engines": engines,
        "cpu": _cpu_name(),
        "ram_gb": _ram_gb(),
        "hash_mb": pcfg["candidate_hash_mb"],
        "threads_per_engine": sf["threads"],
        "samples_per_candidate": n,
        "projection": {
            "searches_per_step": per_step,
            "basis": f"mean distinct legal wrong moves per pilot position ({moves_per_position:.2f}) x "
                     f"{GRPO_PROMPTS_PER_STEP} prompts; ignores cache hits across steps and moves the screen never sampled",
            "grpo_steps": GRPO_STEPS,
        },
        "candidates": results,
    }
    (out / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
    (out / "run_info.json").write_text(json.dumps({
        "finished_utc": datetime.now(timezone.utc).isoformat(), "seed": args.seed,
        "bench_signature": bench, "expected_bench_signature": expected, "binary": str(binary),
        "platform": platform.platform(), "python": sys.version.split()[0],
        "python_chess": chess.__version__, "git_commit": _git_commit()}, indent=2) + "\n")
    print(f"wrote {out / 'timing.json'}")


if __name__ == "__main__":
    main()
