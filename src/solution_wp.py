"""Pre-compute wp(solution move) for every GRPO pool position (decided 2026-12-12).

Each pool position's solution move is searched with Stockfish 19 restricted to that move
(``StockfishEvaluator.analyse_move``) under the ``stockfish.solution`` profile of
``configs/rewards.yaml`` (2M nodes, 256 MB hash, 1 thread). The stored values are the reference
wp_solution for the node-limit pilot and the live GRPO reward (where only the model's move is
searched). Every search clears the hash on a bare FEN, so worker count and order can't change a
value; ``--verify`` re-searches a fixed subset and requires identical W/D/L.

Run (CPU, resumable):  python -m src.solution_wp --config configs/rewards.yaml --workers 8
Verify (also on Colab before GRPO):  python -m src.solution_wp --config configs/rewards.yaml --verify
Writes ``{out_dir}/solution_wp.jsonl`` (pool order), ``summary.json``, ``run_info.json``.
No randomness, so no --seed.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import chess

from src.data import load_config
from src.stockfish import StockfishEvaluator, bench_signature, engine_settings, resolve_binary

ROW_KEYS = ("PuzzleId", "ply", "band", "Rating", "fen", "solution")
ENGINE_KEYS = ("wp", "w", "d", "l", "score_cp", "score_mate", "depth", "seldepth", "nodes", "pv")
VERIFY_KEYS = ("wp", "w", "d", "l")  # must match exactly


def position_id(row: dict) -> str:
    return f"{row['PuzzleId']}:{row['ply']}"


def load_pool(pool_path: str | Path, ids_path: str | Path) -> list[dict]:
    """Pool rows in pool order, checked against the committed id list; fails loudly on any problem."""
    rows = []
    with open(pool_path) as f:
        for line in f:
            r = json.loads(line)
            r["PuzzleId"] = str(r["PuzzleId"])
            rows.append(r)
    ids = Path(ids_path).read_text().split()
    got = [position_id(r) for r in rows]
    if got != ids:
        raise ValueError(f"{pool_path} does not match {ids_path} ({len(got)} vs {len(ids)} ids, or order)")
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate position ids in {ids_path}")
    out = []
    for r in rows:
        board = chess.Board(r["fen"])
        move = chess.Move.from_uci(r["target"])
        if board.is_game_over(claim_draw=False):
            raise ValueError(f"Position {position_id(r)} is already over: {r['fen']}")
        if not board.is_legal(move):
            raise ValueError(f"Solution {r['target']} is illegal in {position_id(r)}: {r['fen']}")
        out.append({k: r[k] for k in ROW_KEYS[:-1]} | {"solution": r["target"]})
    return out


# ---------- workers ----------

_EV: StockfishEvaluator | None = None


def _init_worker(settings: dict) -> None:
    global _EV
    _EV = StockfishEvaluator(settings)


def _work(row: dict) -> dict:
    a = _EV.analyse_move(chess.Board(row["fen"]), chess.Move.from_uci(row["solution"]))
    return row | {k: a[k] for k in ENGINE_KEYS}


def merge_in_pool_order(rows: list[dict], done: dict[str, dict]) -> list[dict]:
    missing = [position_id(r) for r in rows if position_id(r) not in done]
    if missing:
        raise RuntimeError(f"{len(missing)} positions missing, e.g. {missing[:3]}")
    return [done[position_id(r)] for r in rows]


def _read_jsonl(path: Path) -> list[dict]:
    out = []
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if "PuzzleId" in r:
                    r["PuzzleId"] = str(r["PuzzleId"])  # ids like "00008" stay strings
                out.append(r)
    return out


def compute(rows: list[dict], settings: dict, out_dir: Path, workers: int) -> list[dict]:
    """Search every row's solution move; resumable through ``solution_wp.partial.jsonl``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    settings_path = out_dir / "settings.json"
    if settings_path.exists():
        prev = json.loads(settings_path.read_text())
        if prev != settings:
            raise RuntimeError(f"{out_dir} was started with {prev}, not {settings}; use another out dir")
    else:
        settings_path.write_text(json.dumps(settings, indent=2) + "\n")

    partial = out_dir / "solution_wp.partial.jsonl"
    done = {position_id(r): r for r in _read_jsonl(partial)} if partial.exists() else {}
    todo = [r for r in rows if position_id(r) not in done]
    print(f"{len(rows)} positions: {len(done)} already done, {len(todo)} to search, {workers} workers", flush=True)

    t0 = time.time()
    if todo:
        ctx = mp.get_context("spawn")
        with open(partial, "a") as f, ctx.Pool(workers, _init_worker, (settings,)) as pool:
            for i, res in enumerate(pool.imap_unordered(_work, todo, chunksize=2), 1):
                f.write(json.dumps(res) + "\n")
                f.flush()
                done[position_id(res)] = res
                if i % 250 == 0 or i == len(todo):
                    el = time.time() - t0
                    print(f"  {i}/{len(todo)}  {el / 60:.1f} min  eta {el / i * (len(todo) - i) / 60:.1f} min", flush=True)
    wall = time.time() - t0

    results = merge_in_pool_order(rows, done)
    with open(out_dir / "solution_wp.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    partial.unlink(missing_ok=True)
    settings_path.unlink(missing_ok=True)
    compute.last_wall_s = wall
    compute.last_searched = len(todo)
    return results


# ---------- summary / verify ----------

def _quantiles(xs: list[float]) -> dict:
    s = sorted(xs)
    q = lambda p: s[min(len(s) - 1, int(p * (len(s) - 1) + 0.5))]  # noqa: E731
    return {"min": s[0], "p01": q(0.01), "p05": q(0.05), "p10": q(0.10), "median": q(0.5), "max": s[-1]}


def summarize(results: list[dict]) -> dict:
    def stats(rs):
        wps = [r["wp"] for r in rs]
        return {
            "n": len(rs),
            "wp_mean": statistics.fmean(wps),
            **{f"wp_{k}": v for k, v in _quantiles(wps).items()},
            "n_wp_lt_0.99": sum(w < 0.99 for w in wps),
            "n_wp_lt_0.9": sum(w < 0.9 for w in wps),
            "n_wp_lt_0.5": sum(w < 0.5 for w in wps),
            "n_wp_eq_1": sum(w == 1.0 for w in wps),
            "n_mate_score": sum(r["score_mate"] is not None for r in rs),
            "depth_mean": statistics.fmean(r["depth"] for r in rs),
        }
    bands = sorted({r["band"] for r in results})
    return {"overall": stats(results), "by_band": {str(b): stats([r for r in results if r["band"] == b]) for b in bands}}


def verify_indices(n_rows: int, n: int) -> list[int]:
    """Fixed, evenly spaced rows (0, n_rows//n, ...): the same positions on every machine."""
    n = min(n, n_rows)
    return [i * n_rows // n for i in range(n)]


def verify_solution_wp(settings: dict, path: str | Path, n: int) -> dict:
    """Re-search ``n`` fixed rows of ``path`` with a fresh engine; W/D/L and wp must be identical."""
    rows = _read_jsonl(Path(path))
    mismatches, other = [], 0
    with StockfishEvaluator(settings) as ev:
        for i in verify_indices(len(rows), n):
            r = rows[i]
            a = ev.analyse_move(chess.Board(r["fen"]), chess.Move.from_uci(r["solution"]))
            if any(a[k] != r[k] for k in VERIFY_KEYS):
                mismatches.append({"id": position_id(r), "stored": {k: r[k] for k in VERIFY_KEYS},
                                   "got": {k: a[k] for k in VERIFY_KEYS}})
            elif any(a[k] != r[k] for k in ENGINE_KEYS):
                other += 1
    return {"n": min(n, len(rows)), "mismatches": mismatches, "n_other_field_diffs": other}


def _cpu_name() -> str:
    try:
        if platform.system() == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor()


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Pre-compute wp(solution move) for the GRPO pool.")
    ap.add_argument("--config", default="configs/rewards.yaml")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="First N pool positions only (dry runs; needs --out-dir)")
    ap.add_argument("--out-dir", default=None, help="Override stockfish.solution.out_dir")
    ap.add_argument("--verify", action="store_true", help="Re-search verify_n fixed positions and compare")
    ap.add_argument("--verify-n", type=int, default=None)
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    sf = load_config(args.config)["stockfish"]
    sol = sf["solution"]
    settings = engine_settings(sf, "solution")
    out_dir = Path(args.out_dir or sol["out_dir"])

    if args.verify:
        n = args.verify_n or sol["verify_n"]
        binary = resolve_binary(settings)
        bench = bench_signature(binary)
        info_path = out_dir / "run_info.json"
        expected = json.loads(info_path.read_text())["bench_signature"] if info_path.exists() else None
        res = verify_solution_wp(settings, out_dir / "solution_wp.jsonl", n)
        res |= {"bench_signature": bench, "expected_bench_signature": expected,
                "bench_ok": expected is None or bench == expected,
                "platform": platform.platform(), "cpu": _cpu_name()}
        print(json.dumps(res, indent=2))
        if res["mismatches"] or not res["bench_ok"]:
            sys.exit(1)
        print(f"OK: {res['n']}/{res['n']} positions identical (W/D/L, wp)")
        return

    if args.limit is not None and args.out_dir is None:
        sys.exit("--limit needs --out-dir (keep dry runs out of the committed results dir)")
    rows = load_pool(sol["pool"], sol["pool_ids"])
    if args.limit is not None:
        rows = rows[: args.limit]

    started = datetime.now(timezone.utc).isoformat()
    results = compute(rows, settings, out_dir, args.workers)
    summary = summarize(results)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    with StockfishEvaluator(settings) as ev:
        engine_info = {k: v for k, v in ev.info().items() if not k.startswith("cache_")}
    searched = compute.last_searched
    run_info = {
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "config": args.config,
        "settings": settings,
        "engine": engine_info,
        "bench_signature": bench_signature(resolve_binary(settings)),
        "pool": sol["pool"],
        "pool_ids": sol["pool_ids"],
        "n_positions": len(results),
        "n_searched_this_session": searched,
        "workers": args.workers,
        "wall_s_this_session": round(compute.last_wall_s, 1),
        "positions_per_s": round(searched / compute.last_wall_s, 3) if searched else None,
        "platform": platform.platform(),
        "cpu": _cpu_name(),
        "python": sys.version.split()[0],
        "python_chess": chess.__version__,
        "git_commit": _git_commit(),
    }
    (out_dir / "run_info.json").write_text(json.dumps(run_info, indent=2) + "\n")
    o = summary["overall"]
    print(f"Done: {len(results)} positions in {out_dir}. wp mean {o['wp_mean']:.4f}, min {o['wp_min']:.3f}, "
          f"<0.9: {o['n_wp_lt_0.9']}, <0.5: {o['n_wp_lt_0.5']}")


if __name__ == "__main__":
    main()
