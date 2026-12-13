"""Stockfish node-limit pilot: accuracy of candidate node limits against a 10M-node reference.

Design (decided 2026-12-12, docs/PLAN.md → Stockfish): 38 GRPO-pool positions per band (304), drawn
at random (seeded) from positions with >= 1 distinct legal wrong move among their 16 screen samples.
For each position:
  - the solution and every wrong move are searched at the reference (10M nodes, 256 MB hash);
  - every wrong move is searched at each candidate node limit (10k/50k/100k/250k, 16 MB hash);
  - true   = 1 + 2*min(0, wp_10M(move) - wp_10M(solution))
    cand_N = 1 + 2*min(0, wp_N(move)   - wp_10M(solution))     (same 10M anchor: isolates move-search error)
  - the 2M pre-computed anchor (src/solution_wp.py) is compared with wp_10M(solution).
Wrong moves that end the game in a draw get a fixed reward (no engine) and are only counted.

Runs locally (CPU, parallel engines, resumable):
  python -m src.node_pilot --config configs/rewards.yaml --build-input --seed 0
  python -m src.node_pilot --config configs/rewards.yaml --run --workers 8
  python -m src.node_pilot --config configs/rewards.yaml --analyze          # re-run the analysis only
Timing on the Colab L4 is separate: src/sf_timing.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import platform
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import chess

from src.chess_utils import MoveStatus, check_move, is_checkmate_move
from src.data import load_config
from src.rewards import dense_reward_from_wp, game_end_after
from src.solution_wp import _cpu_name, _git_commit, _quantiles, _read_jsonl, position_id
from src.stockfish import StockfishEvaluator, bench_signature, engine_settings, resolve_binary

# ---------------------------------------------------------------- build input


def wrong_moves(row: dict) -> list[str]:
    """Distinct legal wrong moves (canonical UCI, sorted) among a screen row's samples.

    Re-checks every `wrong` sample: it must be legal, not the solution and not a mate.
    """
    board = chess.Board(row["fen"])
    solution = chess.Move.from_uci(row["target"])
    out = set()
    for text, status in zip(row["completions"], row["statuses"]):
        if status != "wrong":
            continue
        st, move = check_move(text, board)
        if st is not MoveStatus.LEGAL or move == solution or is_checkmate_move(board, move):
            raise ValueError(f"Screen sample {text!r} marked wrong is not a legal wrong move in {position_id(row)}")
        out.add(move.uci())
    return sorted(out)


def draw_sample(screen: list[dict], pool_ids: set[str], per_band: int, min_wrong: int, seed: int) -> list[dict]:
    """``per_band`` eligible pool positions per band, uniformly at random; order-independent."""
    by_band: dict[int, list[dict]] = {}
    for r in screen:
        if position_id(r) in pool_ids:
            r = dict(r, wrong=wrong_moves(r))
            if len(r["wrong"]) >= min_wrong:
                by_band.setdefault(r["band"], []).append(r)
    out = []
    for band in sorted(by_band):
        rows = sorted(by_band[band], key=lambda r: (r["PuzzleId"], r["ply"]))
        if len(rows) < per_band:
            raise ValueError(f"Band {band}: only {len(rows)} eligible positions, need {per_band}")
        out += random.Random(seed * 1000 + band).sample(rows, per_band)
    return out


def build_input_rows(sample: list[dict], anchors: dict[str, dict]) -> list[dict]:
    rows = []
    for r in sample:
        pid = position_id(r)
        a = anchors[pid]
        if a["solution"] != r["target"] or a["fen"] != r["fen"]:
            raise ValueError(f"Anchor for {pid} does not match the screen row")
        board = chess.Board(r["fen"])
        draws = [m for m in r["wrong"] if game_end_after(board, chess.Move.from_uci(m)) is not None]
        rows.append({
            "PuzzleId": r["PuzzleId"], "ply": r["ply"], "band": r["band"], "Rating": r["Rating"],
            "fen": r["fen"], "solution": r["target"],
            "wp_2m": a["wp"], "w_2m": a["w"], "d_2m": a["d"], "l_2m": a["l"],
            "wrong_moves": [m for m in r["wrong"] if m not in draws],
            "draw_moves": draws,
        })
    return rows


def save_or_verify_ids(ids: list[str], path: Path) -> None:
    if path.exists():
        prev = path.read_text().split()
        if prev != ids:
            raise ValueError(f"{path} exists with different ids; delete it deliberately to redraw")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(ids) + "\n")


def build_input(pcfg: dict, pool_ids_path: str, seed: int, per_band: int, ids_path: Path, out_dir: Path) -> list[dict]:
    pool_ids = set(Path(pool_ids_path).read_text().split())
    screen = _read_jsonl(Path(pcfg["screen"]))
    anchors = {position_id(r): r for r in _read_jsonl(Path(pcfg["solution_wp"]))}
    if set(anchors) != pool_ids:
        raise ValueError(f"{pcfg['solution_wp']} does not cover exactly the pool positions")
    sample = draw_sample(screen, pool_ids, per_band, pcfg["min_wrong"], seed)
    rows = build_input_rows(sample, anchors)
    save_or_verify_ids([position_id(r) for r in rows], ids_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "pilot_input.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return rows


# ---------------------------------------------------------------- searches


def task_key(t: dict) -> str:
    return f"{t['id']}|{t['move']}|{t['nodes']}|{t['hash_mb']}"


def build_tasks(rows: list[dict], reference: dict, candidates: list[int], cand_hash: int) -> list[dict]:
    """Reference searches first (heaviest), then candidates from largest to smallest."""
    ref, cand = [], []
    for r in rows:
        pid = position_id(r)
        base = {"id": pid, "fen": r["fen"], "band": r["band"]}
        ref.append(base | {"move": r["solution"], "kind": "solution", **reference})
        for m in r["wrong_moves"]:
            ref.append(base | {"move": m, "kind": "wrong", **reference})
            for n in candidates:
                cand.append(base | {"move": m, "kind": "wrong", "nodes": n, "hash_mb": cand_hash})
    cand.sort(key=lambda t: -t["nodes"])
    return ref + cand


_BASE: dict | None = None
_EVS: dict[tuple[int, int], StockfishEvaluator] = {}


def _init_worker(base: dict) -> None:
    global _BASE
    _BASE = base


def _work(t: dict) -> dict:
    k = (t["nodes"], t["hash_mb"])
    if k not in _EVS:
        _EVS[k] = StockfishEvaluator(_BASE | {"nodes": t["nodes"], "hash_mb": t["hash_mb"]})
    t0 = time.perf_counter()
    a = _EVS[k].analyse_move(chess.Board(t["fen"]), chess.Move.from_uci(t["move"]))
    sec = time.perf_counter() - t0
    a = dict(a)
    a["nodes_searched"] = a.pop("nodes")  # keep "nodes" = the task's node limit (part of the key)
    return {k2: t[k2] for k2 in ("id", "move", "kind", "nodes", "hash_mb", "band")} | a | {"sec": round(sec, 4)}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_searches(tasks: list[dict], base: dict, out_dir: Path, workers: int, run_settings: dict) -> dict[str, dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    settings_path = out_dir / "settings.json"
    if settings_path.exists():
        prev = json.loads(settings_path.read_text())
        if prev != run_settings:
            raise RuntimeError(f"{out_dir} was started with different settings:\n{prev}\nvs\n{run_settings}")
    else:
        settings_path.write_text(json.dumps(run_settings, indent=2) + "\n")
    partial = out_dir / "searches.partial.jsonl"
    done = {task_key(r): r for r in _read_jsonl(partial)} if partial.exists() else {}
    todo = [t for t in tasks if task_key(t) not in done]
    print(f"{len(tasks)} searches: {len(done)} done, {len(todo)} to run, {workers} workers", flush=True)
    t0 = time.time()
    if todo:
        ctx = mp.get_context("spawn")
        with open(partial, "a") as f, ctx.Pool(workers, _init_worker, (base,)) as pool:
            for i, res in enumerate(pool.imap(_work, todo, chunksize=1), 1):
                f.write(json.dumps(res) + "\n")
                f.flush()
                done[task_key(res)] = res
                if i % 20 == 0 or i == len(todo):
                    el = time.time() - t0
                    left = sum(1 for t in todo[i:] if t["nodes"] >= 1_000_000)
                    print(f"  {i}/{len(todo)}  {el / 60:.1f} min  ({left} reference searches left)", flush=True)
    run_searches.last_wall_s = time.time() - t0
    run_searches.last_n = len(todo)
    missing = [task_key(t) for t in tasks if task_key(t) not in done]
    if missing:
        raise RuntimeError(f"{len(missing)} searches missing, e.g. {missing[:3]}")
    with open(out_dir / "searches.jsonl", "w") as f:
        for t in tasks:
            f.write(json.dumps(done[task_key(t)]) + "\n")
    partial.unlink(missing_ok=True)
    settings_path.unlink(missing_ok=True)
    return {task_key(t): done[task_key(t)] for t in tasks}


# ---------------------------------------------------------------- metrics


def _ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 2:
        return None
    rx, ry = _ranks(x), _ranks(y)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    sy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return None if sx == 0 or sy == 0 else sxy / (sx * sy)


def pairwise_ordering(groups: list[list[tuple[float, float]]]) -> dict:
    """Within-position move ordering, over pairs of (true, cand) rewards.

    Pairs tied under the true reward are counted apart; among the rest, ``agree`` = same order,
    ``disagree`` = reversed, ``cand_tie`` = the candidate can't tell them apart.
    """
    c = {"pairs": 0, "true_tie": 0, "agree": 0, "disagree": 0, "cand_tie": 0}
    for g in groups:
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                c["pairs"] += 1
                st = (g[i][0] > g[j][0]) - (g[i][0] < g[j][0])
                sc = (g[i][1] > g[j][1]) - (g[i][1] < g[j][1])
                if st == 0:
                    c["true_tie"] += 1
                elif sc == 0:
                    c["cand_tie"] += 1
                elif sc == st:
                    c["agree"] += 1
                else:
                    c["disagree"] += 1
    decided = c["agree"] + c["disagree"] + c["cand_tie"]
    c["agree_rate"] = c["agree"] / decided if decided else None
    return c


def bucket(r: float) -> str:
    return "keeps" if r >= 0.9 else "loses" if r <= -0.9 else "middle"


def error_stats(pairs: list[tuple[float, float]]) -> dict:
    """``pairs`` = (true, cand) rewards."""
    if not pairs:
        return {"n": 0}
    errs = [c - t for t, c in pairs]
    ab = [abs(e) for e in errs]
    return {
        "n": len(pairs),
        "mae": statistics.fmean(ab),
        "rmse": math.sqrt(statistics.fmean(e * e for e in errs)),
        "bias": statistics.fmean(errs),
        "max_abs": max(ab),
        "share_abs_gt_0.05": sum(a > 0.05 for a in ab) / len(ab),
        "share_abs_gt_0.1": sum(a > 0.1 for a in ab) / len(ab),
        "share_abs_gt_0.25": sum(a > 0.25 for a in ab) / len(ab),
        "spearman": spearman([t for t, _ in pairs], [c for _, c in pairs]),
        "same_bucket": sum(bucket(t) == bucket(c) for t, c in pairs) / len(pairs),
    }


# ---------------------------------------------------------------- analysis


def analyze(rows: list[dict], searches: dict[str, dict], reference: dict, candidates: list[int], cand_hash: int) -> dict:
    def get(pid, move, nodes, h):
        return searches[f"{pid}|{move}|{nodes}|{h}"]

    rn, rh = reference["nodes"], reference["hash_mb"]
    anchors, moves = [], []
    for r in rows:
        pid = position_id(r)
        sol = get(pid, r["solution"], rn, rh)
        anchors.append({"id": pid, "band": r["band"], "wp_2m": r["wp_2m"], "wp_10m": sol["wp"],
                        "diff": r["wp_2m"] - sol["wp"], "wdl_2m": [r["w_2m"], r["d_2m"], r["l_2m"]],
                        "wdl_10m": [sol["w"], sol["d"], sol["l"]]})
        for m in r["wrong_moves"]:
            ref = get(pid, m, rn, rh)
            true = dense_reward_from_wp(ref["wp"], sol["wp"])
            row = {"id": pid, "band": r["band"], "move": m, "wp_solution_10m": sol["wp"], "wp_10m": ref["wp"],
                   "true": true, "score_cp_10m": ref["score_cp"], "score_mate_10m": ref["score_mate"]}
            for n in candidates:
                c = get(pid, m, n, cand_hash)
                cr = dense_reward_from_wp(c["wp"], sol["wp"])
                row |= {f"wp_{n}": c["wp"], f"cand_{n}": cr, f"err_{n}": cr - true}
            moves.append(row)

    def anchor_block(a):
        ab = [abs(x["diff"]) for x in a]
        return {"n": len(a), "mean_abs": statistics.fmean(ab), "signed_mean": statistics.fmean(x["diff"] for x in a),
                **{f"abs_{k}": v for k, v in _quantiles(ab).items()},
                "n_identical_wdl": sum(x["wdl_2m"] == x["wdl_10m"] for x in a),
                "n_abs_gt_0.001": sum(v > 0.001 for v in ab), "n_abs_gt_0.01": sum(v > 0.01 for v in ab),
                "n_abs_gt_0.05": sum(v > 0.05 for v in ab)}

    bands = sorted({r["band"] for r in rows})
    anchor_check = {"overall": anchor_block(anchors),
                    "by_band": {str(b): anchor_block([a for a in anchors if a["band"] == b]) for b in bands},
                    "largest": sorted(anchors, key=lambda a: -abs(a["diff"]))[:15]}

    def comp_block(ms, n):
        pairs = [(m["true"], m[f"cand_{n}"]) for m in ms]
        groups: dict[str, list] = {}
        for m in ms:
            groups.setdefault(m["id"], []).append((m["true"], m[f"cand_{n}"]))
        wp_err = [abs(m[f"wp_{n}"] - m["wp_10m"]) for m in ms]
        return error_stats(pairs) | {
            "wp_mae": statistics.fmean(wp_err) if wp_err else None,
            "middle_only": error_stats([p for p in pairs if bucket(p[0]) == "middle"]),
            "ordering": pairwise_ordering([g for g in groups.values() if len(g) >= 2]),
        }

    comparison = {str(n): {"overall": comp_block(moves, n),
                           "by_band": {str(b): comp_block([m for m in moves if m["band"] == b], n) for b in bands}}
                  for n in candidates}
    true_buckets = {k: sum(bucket(m["true"]) == k for m in moves) for k in ("keeps", "middle", "loses")}
    counts = {"positions": len(rows), "engine_wrong_moves": len(moves),
              "draw_moves": sum(len(r["draw_moves"]) for r in rows), "true_buckets": true_buckets}

    timing: dict[str, dict] = {}
    for s in searches.values():
        timing.setdefault(f"{s['nodes']}n/{s['hash_mb']}MB", []).append(s["sec"])
    timing_local = {k: {"n": len(v), "mean_s": statistics.fmean(v), "p50_s": _quantiles(v)["median"],
                        "p95_s": sorted(v)[int(0.95 * (len(v) - 1))], "max_s": max(v), "total_cpu_s": sum(v)}
                    for k, v in sorted(timing.items(), key=lambda kv: int(kv[0].split("n/")[0]))}
    return {"anchor_check": anchor_check, "comparison": comparison, "counts": counts,
            "timing_local": timing_local, "moves": moves}


def format_report(res: dict, candidates: list[int]) -> str:
    a = res["anchor_check"]["overall"]
    lines = [f"Counts: {res['counts']}",
             f"2M anchor vs 10M: mean |diff| {a['mean_abs']:.5f}, max {a['abs_max']:.4f}, identical W/D/L "
             f"{a['n_identical_wdl']}/{a['n']}, >0.01: {a['n_abs_gt_0.01']}, >0.05: {a['n_abs_gt_0.05']}",
             "N        MAE     RMSE    bias    max|e|  >0.1    rho     bucket  order   s/search(local)"]
    for n in candidates:
        c = res["comparison"][str(n)]["overall"]
        tk = next(k for k in res["timing_local"] if k.startswith(f"{n}n/"))
        lines.append(f"{n:<8} {c['mae']:.4f}  {c['rmse']:.4f}  {c['bias']:+.4f} {c['max_abs']:.3f}   "
                     f"{c['share_abs_gt_0.1']:.3f}   {c['spearman'] or float('nan'):.3f}   {c['same_bucket']:.3f}   "
                     f"{c['ordering']['agree_rate'] or float('nan'):.3f}   {res['timing_local'][tk]['mean_s']:.4f}")
    return "\n".join(lines)


# ---------------------------------------------------------------- CLI


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Stockfish node-limit pilot (local accuracy).")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--build-input", action="store_true")
    g.add_argument("--run", action="store_true")
    g.add_argument("--analyze", action="store_true")
    ap.add_argument("--config", default="configs/rewards.yaml")
    ap.add_argument("--seed", type=int, default=None, help="Sampling seed (required for --build-input)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--per-band", type=int, default=None, help="Override pilot.per_band (smoke tests)")
    ap.add_argument("--ids", default=None, help="Override pilot.ids (smoke tests)")
    ap.add_argument("--out-dir", default=None, help="Override pilot.out_dir (smoke tests)")
    ap.add_argument("--reference-nodes", type=int, default=None, help="Override the reference node count (smoke tests)")
    ap.add_argument("--candidates", default=None, help="Comma-separated override of the candidate node counts (smoke tests)")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    sf = load_config(args.config)["stockfish"]
    pcfg = sf["pilot"]
    out_dir = Path(args.out_dir or pcfg["out_dir"])
    reference = dict(pcfg["reference"])
    if args.reference_nodes:
        reference["nodes"] = args.reference_nodes
    candidates = [int(x) for x in args.candidates.split(",")] if args.candidates else list(pcfg["candidates"])
    cand_hash = pcfg["candidate_hash_mb"]

    if args.build_input:
        if args.seed is None:
            sys.exit("--build-input needs --seed")
        rows = build_input(pcfg, sf["solution"]["pool_ids"], args.seed, args.per_band or pcfg["per_band"], Path(args.ids or pcfg["ids"]), out_dir)
        n_wrong = sum(len(r["wrong_moves"]) for r in rows)
        print(f"{len(rows)} positions, {n_wrong} engine wrong moves, "
              f"{sum(len(r['draw_moves']) for r in rows)} drawing moves -> {out_dir / 'pilot_input.jsonl'}")
        (out_dir / "input_info.json").write_text(json.dumps({
            "seed": args.seed, "per_band": args.per_band or pcfg["per_band"], "min_wrong": pcfg["min_wrong"],
            "n_positions": len(rows), "n_engine_wrong_moves": n_wrong,
            "screen": pcfg["screen"], "solution_wp": pcfg["solution_wp"], "git_commit": _git_commit(),
            "created_utc": datetime.now(timezone.utc).isoformat()}, indent=2) + "\n")
        return

    input_path = out_dir / "pilot_input.jsonl"
    rows = _read_jsonl(input_path)
    base = engine_settings(sf, "pilot", nodes=reference["nodes"], hash_mb=reference["hash_mb"])
    base = {k: base[k] for k in ("version", "path", "threads")}

    if args.run:
        run_settings = {"base": base, "reference": reference, "candidates": candidates,
                        "candidate_hash_mb": cand_hash, "input_sha256": _sha256_file(input_path)}
        started = datetime.now(timezone.utc).isoformat()
        tasks = build_tasks(rows, reference, candidates, cand_hash)
        searches = run_searches(tasks, base, out_dir, args.workers, run_settings)
        with StockfishEvaluator(base | reference) as ev:
            engine_info = {k: v for k, v in ev.info().items() if not k.startswith("cache_")}
        (out_dir / "run_info.json").write_text(json.dumps({
            "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
            "settings": run_settings, "engine": engine_info,
            "bench_signature": bench_signature(resolve_binary(base)),
            "n_searches": len(tasks), "n_searched_this_session": run_searches.last_n,
            "wall_s_this_session": round(run_searches.last_wall_s, 1), "workers": args.workers,
            "platform": platform.platform(), "cpu": _cpu_name(), "python": sys.version.split()[0],
            "python_chess": chess.__version__, "git_commit": _git_commit()}, indent=2) + "\n")
    else:
        searches = {task_key(s): s for s in _read_jsonl(out_dir / "searches.jsonl")}

    res = analyze(rows, searches, reference, candidates, cand_hash)
    with open(out_dir / "moves.jsonl", "w") as f:
        for m in res["moves"]:
            f.write(json.dumps(m) + "\n")
    for name in ("anchor_check", "comparison", "timing_local"):
        (out_dir / f"{name}.json").write_text(json.dumps(res[name], indent=2) + "\n")
    (out_dir / "counts.json").write_text(json.dumps(res["counts"], indent=2) + "\n")
    report = format_report(res, candidates)
    (out_dir / "report.txt").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
