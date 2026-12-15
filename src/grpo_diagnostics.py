"""GRPO pilot diagnostics (2026-12-14): sharpening vs. memorization, and the zero-advantage groups.

The 500-step LR pilot (WRITEUP §6h.4) raised the sampled training reward (0.07 → 0.33 at lr 1e-5) without
changing greedy dev accuracy. Two checks:

1. ``greedy-pool``: greedy first-move output of a model on every one of the 16,000 GRPO pool positions,
   decoded exactly like the dev eval (``src.evaluate`` backends: vLLM temperature 0, max_tokens 16; the
   v1 prompt). Run for the SFT model and for the step-500 lr-1e-5 pilot checkpoint. Scored with the
   pool filter's rule (``src.grpo_pool.score_sample``: correct = the solution or any mate; wrong; illegal;
   unparseable), which matches the binary training reward's cases.
2. ``analyze`` (CPU): splits the pool into the 4,000 positions the training run saw (``prompt_ids.jsonl``,
   one pass, 8 per step) and the 12,000 it never saw, and compares SFT vs. GRPO greedy on each:
     - memorization: GRPO greedy beats SFT greedy on *seen* positions only;
     - generalization: GRPO greedy beats SFT greedy on seen and unseen positions;
     - sharpening: greedy unchanged on both (outputs mostly identical), while the sampled training
       solve rate climbs from the SFT's sampled rate (pool screen, 16 samples) toward the SFT's greedy
       rate on the same positions.
   ``pattern`` applies these criteria mechanically (exact McNemar at ``alpha``); the numbers behind it are
   all in ``summary.json``. Per 50-step window it also lines up, on that window's 400 positions: the
   sampled training solve rate, the SFT screen's sampled rate, SFT greedy and GRPO greedy accuracy.
   With a run that logged ``groups.jsonl`` (train_grpo since 2026-12-14) it also breaks the zero-std
   groups down into all-correct / all-wrong (legal) / all-illegal per step, and checks the zero-std
   fraction against TRL's logged ``frac_reward_zero_std``.

Dense pilot (2026-12-14): the same analysis for grpo-pilot-dense-lr1e-5-s0 (same seed 0 → same prompt order, so
the same 4,000 seen positions), written to diagnostics/dense/ (``--out dense``), with ``--compare`` = the binary
step-500 model for a head-to-head on identical positions. The group breakdown adds binary_zero_std_frac and
signal_beyond_binary_frac (groups the binary reward would have zeroed but the dense reward gives variance).

Moves (2026-12-15): ``moves`` reads groups.jsonl from runs that logged the sampled moves (train_grpo since
2026-12-15) and answers whether the all-wrong groups are one wrong move sampled 16 times or many different
wrong moves: distinct moves per group, the most frequent move's share, and whether it equals a greedy model's
output on that position (SFT, the pilot's step-500 model) → diagnostics/moves/.

Run: python -m src.grpo_diagnostics greedy-pool --config configs/grpo.yaml --model <path|hub id> --label sft --seed 0
     python -m src.grpo_diagnostics analyze --config configs/grpo.yaml --sft sft --grpo grpo-lr1e-5-step500 \
        --train-run grpo-pilot-binary-lr1e-5-s0 [--groups-run grpo-pilot-binary-lr1e-5-s0-groups]
     python -m src.grpo_diagnostics analyze --config configs/grpo.yaml --sft sft --grpo grpo-dense-lr1e-5-step500 \
        --train-run grpo-pilot-dense-lr1e-5-s0 --groups-run grpo-pilot-dense-lr1e-5-s0 --out dense \
        --compare grpo-lr1e-5-step500
     python -m src.grpo_diagnostics moves --config configs/grpo.yaml \
        --runs grpo-pilot-binary-lr1e-5-s0-moves:sft,grpo-lr1e-5-step500 grpo-pilot-dense-lr1e-5-s0-moves:sft,grpo-dense-lr1e-5-step500
Outputs: {pilot.results_dir}/diagnostics/pool-greedy/{label}/{positions.jsonl, metrics.json, run_info.json};
         {pilot.results_dir}/diagnostics/{summary.json, windows.csv, groups_by_step.csv}.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import chess

from src.data import load_config
from src.grpo_pilot_analyze import mcnemar_exact
from src.grpo_pool import STATUSES, score_sample
from src.prompts import PROMPT_VERSION, build_messages
from src.solution_wp import _git_commit, load_pool, position_id
from src.train_grpo import CORRECT_CASES, GROUP_CLASSES, WRONG_CASES, move_key

SCREEN_BINS = ((1, 3), (4, 7), (8, 11), (12, 15))  # SFT correct samples of 16 in the pool screen


def diag_dir(cfg: dict) -> Path:
    return Path(cfg["pilot"]["results_dir"]) / "diagnostics"


# --- 1. greedy on the pool ------------------------------------------------------


def greedy_pool(rows: list[dict], backend, batch_size: int) -> list[dict]:
    """One greedy output per pool position, scored correct / wrong / illegal / unparseable."""
    out = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        texts = backend.generate([build_messages(chess.Board(r["fen"])) for r in chunk])
        for r, t in zip(chunk, texts, strict=True):
            board, sol = chess.Board(r["fen"]), chess.Move.from_uci(r["solution"])
            out.append({"id": position_id(r), "band": r["band"], "ply": r["ply"], "solution": r["solution"],
                        "output": t, "status": score_sample(t, board, sol)})
        print(f"greedy {min(start + batch_size, len(rows))}/{len(rows)} positions", flush=True)
    return out


def status_rates(records: list[dict]) -> dict:
    n = len(records)
    c = Counter(r["status"] for r in records)
    return {"n": n} | {f"{s}_rate": (c.get(s, 0) / n if n else None) for s in STATUSES}


def run_greedy_pool(args) -> dict:
    from src.evaluate import BACKENDS, _gpu_name, _versions

    cfg = load_config(args.config)
    ecfg = load_config(args.eval_config)
    rows = load_pool(cfg["data"]["pool"], cfg["data"]["pool_ids"])
    if args.limit:
        rows = rows[: args.limit]
    max_tokens = ecfg["decoding"]["max_tokens"]
    if ecfg["decoding"]["temperature"] != 0:
        raise ValueError("The dev-eval decoding must be greedy (temperature 0)")
    backend = BACKENDS[args.backend](args.model, max_tokens, args.seed)
    t0 = time.time()
    records = greedy_pool(rows, backend, ecfg["batch_size"])
    seconds = time.time() - t0
    out = diag_dir(cfg) / "pool-greedy" / args.label
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "positions.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    by_band = {}
    for b in sorted({r["band"] for r in records}):
        by_band[str(b)] = status_rates([r for r in records if r["band"] == b])
    metrics = status_rates(records) | {"by_band": by_band}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    run_info = {"finished_utc": datetime.now(timezone.utc).isoformat(), "label": args.label, "model": args.model,
                "backend": args.backend, "dtype": getattr(backend, "dtype", None), "gpu": _gpu_name(),
                "decoding": {"temperature": 0, "max_tokens": max_tokens, "note": "same backend + params as src.evaluate"},
                "seed": args.seed, "n_positions": len(rows), "limit": args.limit, "prompt_version": PROMPT_VERSION,
                "seconds": seconds, "versions": _versions(), "git_commit": _git_commit()}
    (out / "run_info.json").write_text(json.dumps(run_info, indent=2) + "\n")
    print(json.dumps({k: v for k, v in metrics.items() if k != "by_band"}, indent=2))
    return metrics


# --- 2. analysis -----------------------------------------------------------------


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def first_seen_step(prompt_ids: list[dict]) -> dict[str, int]:
    """Position id → the training step that used it (first one, if a position repeats)."""
    seen: dict[str, int] = {}
    for rec in sorted(prompt_ids, key=lambda r: r["step"]):
        for i in rec["prompt_ids"]:
            seen.setdefault(i, rec["step"])
    return seen


def compare_greedy(a: dict[str, dict], b: dict[str, dict], ids: list[str]) -> dict:
    """SFT (a) vs. GRPO (b) greedy on ``ids``: accuracy, McNemar on correctness, identical outputs, transitions."""
    if not ids:
        return {"n": 0}
    ca = {i: a[i]["status"] == "correct" for i in ids}
    cb = {i: b[i]["status"] == "correct" for i in ids}
    n = len(ids)
    trans = Counter(f"{a[i]['status']}->{b[i]['status']}" for i in ids)
    return {
        "n": n,
        "sft_acc": sum(ca.values()) / n,
        "grpo_acc": sum(cb.values()) / n,
        "delta": (sum(cb.values()) - sum(ca.values())) / n,
        "sft_illegal_rate": sum(a[i]["status"] in ("illegal", "unparseable") for i in ids) / n,
        "grpo_illegal_rate": sum(b[i]["status"] in ("illegal", "unparseable") for i in ids) / n,
        "mcnemar": mcnemar_exact(cb, ca) | {"note": "only_first = GRPO-only correct, only_second = SFT-only correct"},
        "same_output_frac": sum(a[i]["output"].strip().lower() == b[i]["output"].strip().lower() for i in ids) / n,
        "transitions": dict(sorted(trans.items())),
    }


def classify_pattern(seen: dict, unseen: dict, alpha: float) -> dict:
    """Mechanical reading of the seen / unseen greedy comparison (criteria in the module docstring)."""
    def gain(c):
        return c["n"] > 0 and c["delta"] > 0 and c["mcnemar"]["p"] < alpha

    def loss(c):
        return c["n"] > 0 and c["delta"] < 0 and c["mcnemar"]["p"] < alpha

    gs, gu = gain(seen), gain(unseen)
    if gs and gu:
        p = "generalization"
    elif gs:
        p = "memorization"
    elif gu:
        p = "unseen-only gain (unexpected)"
    elif loss(seen) or loss(unseen):
        p = "greedy got worse"
    else:
        p = "no greedy change (consistent with sharpening if the sampled rate rose toward SFT greedy)"
    return {"pattern": p, "alpha": alpha, "seen_gain_significant": gs, "unseen_gain_significant": gu}


def screen_bins(a: dict, b: dict, ids: list[str], screen: dict[str, int]) -> dict:
    out = {}
    for lo, hi in SCREEN_BINS:
        sub = [i for i in ids if lo <= screen.get(i, -1) <= hi]
        c = compare_greedy(a, b, sub)
        out[f"{lo}-{hi}"] = {k: c.get(k) for k in ("n", "sft_acc", "grpo_acc", "delta", "same_output_frac")} | {
            "screen_sampled_rate": (sum(screen[i] for i in sub) / (16 * len(sub))) if sub else None}
    return out


def train_solve_by_step(run_dir: Path) -> dict[int, float]:
    """Sampled solve fraction (solution + checkmate) per training step, from timing.json."""
    out = {}
    for s in json.loads((run_dir / "timing.json").read_text()).get("steps", []):
        cases, n = s.get("cases") or {}, s.get("completions") or 0
        if n:
            out[s["step"]] = (cases.get("solution", 0) + cases.get("checkmate", 0)) / n
    return out


def windows(a: dict, b: dict, seen: dict[str, int], solve: dict[int, float], screen: dict[str, int],
            size: int = 50, groups_solve: dict[str, float] | None = None) -> list[dict]:
    """Per window of training steps, on the positions trained in it: sampled training solve rate vs.
    the SFT screen's sampled rate vs. SFT greedy vs. GRPO step-500 greedy."""
    if not seen:
        return []
    last = max(seen.values())
    rows = []
    for lo in range(1, last + 1, size):
        hi = lo + size - 1
        ids = [i for i, s in seen.items() if lo <= s <= hi]
        if not ids:
            continue
        st = [v for k, v in solve.items() if lo <= k <= hi]
        n = len(ids)
        row = {"steps": f"{lo}-{hi}", "n_positions": n,
               "train_sampled_solve": sum(st) / len(st) if st else None,
               "screen_sampled_solve": sum(screen[i] for i in ids if i in screen) / (16 * n),
               "sft_greedy_acc": sum(a[i]["status"] == "correct" for i in ids) / n,
               "grpo500_greedy_acc": sum(b[i]["status"] == "correct" for i in ids) / n}
        if groups_solve:
            g = [groups_solve[i] for i in ids if i in groups_solve]
            row["groups_run_sampled_solve"] = sum(g) / len(g) if g else None
        rows.append(row)
    return rows


def binary_zero_std(g: dict) -> bool:
    """Would this group have zero reward variance under the binary −1/0/1 reward? (From its cases alone:
    all correct, all legal-but-wrong, or all illegal.)"""
    n, cases = g["n"], g["cases"]
    return any(sum(cases.get(c, 0) for c in kind) == n for kind in (CORRECT_CASES, WRONG_CASES, ("illegal",)))


def groups_by_step(groups: list[dict]) -> list[dict]:
    """Per step: number of groups and the fraction in each class (GROUP_CLASSES), plus zero_std_frac,
    binary_zero_std_frac (groups whose cases would give zero variance under the binary reward) and
    signal_beyond_binary_frac (groups with reward variance that the binary reward would have zeroed: under the
    dense reward, mostly all-wrong groups whose wrong moves the engine scores differently; 0 for binary)."""
    rows = []
    for rec in sorted(groups, key=lambda r: r["step"]):
        gs = list(rec["groups"].values())
        n = len(gs)
        c = Counter(g["class"] for g in gs)
        bz = [binary_zero_std(g) for g in gs]
        rows.append({"step": rec["step"], "n_groups": n} |
                    {f"{k}_frac": (c.get(k, 0) / n if n else None) for k in GROUP_CLASSES} |
                    {"zero_std_frac": (1 - c.get("mixed", 0) / n) if n else None,
                     "binary_zero_std_frac": (sum(bz) / n) if n else None,
                     "signal_beyond_binary_frac": (sum(z and g["class"] == "mixed" for z, g in zip(bz, gs)) / n)
                     if n else None})
    return rows


def window_means(rows: list[dict], size: int = 50) -> list[dict]:
    if not rows:
        return []
    keys = [k for k in rows[0] if k.endswith("_frac")]
    out = []
    for lo in range(0, len(rows), size):
        w = rows[lo:lo + size]
        out.append({"steps": f"{w[0]['step']}-{w[-1]['step']}"} |
                   {k: sum(r[k] for r in w) / len(w) for k in keys})
    return out


def zero_std_vs_trl(rows: list[dict], log_history: list[dict]) -> dict:
    """Our zero-std fraction vs. TRL's logged frac_reward_zero_std (should agree step by step)."""
    trl = {e["step"]: e["frac_reward_zero_std"] for e in log_history if "frac_reward_zero_std" in e and "step" in e}
    diffs = [abs(r["zero_std_frac"] - trl[r["step"]]) for r in rows if r["step"] in trl]
    return {"steps_compared": len(diffs), "max_abs_diff": max(diffs) if diffs else None}


def groups_solve_rate(groups: list[dict]) -> dict[str, float]:
    """Position id → sampled solve fraction of its group at the step it was trained (groups run)."""
    out = {}
    for rec in groups:
        for i, g in rec["groups"].items():
            out.setdefault(i, sum(g["cases"].get(c, 0) for c in ("solution", "checkmate")) / g["n"])
    return out


# --- 3. sampled moves per group (2026-12-15) -------------------------------------

DISTINCT_BINS = ((1, 1), (2, 3), (4, 8), (9, 16), (17, 32))  # 17-32: 32 completions per prompt


def group_move_stats(g: dict) -> dict:
    """Distinct sampled moves in one group, the most frequent one (ties: alphabetical last) and its share."""
    moves = g["moves"]
    mode, m = max(moves.items(), key=lambda kv: (kv[1]["n"], kv[0]))
    out = {"distinct": len(moves), "mode": mode, "mode_n": m["n"], "mode_share": m["n"] / g["n"],
           "mode_case": m["case"], "varies": any(x.get("varies") for x in moves.values())}
    return out


def _bucket(g: dict) -> str:
    """Group class, with dense all-wrong groups split by whether every move scored the floor (−1)."""
    if g["class"] == "all_wrong" and g["reward_min"] == -1:
        return "all_wrong_at_floor"
    return g["class"]


def moves_windows(groups: list[dict], greedy: dict[str, dict[str, str]], size: int = 50) -> list[dict]:
    """Per window of steps and per bucket (class; all_wrong_at_floor = all-wrong groups at reward −1, i.e. the
    dense reward's full blunders; under binary every all-wrong group scores 0): group count, mean distinct moves,
    the distinct-move histogram (DISTINCT_BINS), the mode's mean share, and how often the mode equals each greedy
    model's output on that position."""
    if not groups:
        return []
    acc: dict[tuple, list] = {}
    for rec in groups:
        w = (rec["step"] - 1) // size
        for pid, g in rec["groups"].items():
            if "moves" not in g:
                raise ValueError("groups.jsonl has no moves: train_grpo logs them since 2026-12-15")
            x = group_move_stats(g)
            for lbl, gr in greedy.items():
                x[f"mode_is_{lbl}"] = (gr[pid] == x["mode"]) if pid in gr else None
            acc.setdefault((w, _bucket(g)), []).append(x)
    rows = []
    for (w, b), xs in sorted(acc.items()):
        n = len(xs)
        row = {"steps": f"{w * size + 1}-{(w + 1) * size}", "bucket": b, "n_groups": n,
               "mean_distinct": sum(x["distinct"] for x in xs) / n,
               "mean_mode_share": sum(x["mode_share"] for x in xs) / n}
        for lo, hi in DISTINCT_BINS:
            row[f"distinct_{lo}-{hi}_frac" if lo != hi else f"distinct_{lo}_frac"] = (
                sum(lo <= x["distinct"] <= hi for x in xs) / n)
        for lbl in greedy:
            vals = [x[f"mode_is_{lbl}"] for x in xs if x.get(f"mode_is_{lbl}") is not None]
            row[f"mode_is_{lbl}_greedy_frac"] = sum(vals) / len(vals) if vals else None
        rows.append(row)
    return rows


def distinct_histogram(groups: list[dict], bucket: str, steps: tuple[int, int] = (1, 10**9)) -> dict[int, int]:
    h = Counter()
    for rec in groups:
        if steps[0] <= rec["step"] <= steps[1]:
            h.update(len(g["moves"]) for g in rec["groups"].values() if _bucket(g) == bucket)
    return dict(sorted(h.items()))


def moves_summary(groups: list[dict], greedy: dict[str, dict[str, str]]) -> dict:
    """Run-level answer: in all-wrong groups, is it one wrong move 16 times or many different ones?"""
    out = {}
    for half, rng in (("steps_1-250", (1, 250)), ("steps_251-500", (251, 500)), ("all", (1, 10**9))):
        sel = [rec for rec in groups if rng[0] <= rec["step"] <= rng[1]]
        per = {}
        for b in ("all_wrong", "all_wrong_at_floor", "all_illegal", "zero_std_other", "mixed", "all_correct"):
            xs = [(pid, g) for rec in sel for pid, g in rec["groups"].items() if _bucket(g) == b]
            if not xs:
                continue
            st = [group_move_stats(g) for _, g in xs]
            n = len(st)
            d = {"n_groups": n, "mean_distinct": sum(x["distinct"] for x in st) / n,
                 "one_move_frac": sum(x["distinct"] == 1 for x in st) / n,
                 "mean_mode_share": sum(x["mode_share"] for x in st) / n,
                 "distinct_hist": distinct_histogram(sel, b)}
            for lbl, gr in greedy.items():
                v = [gr[pid] == group_move_stats(g)["mode"] for pid, g in xs if pid in gr]
                d[f"mode_is_{lbl}_greedy_frac"] = sum(v) / len(v) if v else None
            per[b] = d
        out[half] = per
    out["moves_with_varying_reward"] = sum(group_move_stats(g)["varies"] for rec in groups for g in rec["groups"].values())
    return out


def analyze_moves(cfg: dict, runs: list[tuple[str, list[str]]], out: str | None = None) -> dict:
    """``runs``: (run name, greedy labels to compare each group's mode with, e.g. ["sft", "grpo-lr1e-5-step500"]).
    Writes diagnostics/moves/ (or diagnostics/moves/{out}/)."""
    root = Path(cfg["pilot"]["results_dir"])
    d = diag_dir(cfg)
    out_dir = d / "moves" / out if out else d / "moves"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for run, labels in runs:
        groups = read_jsonl(root / run / "groups.jsonl")
        greedy = {lbl: {r["id"]: move_key(r["output"]) for r in read_jsonl(d / "pool-greedy" / lbl / "positions.jsonl")}
                  for lbl in labels}
        rows = moves_windows(groups, greedy)
        write_csv(out_dir / f"{run}_windows.csv", rows)
        grows = groups_by_step(groups)
        summary[run] = {"greedy_labels": labels, "summary": moves_summary(groups, greedy),
                        "class_windows": window_means(grows), "windows": rows}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def print_moves(s: dict) -> None:
    for run, r in s.items():
        print(f"\n== {run}")
        for half, per in r["summary"].items():
            if not isinstance(per, dict):
                continue
            print(f"  {half}:")
            for b, x in per.items():
                extra = " ".join(f"mode=={k[8:-12]} {100 * v:.0f}%" for k, v in x.items()
                                 if k.startswith("mode_is_") and v is not None)
                print(f"    {b:<19} n {x['n_groups']:>5}  distinct {x['mean_distinct']:.2f}  one move "
                      f"{100 * x['one_move_frac']:5.1f}%  mode share {100 * x['mean_mode_share']:5.1f}%  {extra}")
        print("  moves whose reward varied (should be 0):", r["summary"]["moves_with_varying_reward"])


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def analyze(cfg: dict, sft: str, grpo: str, train_run: str, groups_run: str | None, alpha: float,
            out: str | None = None, compare: str | None = None) -> dict:
    """``out``: write summary.json / windows.csv / groups_by_step.csv to diagnostics/{out}/ instead of
    diagnostics/ (pool-greedy results are always read from diagnostics/pool-greedy/). ``compare``: another
    pool-greedy label (e.g. the binary step-500 model) compared head to head with ``grpo`` on the same
    seen / unseen positions (only meaningful when both runs used the same prompt order)."""
    root = Path(cfg["pilot"]["results_dir"])
    d = diag_dir(cfg)
    a = {r["id"]: r for r in read_jsonl(d / "pool-greedy" / sft / "positions.jsonl")}
    b = {r["id"]: r for r in read_jsonl(d / "pool-greedy" / grpo / "positions.jsonl")}
    if set(a) != set(b):
        raise ValueError(f"{sft} and {grpo} cover different positions ({len(a)} vs {len(b)})")
    load_pool(cfg["data"]["pool"], cfg["data"]["pool_ids"])  # checks the pool file against the committed ids
    screen = {f"{r['PuzzleId']}:{r['ply']}": r["n_correct"] for r in read_jsonl(Path(cfg["data"]["pool"]))}
    seen = first_seen_step(read_jsonl(root / train_run / "prompt_ids.jsonl"))
    if not set(seen) <= set(a):
        raise ValueError("The training run used positions outside the greedy results (a --limit run?)")
    ids_seen = [i for i in a if i in seen]
    ids_unseen = [i for i in a if i not in seen]

    comp = {"all": compare_greedy(a, b, list(a)), "seen": compare_greedy(a, b, ids_seen),
            "unseen": compare_greedy(a, b, ids_unseen)}
    summary = {
        "sft": sft, "grpo": grpo, "train_run": train_run, "groups_run": groups_run,
        "n_seen": len(ids_seen), "n_unseen": len(ids_unseen),
        "greedy": comp,
        "pattern": classify_pattern(comp["seen"], comp["unseen"], alpha),
        "by_screen_bin": {"seen": screen_bins(a, b, ids_seen, screen), "unseen": screen_bins(a, b, ids_unseen, screen)},
    }
    if compare:
        o = {r["id"]: r for r in read_jsonl(d / "pool-greedy" / compare / "positions.jsonl")}
        if set(o) != set(a):
            raise ValueError(f"{compare} covers different positions than {grpo}")
        summary["vs_compare"] = {
            "compare": compare, "note": f"sft_* = {compare}, grpo_* = {grpo}; mcnemar only_first = {grpo} only correct",
            **{k: compare_greedy(o, b, ids) for k, ids in (("all", list(a)), ("seen", ids_seen), ("unseen", ids_unseen))}}
    gsolve, grows = None, []
    if groups_run:
        groups = read_jsonl(root / groups_run / "groups.jsonl")
        grows = groups_by_step(groups)
        gsolve = groups_solve_rate(groups)
        lh_path = root / groups_run / "log_history.json"
        summary["groups"] = {
            "windows": window_means(grows),
            "check_vs_trl_frac_reward_zero_std": (zero_std_vs_trl(grows, json.loads(lh_path.read_text()))
                                                  if lh_path.exists() else None),
            "prompt_order_same_as_train_run": (
                first_seen_step(read_jsonl(root / groups_run / "prompt_ids.jsonl")) == seen
                if (root / groups_run / "prompt_ids.jsonl").exists() else None),
        }
    win = windows(a, b, seen, train_solve_by_step(root / train_run), screen, groups_solve=gsolve)
    summary["windows"] = win
    summary["out"] = out
    if out:
        d = d / out
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_csv(d / "windows.csv", win)
    write_csv(d / "groups_by_step.csv", grows)
    return summary


def print_summary(s: dict) -> None:
    def pct(x):
        return "   —  " if x is None else f"{100 * x:5.1f}%"

    print(f"{'subset':<8} {'n':>6} {'SFT':>7} {'GRPO':>7} {'Δ':>7} {'same out':>9} {'GRPO+/SFT+':>11} {'p':>8}")
    for k in ("all", "seen", "unseen"):
        c = s["greedy"][k]
        if not c["n"]:
            continue
        m = c["mcnemar"]
        print(f"{k:<8} {c['n']:>6} {pct(c['sft_acc'])} {pct(c['grpo_acc'])} {pct(c['delta'])} "
              f"{pct(c['same_output_frac']):>9} {m['only_first']:>5}/{m['only_second']:<5} {m['p']:>8.3g}")
    print("pattern:", s["pattern"]["pattern"])
    if "vs_compare" in s:
        v = s["vs_compare"]
        print(f"\nhead to head: {s['grpo']} vs {v['compare']} (columns SFT = {v['compare']}, GRPO = {s['grpo']})")
        for k in ("all", "seen", "unseen"):
            c = v[k]
            if c["n"]:
                m = c["mcnemar"]
                print(f"{k:<8} {c['n']:>6} {pct(c['sft_acc'])} {pct(c['grpo_acc'])} {pct(c['delta'])} "
                      f"{pct(c['same_output_frac']):>9} {m['only_first']:>5}/{m['only_second']:<5} {m['p']:>8.3g}")
    print("\nper 50-step window (positions trained in it):")
    for w in s["windows"]:
        extra = f" groups-run {pct(w['groups_run_sampled_solve'])}" if "groups_run_sampled_solve" in w else ""
        print(f"  {w['steps']:>8}: train sampled {pct(w['train_sampled_solve'])} | screen sampled "
              f"{pct(w['screen_sampled_solve'])} | SFT greedy {pct(w['sft_greedy_acc'])} | GRPO-500 greedy "
              f"{pct(w['grpo500_greedy_acc'])}{extra}")
    if "groups" in s:
        print("\nzero-std groups (fraction of the 8 groups per step, 50-step means):")
        for w in s["groups"]["windows"]:
            print(f"  {w['steps']:>8}: " + " ".join(f"{k[:-5]} {pct(w[k])}" for k in w if k.endswith("_frac")))
        print("check vs TRL frac_reward_zero_std:", s["groups"]["check_vs_trl_frac_reward_zero_std"])
        print("same prompt order as the train run:", s["groups"]["prompt_order_same_as_train_run"])


# --- CLI ---------------------------------------------------------------------------


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("greedy-pool", help="Greedy first-move output on every pool position (GPU: vLLM)")
    g.add_argument("--config", default="configs/grpo.yaml")
    g.add_argument("--eval-config", default="configs/eval.yaml")
    g.add_argument("--model", required=True)
    g.add_argument("--label", required=True, help="e.g. sft | grpo-lr1e-5-step500")
    g.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    g.add_argument("--seed", type=int, required=True)
    g.add_argument("--limit", type=int, default=None, help="First N pool positions (smoke tests)")
    a = sub.add_parser("analyze", help="Seen vs. unseen greedy comparison, windows, zero-std group breakdown")
    a.add_argument("--config", default="configs/grpo.yaml")
    a.add_argument("--sft", default="sft")
    a.add_argument("--grpo", required=True)
    a.add_argument("--train-run", required=True, help="Pilot run whose prompt_ids.jsonl defines seen positions")
    a.add_argument("--groups-run", default=None, help="Run with groups.jsonl (zero-std breakdown)")
    a.add_argument("--alpha", type=float, default=None, help="Default: pilot.mcnemar_alpha")
    a.add_argument("--out", default=None, help="Subdirectory of diagnostics/ for the outputs (e.g. dense)")
    a.add_argument("--compare", default=None, help="Another pool-greedy label to compare head to head with --grpo")
    m = sub.add_parser("moves", help="Sampled moves per group: one wrong move 16 times, or many different ones?")
    m.add_argument("--config", default="configs/grpo.yaml")
    m.add_argument("--runs", nargs="+", required=True,
                   help="run[:greedy_label,...], e.g. grpo-pilot-binary-lr1e-5-s0-moves:sft,grpo-lr1e-5-step500")
    m.add_argument("--out", default=None, help="Subdirectory of diagnostics/moves/ for the outputs")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.cmd == "greedy-pool":
        return run_greedy_pool(args)
    cfg = load_config(args.config)
    if args.cmd == "moves":
        runs = [(r.split(":")[0], [x for x in (r.split(":")[1].split(",") if ":" in r else []) if x]) for r in args.runs]
        s = analyze_moves(cfg, runs, args.out)
        print_moves(s)
        return s
    s = analyze(cfg, args.sft, args.grpo, args.train_run, args.groups_run,
                args.alpha if args.alpha is not None else cfg["pilot"]["mcnemar_alpha"], args.out, args.compare)
    print_summary(s)
    return s


if __name__ == "__main__":
    main()
