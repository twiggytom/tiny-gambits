"""Analyze the 500-step GRPO LR pilot (docs/PLAN.md → Pilot Phase step 5) and apply the selection rule.

Reads, for each LR in ``configs/grpo.yaml`` ``pilot.lrs`` (run ``grpo-pilot-{reward}-lr{lr}-s{seed}``):
  {results_dir}/{run}/step-{N}/dev/{puzzles.jsonl, metrics.json}   greedy vLLM dev evals at pilot.eval_steps
  {results_dir}/{run}/{log_history.json, timing.json, prompt_ids.jsonl}   training logs
and, if present, {results_dir}/sft-step0/dev/ (the SFT model evaluated the same way: the step-0 reference).

Selection rule (frozen 2026-12-13): rank the LRs by step-{last} dev first-move accuracy (full-solution
accuracy breaks exact ties, then the lower LR). If the top two are not separated by an exact McNemar test
on first-move correctness (p >= pilot.mcnemar_alpha), pick the lower LR of the two; else the top one.
Training reward, illegal rate and grad norm are reported as diagnostics only. The step-count rule
(keep 2,000 unless the chosen LR peaks and falls, collapses, or its illegal rate rises) is flagged for
the user, not decided here.

Writes {results_dir}/summary.json and {results_dir}/curves.csv; prints a table.
Run: python -m src.grpo_pilot_analyze --config configs/grpo.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from src.data import load_config
from src.train_grpo import grpo_run_name

STEP0 = "sft-step0"


def mcnemar_exact(a: dict[str, bool], b: dict[str, bool]) -> dict:
    """Exact two-sided McNemar test on paired booleans keyed by puzzle id (binomial on the discordant pairs)."""
    if set(a) != set(b):
        raise ValueError("McNemar needs the same puzzles in both runs")
    only_a = sum(a[k] and not b[k] for k in a)
    only_b = sum(b[k] and not a[k] for k in a)
    n = only_a + only_b
    if n == 0:
        p = 1.0
    else:
        k = min(only_a, only_b)
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    return {"only_first": only_a, "only_second": only_b, "p": p}


def select_lr(entries: list[dict], alpha: float) -> dict:
    """entries: {lr, first_move_acc, full_solution_acc, correct: {puzzle_id: bool}} at the decision step."""
    if len(entries) < 2:
        raise ValueError("Need at least two LRs to compare")
    ranked = sorted(entries, key=lambda e: (-e["first_move_acc"], -e["full_solution_acc"], e["lr"]))
    top, second = ranked[0], ranked[1]
    test = mcnemar_exact(top["correct"], second["correct"])
    separated = test["p"] < alpha
    chosen = top if separated else min(top, second, key=lambda e: e["lr"])
    return {
        "ranking": [e["lr"] for e in ranked],
        "top": top["lr"],
        "second": second["lr"],
        "mcnemar_top_vs_second": test,
        "alpha": alpha,
        "separated": separated,
        "chosen_lr": chosen["lr"],
        "reason": ("top LR is separated from the second (p < alpha)" if separated else
                   "top two not separated (p >= alpha): the lower LR of the two"),
    }


def read_puzzles(path: Path) -> dict[str, bool]:
    out = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        out[str(r["PuzzleId"])] = bool(r["first_move_correct"])
    return out


def eval_entry(d: Path) -> dict | None:
    if not (d / "metrics.json").exists():
        return None
    m = json.loads((d / "metrics.json").read_text())
    return {k: m[k] for k in ["first_move_acc", "full_solution_acc", "illegal_rate", "unparseable_rate",
                              "first_move_illegal_rate", "first_move_unparseable_rate", "n_puzzles"]} | {
        "correct": read_puzzles(d / "puzzles.jsonl")}


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def training_curves(run_dir: Path) -> list[dict]:
    """Per-step reward / grad norm (TRL log_history) joined with the reward-case fractions (timing.json)."""
    rows: dict[int, dict] = {}
    lh = run_dir / "log_history.json"
    if lh.exists():
        for e in json.loads(lh.read_text()):
            if "step" in e and "reward" in e:
                rows.setdefault(e["step"], {}).update({
                    "reward": e.get("reward"), "reward_std": e.get("reward_std"), "grad_norm": e.get("grad_norm"),
                    "learning_rate": e.get("learning_rate"), "frac_reward_zero_std": e.get("frac_reward_zero_std"),
                    "completion_len": e.get("completions/mean_length")})
    tm = run_dir / "timing.json"
    if tm.exists():
        for s in json.loads(tm.read_text()).get("steps", []):
            cf = s.get("case_frac") or {}
            rows.setdefault(s["step"], {}).update({"illegal_frac": cf.get("illegal"),
                                                   "solved_frac": (cf.get("solution", 0) + cf.get("checkmate", 0)) if cf else None})
    return [{"step": k} | v for k, v in sorted(rows.items())]


def window(curve: list[dict], key: str, first: bool, n: int = 50):
    pts = [r.get(key) for r in curve if r.get(key) is not None]
    return _mean(pts[:n] if first else pts[-n:])


def prompt_orders(run_dirs: dict[float, Path]) -> dict:
    """Whether every LR saw the same prompt ids at every step they all logged."""
    orders = {}
    for lr, d in run_dirs.items():
        f = d / "prompt_ids.jsonl"
        if f.exists():
            orders[lr] = {r["step"]: r["prompt_ids"] for r in map(json.loads, f.read_text().splitlines())}
    if len(orders) < 2:
        return {"checked": False, "reason": "fewer than two runs have prompt_ids.jsonl"}
    common = set.intersection(*(set(o) for o in orders.values()))
    ref = next(iter(orders.values()))
    diff = sorted(s for s in common if any(o[s] != ref[s] for o in orders.values()))
    return {"checked": True, "common_steps": len(common), "steps_differing": diff[:20], "identical": not diff}


def analyze(cfg: dict) -> dict:
    p = cfg["pilot"]
    root = Path(p["results_dir"])
    steps = list(p["eval_steps"])
    last = steps[-1]
    runs = {lr: grpo_run_name(p["reward"], lr, p["seed"], pilot=True) for lr in p["lrs"]}
    run_dirs = {lr: root / name for lr, name in runs.items()}
    step0 = eval_entry(root / STEP0 / "dev")

    table, curves_out, per_lr = [], [], {}
    for lr, d in run_dirs.items():
        evals = {s: eval_entry(d / f"step-{s}" / "dev") for s in steps}
        curve = training_curves(d)
        for r in curve:
            curves_out.append({"lr": lr} | r)
        per_lr[lr] = {
            "run": runs[lr],
            "evals": {s: ({k: v for k, v in e.items() if k != "correct"} if e else None) for s, e in evals.items()},
            "diagnostics": {
                "reward_first50": window(curve, "reward", True), "reward_last50": window(curve, "reward", False),
                "illegal_frac_first50": window(curve, "illegal_frac", True),
                "illegal_frac_last50": window(curve, "illegal_frac", False),
                "grad_norm_mean": _mean([r.get("grad_norm") for r in curve]),
                "grad_norm_max": max((r["grad_norm"] for r in curve if r.get("grad_norm") is not None), default=None),
                "frac_reward_zero_std_last50": window(curve, "frac_reward_zero_std", False),
                "n_logged_steps": len(curve),
            },
        }
        for s, e in evals.items():
            if e:
                table.append({"lr": lr, "step": s} | {k: v for k, v in e.items() if k != "correct"})
        per_lr[lr]["_evals_full"] = evals

    complete = [lr for lr in runs if per_lr[lr]["_evals_full"][last] is not None]
    selection = None
    if len(complete) >= 2:
        selection = select_lr([{"lr": lr, **per_lr[lr]["_evals_full"][last]} for lr in complete], p["mcnemar_alpha"])

    flags = {}
    if selection:
        lr = selection["chosen_lr"]
        ev = per_lr[lr]["_evals_full"]
        first, end = ev[steps[0]], ev[last]
        if first and end and steps[0] != last:
            t = mcnemar_exact(first["correct"], end["correct"])
            flags["dev_change_first_to_last_step"] = {
                "from_step": steps[0], "to_step": last, "first_move_acc": [first["first_move_acc"], end["first_move_acc"]],
                "mcnemar": t, "fell_significantly": end["first_move_acc"] < first["first_move_acc"] and t["p"] < p["mcnemar_alpha"]}
        dg = per_lr[lr]["diagnostics"]
        if dg["illegal_frac_first50"] is not None and dg["illegal_frac_last50"] is not None:
            flags["illegal_frac_rose"] = dg["illegal_frac_last50"] > dg["illegal_frac_first50"]
        if end and step0:
            flags["dev_illegal_rate_vs_sft"] = [step0["illegal_rate"], end["illegal_rate"]]

    for lr in per_lr:
        per_lr[lr].pop("_evals_full")
    summary = {
        "runs": {str(lr): v for lr, v in per_lr.items()},
        "step0_sft": {k: v for k, v in step0.items() if k != "correct"} if step0 else None,
        "table": table,
        "decision_step": last,
        "complete_lrs": complete,
        "selection": selection,
        "step_count_flags": flags,
        "prompt_order": prompt_orders(run_dirs),
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if curves_out:
        keys = sorted({k for r in curves_out for k in r}, key=lambda k: (k not in ("lr", "step"), k))
        with open(root / "curves.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(curves_out)
    return summary


def print_summary(s: dict) -> None:
    def pct(x):
        return "—" if x is None else f"{100 * x:5.1f}%"

    print(f"{'model':<28} {'step':>5} {'first-move':>11} {'full-sol':>9} {'illegal':>8}")
    if s["step0_sft"]:
        e = s["step0_sft"]
        print(f"{'SFT (step 0)':<28} {0:>5} {pct(e['first_move_acc']):>11} {pct(e['full_solution_acc']):>9} "
              f"{pct(e['illegal_rate']):>8}")
    for r in s["table"]:
        print(f"{'lr ' + str(r['lr']):<28} {r['step']:>5} {pct(r['first_move_acc']):>11} "
              f"{pct(r['full_solution_acc']):>9} {pct(r['illegal_rate']):>8}")
    for lr, v in s["runs"].items():
        d = v["diagnostics"]
        print(f"lr {lr}: reward {d['reward_first50']} → {d['reward_last50']} (first/last 50 steps); illegal "
              f"{d['illegal_frac_first50']} → {d['illegal_frac_last50']}; grad norm mean {d['grad_norm_mean']}")
    print("selection:", json.dumps(s["selection"], indent=2))
    print("step-count flags:", json.dumps(s["step_count_flags"], indent=2))
    print("prompt order:", s["prompt_order"])


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/grpo.yaml")
    args = ap.parse_args(argv)
    s = analyze(load_config(args.config))
    print_summary(s)
    return s


if __name__ == "__main__":
    main()
