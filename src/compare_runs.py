"""Compare two eval runs puzzle by puzzle (same split): are the model's outputs identical?

Used for precision / backend / determinism checks, e.g. the bf16-merged 150k model evaluated on a
T4 (vLLM casts to fp16) against the fp16-merged run the reported numbers came from. Two runs match
on a puzzle when ``model_outputs`` and ``outcome`` are equal. Also reports both runs' headline
metrics and, for every differing puzzle, both outputs.

Run: python -m src.compare_runs results/sft-150k-lr2e-4/dev results/raw/sft-150k-lr2e-4-merged-bf16/dev \
        --out results/sft-150k-lr2e-4/dev/precision_check.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

KEYS = ("model_outputs", "outcome")
METRICS = ("first_move_acc", "full_solution_acc", "illegal_rate", "unparseable_rate")


def load_puzzles(run_dir) -> dict:
    with open(Path(run_dir) / "puzzles.jsonl") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {r["PuzzleId"]: r for r in rows}


def compare(ref: dict, other: dict) -> dict:
    """Compare on the puzzles both runs have (the other run may be a --limit subset)."""
    common = [pid for pid in ref if pid in other]
    differing = [
        {"PuzzleId": pid, **{f"ref_{k}": ref[pid][k] for k in KEYS}, **{f"other_{k}": other[pid][k] for k in KEYS}}
        for pid in common if any(ref[pid][k] != other[pid][k] for k in KEYS)
    ]
    flips = {
        k: {"ref_only": sum(ref[p][k] and not other[p][k] for p in common),
            "other_only": sum(other[p][k] and not ref[p][k] for p in common)}
        for k in ("first_move_correct", "solved")
    }
    return {"n": len(common), "identical": len(common) - len(differing), "differing": differing,
            "correctness_flips": flips, "missing_in_other": len(ref) - len(common)}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ref", help="Reference run dir (with puzzles.jsonl, metrics.json, run_info.json)")
    ap.add_argument("other", help="Run dir to compare against it")
    ap.add_argument("--out", default=None, help="Write the result as JSON here")
    args = ap.parse_args(argv)
    result = {"ref": args.ref, "other": args.other, **compare(load_puzzles(args.ref), load_puzzles(args.other))}
    for side in ("ref", "other"):
        d = Path(getattr(args, side))
        m = json.loads((d / "metrics.json").read_text())
        ri = json.loads((d / "run_info.json").read_text())
        result[f"{side}_metrics"] = {k: m[k] for k in METRICS}
        result[f"{side}_run"] = {k: ri.get(k) for k in ("model", "backend", "dtype", "gpu", "split", "limit")}
    print(f"{result['identical']}/{result['n']} puzzles identical ({len(result['differing'])} differ)")
    print(f"first-move / solved flips: {result['correctness_flips']}")
    for side in ("ref", "other"):
        print(side, result[f"{side}_run"]["model"], result[f"{side}_metrics"])
    for d in result["differing"]:
        print(d["PuzzleId"], "ref:", d["ref_model_outputs"], d["ref_outcome"], "| other:", d["other_model_outputs"], d["other_outcome"])
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    main()
