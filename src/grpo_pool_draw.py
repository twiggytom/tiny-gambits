"""Draw the GRPO pool from a finished screen: ``pool.per_band`` kept positions per band.

Reads ``results/grpo_pool/{run}/positions.jsonl`` (from ``src.grpo_pool``), keeps the
positions solved 1–15 of 16 times (config ``keep``), and draws ``pool.per_band`` of them per
rating band uniformly at random (seeded). Fails if any band is short. CPU only; re-running it
on the same screen and seed gives the same pool.

Run: python -m src.grpo_pool_draw --config configs/grpo_pool.yaml --run-name screen-12k --seed 0
Writes ``data/splits/{pool.split_name}.txt`` (one ``PuzzleId:ply`` per line; verified if it
already exists) and ``results/grpo_pool/{out-run}/pool.jsonl`` + ``pool_summary.json``.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from src.data import load_config
from src.grpo_pool import (
    POOL_COLUMNS,
    draw_pool,
    format_pool_summary,
    pool_summary,
    position_id,
    resolve_split_ids,
)


def load_positions(path: Path) -> pd.DataFrame:
    # PuzzleIds like "00008" must stay strings.
    return pd.read_json(path, lines=True, dtype={"PuzzleId": str})


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Draw the GRPO pool from a screen's positions.jsonl.")
    ap.add_argument("--config", default="configs/grpo_pool.yaml")
    ap.add_argument("--run-name", required=True, help="Screen run under results_dir (e.g. screen-12k)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--per-band", type=int, default=None, help="Override pool.per_band (dry runs only)")
    ap.add_argument("--out-run", default=None, help="Write pool files to results_dir/{out-run} (default: --run-name)")
    ap.add_argument("--no-split", action="store_true", help="Do not write/verify the data/splits id list (dry runs)")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    data_cfg = load_config(cfg["data_config"])
    n, keep = cfg["n_samples"], cfg["keep"]
    per_band = args.per_band or cfg["pool"]["per_band"]

    src_dir = Path(cfg["results_dir"]) / args.run_name
    scored = load_positions(src_dir / "positions.jsonl")
    pool = draw_pool(scored, per_band, keep, args.seed)[POOL_COLUMNS]
    ids = [position_id(p, k) for p, k in zip(pool["PuzzleId"], pool["ply"])]
    assert len(set(ids)) == len(ids), "duplicate positions in the pool"

    split_path = None
    if not args.no_split:
        split_path = Path(data_cfg["out_dir"]) / f"{cfg['pool']['split_name']}.txt"
        resolve_split_ids(ids, split_path)

    summary = pool_summary(pool, n)
    summary["draw"] = {
        "screen_run": args.run_name,
        "per_band": per_band,
        "keep": keep,
        "seed": args.seed,
        "rule": "uniform without replacement per band; band sorted by (PuzzleId, ply), "
                "pandas sample(random_state=seed + band)",
        "screened_positions": int(len(scored)),
        "kept_positions_by_band": {
            int(b): int(c) for b, c in scored[scored["n_correct"].between(keep["min_correct"], keep["max_correct"])]
            .groupby("band").size().items()
        },
        "split_file": str(split_path) if split_path else None,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }

    out = Path(cfg["results_dir"]) / (args.out_run or args.run_name)
    out.mkdir(parents=True, exist_ok=True)
    pool.to_json(out / "pool.jsonl", orient="records", lines=True)
    (out / "pool_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(format_pool_summary(summary))
    print(f"kept positions by band: {summary['draw']['kept_positions_by_band']}")
    print(f"{len(pool)} positions -> {out / 'pool.jsonl'}" + (f", ids -> {split_path}" if split_path else ""))


if __name__ == "__main__":
    main()
