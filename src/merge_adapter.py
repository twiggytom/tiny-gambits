"""Merge a trained SFT or GRPO adapter into its 16-bit base for eval, without retraining.

Used when a session ended after training (the adapter and train_info.json are on the Hub but the
local outputs are gone), and for re-evaluating any pushed adapter. With ``--from-hub`` it downloads
the final adapter + train_info.json (not last-checkpoint/) from ``{namespace}/tiny-gambits-{run}``
into ``outputs/{run}/``. It then merges in the eval dtype (T4 → fp16, L4 → bf16) and writes
``merge_seconds`` into ``outputs/{run}/train_info.json``.

With ``--push`` the merged model is uploaded to its own private repo
``{namespace}/tiny-gambits-{run}-merged-{bf16|fp16}`` with ``merge_info.json`` (adapter repo + commit,
base model + commit, dtype) and the run's ``train_info.json``. PLAN: only the final 150k model is
pushed, merged in bf16 (the base's storage dtype and the GRPO dtype on the L4; vLLM casts to fp16 on a T4).

GRPO runs (``--config configs/grpo.yaml``): the base is the merged SFT model the adapter was trained
on (``base_model`` in the run's train_info.json, else ``{namespace}/{model.hub_repo}``), never the Qwen
base. ``--subfolder checkpoints/step-250`` merges an intermediate adapter kept on the Hub instead of the
final one (the run's train_info.json is left unchanged then).

Run: python -m src.merge_adapter --config configs/sft.yaml --run-name sft-5k-lr2e-4 \
        --out /tmp/merged/sft-5k-lr2e-4 --from-hub
     python -m src.merge_adapter --config configs/grpo.yaml --run-name grpo-pilot-binary-lr1e-5-s0 \
        --subfolder checkpoints/step-250 --out /tmp/merged/step-250 --from-hub --dtype bfloat16
     python -m src.merge_adapter --run-name sft-150k-lr2e-4 --out /tmp/merged/sft-150k-bf16 \
        --from-hub --dtype bfloat16 --push
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from src.evaluate import dtype_for_capability
from src.train_sft import merge_adapter, require_secrets

HUB_PATTERNS = ["adapter_config.json", "adapter_model.safetensors", "train_info.json"]
DTYPE_TAGS = {"bfloat16": "bf16", "float16": "fp16"}


def hub_repo_id(cfg: dict, run_name: str, namespace: str) -> str:
    return f"{namespace}/{cfg['hub']['repo_prefix']}{run_name}"


def merged_repo_id(cfg: dict, run_name: str, namespace: str, dtype: str) -> str:
    if dtype not in DTYPE_TAGS:
        raise ValueError(f"push a 16-bit merge (bfloat16 | float16), not {dtype}")
    return hub_repo_id(cfg, f"{run_name}-merged-{DTYPE_TAGS[dtype]}", namespace)


def resolve_base(cfg: dict, info: dict, namespace: str | None) -> str:
    """The 16-bit model the adapter is merged into: train_info's base_model, else the config's base.

    SFT configs name the Qwen base (``model.base``); GRPO configs name the merged SFT model on the Hub
    (``model.hub_repo`` under the HF_TOKEN owner's namespace)."""
    if info.get("base_model"):
        return info["base_model"]
    m = cfg["model"]
    if m.get("base"):
        return m["base"]
    if not namespace:
        raise ValueError("No base_model in train_info.json and no namespace to resolve model.hub_repo")
    return f"{namespace}/{m['hub_repo']}"


def base_commit(model_id: str) -> str | None:
    """Commit of the base model the merge loaded: the snapshot dir of the cached config.json."""
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(model_id, "config.json")
    if isinstance(path, str) and "snapshots" in Path(path).parts:
        parts = Path(path).parts
        return parts[parts.index("snapshots") + 1]
    return None


def push_merged(out_dir: str, repo_id: str, merge_info: dict, private: bool, api=None) -> str:
    """Upload the merged model folder + merge_info.json as one commit; returns the commit id."""
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    (Path(out_dir) / "merge_info.json").write_text(json.dumps(merge_info, indent=2) + "\n")
    api.create_repo(repo_id, private=private, exist_ok=True)
    info = api.upload_folder(repo_id=repo_id, folder_path=out_dir,
                             commit_message=f"Merged {merge_info['adapter_repo']} into {merge_info['base_model']} ({merge_info['dtype']})")
    return info.oid


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/sft.yaml")
    ap.add_argument("--run-name", required=True, help="e.g. sft-5k-lr2e-4")
    ap.add_argument("--out", required=True, help="Directory for the merged model")
    ap.add_argument("--from-hub", action="store_true", help="Download the adapter from the run's Hub repo first")
    ap.add_argument("--dtype", default=None, help="Default: from GPU compute capability (CPU: float32)")
    ap.add_argument("--push", action="store_true", help="Upload the merged model to {run}-merged-{bf16|fp16}")
    ap.add_argument("--subfolder", default=None, help="Adapter in this repo folder (e.g. checkpoints/step-250)")
    args = ap.parse_args(argv)
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    run_dir = Path(cfg["output_dir"]) / args.run_name
    adapter_dir = run_dir / args.subfolder if args.subfolder else run_dir
    if args.push and args.dtype not in DTYPE_TAGS:
        raise SystemExit("--push needs an explicit --dtype bfloat16 | float16")
    if args.push and args.subfolder:
        raise SystemExit("--push is for final adapters only, not --subfolder checkpoints")
    adapter_repo = adapter_sha = namespace = None
    if args.from_hub or args.push:
        require_secrets(("HF_TOKEN",))
        from huggingface_hub import HfApi, snapshot_download, whoami

        namespace = cfg["hub"]["namespace"] or whoami()["name"]
        adapter_repo = hub_repo_id(cfg, args.run_name, namespace)
    if args.from_hub:
        adapter_sha = HfApi().model_info(adapter_repo).sha
        patterns = HUB_PATTERNS if not args.subfolder else (
            [f"{args.subfolder}/{f}" for f in HUB_PATTERNS if f != "train_info.json"] + ["train_info.json"])
        snapshot_download(adapter_repo, revision=adapter_sha, allow_patterns=patterns, local_dir=str(run_dir))
        print(f"Downloaded {patterns} from {adapter_repo}@{adapter_sha[:7]} → {run_dir}")
    for fn in ["adapter_config.json", "adapter_model.safetensors"]:
        if not (adapter_dir / fn).exists():
            raise FileNotFoundError(f"{adapter_dir / fn} missing (pass --from-hub?)")

    dtype = args.dtype
    if dtype is None:
        import torch

        dtype = dtype_for_capability(torch.cuda.get_device_capability()) if torch.cuda.is_available() else "float32"

    info_path = run_dir / "train_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    if namespace is None and not info.get("base_model") and not cfg["model"].get("base"):
        from huggingface_hub import whoami

        namespace = cfg["hub"]["namespace"] or whoami()["name"]
    base = resolve_base(cfg, info, namespace)
    t = time.time()
    merge_adapter(str(adapter_dir), base, args.out, dtype)
    merge_seconds = time.time() - t
    if args.subfolder:  # an intermediate checkpoint: record the merge next to the merged model, not in train_info
        rec = {"run_name": args.run_name, "subfolder": args.subfolder, "adapter_repo": adapter_repo,
               "adapter_commit": adapter_sha, "base_model": base, "dtype": dtype, "merge_seconds": merge_seconds}
        (Path(args.out) / "merge_info.json").write_text(json.dumps(rec, indent=2) + "\n")
        return rec
    info["merge_seconds"] = merge_seconds
    info["merge_dtype"] = dtype
    info_path.write_text(json.dumps(info, indent=2) + "\n")

    if args.push:
        repo_id = merged_repo_id(cfg, args.run_name, namespace, dtype)
        shutil.copy(info_path, Path(args.out) / "train_info.json")
        merge_info = {
            "run_name": args.run_name, "adapter_repo": adapter_repo, "adapter_commit": adapter_sha,
            "base_model": base, "base_commit": base_commit(base),
            "dtype": dtype, "merge_seconds": info["merge_seconds"],
            "merged_utc": datetime.now(timezone.utc).isoformat(),
            "note": "generation_config.json is the base model's (sampling defaults); set every decoding param explicitly.",
        }
        info["merged_repo"] = repo_id
        info["merged_commit"] = push_merged(args.out, repo_id, merge_info, cfg["hub"]["private"])
        info_path.write_text(json.dumps(info, indent=2) + "\n")
        print(f"Pushed merged model → {repo_id}@{info['merged_commit'][:7]}")
    return info


if __name__ == "__main__":
    main()
