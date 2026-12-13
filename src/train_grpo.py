"""GRPO training: TRL GRPOTrainer + Unsloth QLoRA with colocated vLLM sampling (docs/PLAN.md → GRPO).

Built so far for the **20-step timing test** (PLAN pilot step 4, decided 2026-12-12): train on the
16,000-position pool with the dense Stockfish reward and record wall time per optimizer step,
split into reward (engine) time and the rest (generation + backward). The binary-reward step time
is estimated as step time minus reward time. Hub checkpoints / resume / W&B-by-default come with
the full training runs.

Pieces:
- Prompts: the fixed v1 template (``src.prompts.build_messages``) through the tokenizer's chat
  template, exactly as the eval harness does, passed to TRL as plain text.
- Rewards: ``src.rewards.binary_reward`` / ``stockfish_reward`` unchanged. The dense reward runs in
  two passes: pass 1 collects the (position, move) pairs that need a search, these are searched
  once each on a pool of Stockfish processes (``stockfish.live`` profile), and pass 2 re-runs
  ``stockfish_reward`` with the results. Every search clears the hash, so values don't depend on
  which engine ran them.
- Sampling: every parameter from ``configs/grpo_pool.yaml`` ``sampling:`` (frozen). With vLLM, a
  guard wraps ``vllm.LLM.generate`` and checks the SamplingParams of every call; a mismatch, or no
  vLLM call by the end of step 1, stops the run.

Run (Colab L4): python -m src.train_grpo --config configs/grpo.yaml --reward dense --max-steps 20 --seed 1 --out <dir>
Writes ``timing.json``, ``log_history.json``, ``run_info.json`` into ``--out``.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import multiprocessing as mp
import os
import platform
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import chess

from src.data import load_config
from src.prompts import PROMPT_VERSION, build_messages
from src.rewards import binary01_reward, binary_reward, stockfish_reward
from src.solution_wp import _cpu_name, _git_commit, _read_jsonl, load_pool, position_id
from src.stockfish import StockfishEvaluator, engine_settings

SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty",
                 "presence_penalty", "frequency_penalty", "max_tokens")
# GRPOConfig fields that must exist in the installed TRL (else the frozen settings can't be applied).
REQUIRED_GRPO_ARGS = ("num_generations", "max_completion_length", "temperature", "top_p", "top_k", "min_p",
                      "repetition_penalty", "generation_kwargs", "beta", "num_iterations", "use_vllm")


# --- data ---------------------------------------------------------------------


def load_grpo_rows(pool: str | Path, pool_ids: str | Path, solution_wp: str | Path) -> list[dict]:
    """Pool positions in pool order, each with its pre-computed wp(solution). Fails loudly on any mismatch."""
    rows = load_pool(pool, pool_ids)
    wp = {position_id(r): r for r in _read_jsonl(Path(solution_wp))}
    out = []
    for r in rows:
        pid = position_id(r)
        s = wp.get(pid)
        if s is None:
            raise ValueError(f"{pid} has no pre-computed wp in {solution_wp}")
        if s["fen"] != r["fen"] or s["solution"] != r["solution"]:
            raise ValueError(f"{pid}: {solution_wp} has a different fen/solution than {pool}")
        if not 0.0 <= s["wp"] <= 1.0:
            raise ValueError(f"{pid}: wp(solution) {s['wp']} outside [0, 1]")
        if chess.Board(r["fen"]).fen() != r["fen"]:
            raise ValueError(f"{pid}: FEN is not canonical ({r['fen']})")
        out.append({"id": pid, "band": r["band"], "fen": r["fen"], "solution": r["solution"], "wp_solution": s["wp"]})
    return out


def prompt_text(tokenizer, fen: str) -> str:
    """The v1 prompt for ``fen`` as the eval harness renders it (chat template + generation prompt)."""
    return tokenizer.apply_chat_template(build_messages(chess.Board(fen)), tokenize=False, add_generation_prompt=True)


# --- Stockfish pool ----------------------------------------------------------------

_EV: StockfishEvaluator | None = None


def _init_engine(settings: dict) -> None:
    global _EV
    _EV = StockfishEvaluator(settings)


def _search(key: tuple[str, str]) -> tuple[tuple[str, str], float]:
    fen, uci = key
    return key, _EV.win_prob(chess.Board(fen), chess.Move.from_uci(uci))


class EnginePool:
    """``n`` Stockfish processes (one per worker); ``search`` returns {(fen, uci): wp}."""

    def __init__(self, settings: dict, n: int):
        self.settings, self.n = settings, n
        self._pool = mp.get_context("spawn").Pool(n, _init_engine, (settings,))

    def search(self, keys) -> dict[tuple[str, str], float]:
        keys = sorted(keys)
        return dict(self._pool.map(_search, keys, chunksize=1)) if keys else {}

    def close(self) -> None:
        # terminate, not close: a worker never exits on its own while its engine thread is alive
        # (same as the `with Pool(...)` blocks in solution_wp / node_pilot)
        self._pool.terminate()
        self._pool.join()


class _Collect:
    """Pass-1 evaluator: records which (fen, move) pairs ``stockfish_reward`` would search."""

    def __init__(self):
        self.keys: set[tuple[str, str]] = set()

    def win_prob(self, board: chess.Board, move: chess.Move) -> float:
        self.keys.add((board.fen(), move.uci()))
        return 0.0


class _Lookup:
    def __init__(self, wps: dict[tuple[str, str], float]):
        self.wps = wps

    def win_prob(self, board: chess.Board, move: chess.Move) -> float:
        return self.wps[(board.fen(), move.uci())]


# --- reward function for TRL ---------------------------------------------------------


def completion_text(c) -> str:
    """TRL passes plain strings for text prompts, message lists for conversational ones."""
    if isinstance(c, str):
        return c
    if isinstance(c, list) and c and isinstance(c[0], dict):
        return c[0]["content"]
    raise TypeError(f"Unexpected completion format: {type(c)}")


class GrpoReward:
    """TRL reward function (``binary``, ``binary01`` or ``dense``). Dataset columns fen / solution / wp_solution
    arrive as keyword lists aligned with ``completions``. ``calls`` keeps per-call timing and cases."""

    def __init__(self, kind: str, reward_cfg: dict, engines=None):
        if kind not in ("binary", "binary01", "dense"):
            raise ValueError(f"Unknown reward {kind!r}")
        if kind == "dense" and engines is None:
            raise ValueError("The dense reward needs an engine pool")
        self.kind, self.cfg, self.engines = kind, reward_cfg, engines
        self.__name__ = f"{kind}_reward"  # TRL names the logged reward after this
        self.calls: list[dict] = []

    def __call__(self, prompts, completions, fen, solution, wp_solution, **kwargs) -> list[float]:
        t0 = time.perf_counter()
        items = [(completion_text(c), chess.Board(f), chess.Move.from_uci(s), w)
                 for c, f, s, w in zip(completions, fen, solution, wp_solution, strict=True)]
        n_search = 0
        if self.kind in ("binary", "binary01"):
            fn = binary_reward if self.kind == "binary" else binary01_reward
            res = [fn(t, b, s, self.cfg) for t, b, s, _ in items]
        else:
            col = _Collect()
            for t, b, s, w in items:
                stockfish_reward(t, b, s, col, w, self.cfg)
            wps = self.engines.search(col.keys)
            n_search = len(col.keys)
            look = _Lookup(wps)
            res = [stockfish_reward(t, b, s, look, w, self.cfg) for t, b, s, w in items]
        rewards = [r for r, _ in res]
        self.calls.append({
            "seconds": time.perf_counter() - t0,
            "n_completions": len(items),
            "n_searches": n_search,
            "cases": dict(Counter(d["case"] for _, d in res)),
            "mean_reward": statistics.fmean(rewards) if rewards else None,
        })
        return rewards


# --- sampling params ------------------------------------------------------------------


def check_sampling_params(sp, sampling: dict) -> dict:
    """Compare a vLLM SamplingParams with the frozen config; raise on any difference."""
    got = {k: getattr(sp, k, None) for k in SAMPLING_KEYS}
    bad = {}
    for k in SAMPLING_KEYS:
        want, have = sampling[k], got[k]
        if k == "top_k":
            off = want in (-1, 0)
            ok = have in (-1, 0, None) if off else have == want
        else:
            ok = have is not None and math.isclose(float(have), float(want), abs_tol=1e-9)
        if not ok:
            bad[k] = {"want": want, "got": have}
    if bad:
        raise RuntimeError(f"vLLM sampling params differ from the frozen GRPO settings: {bad}")
    return got


def install_sampling_guard(sampling: dict, record: dict) -> None:
    """Wrap ``vllm.LLM.generate`` so every call's SamplingParams is checked and the first is recorded."""
    import vllm

    orig = vllm.LLM.generate
    record.setdefault("calls", 0)

    def generate(self, *args, **kwargs):
        sp = kwargs.get("sampling_params", args[1] if len(args) > 1 else None)
        for p in sp if isinstance(sp, (list, tuple)) else [sp]:
            if p is None:
                raise RuntimeError("vLLM generate called without SamplingParams: the model's defaults would apply")
            got = check_sampling_params(p, sampling)
            record.setdefault("first", got | {"n": getattr(p, "n", None), "seed": getattr(p, "seed", None)})
        record["calls"] += 1
        return orig(self, *args, **kwargs)

    vllm.LLM.generate = generate


def top_k_off_value(config_cls):
    """TRL's own 'disabled' value for top_k (its default when that disables top-k; else -1)."""
    field = getattr(config_cls, "__dataclass_fields__", {}).get("top_k")
    default = field.default if field is not None else None
    return default if default in (None, 0, -1) else -1


# --- GRPOConfig -----------------------------------------------------------------------


def grpo_kwargs(cfg: dict, sampling: dict, *, seed: int, dtype: str, backend: str, max_steps: int,
                out_dir: str, report_to: str, top_k_off) -> dict:
    g, t = cfg["grpo"], cfg["train"]
    missing = [k for k in SAMPLING_KEYS if k not in sampling]
    if missing:
        raise ValueError(f"Sampling config must set every parameter explicitly; missing {missing}")
    n_completions = t["per_device_batch_size"] * t["grad_accum"]
    if n_completions != g["prompts_per_step"] * g["num_generations"]:
        raise ValueError(f"per_device_batch_size x grad_accum = {n_completions}, but a step is "
                         f"{g['prompts_per_step']} prompts x {g['num_generations']} completions")
    kw = dict(
        output_dir=out_dir,
        seed=seed,
        max_steps=max_steps,
        learning_rate=t["lr"],
        lr_scheduler_type=t["lr_scheduler"],
        warmup_ratio=t["warmup_ratio"],
        optim=t["optim"] if backend == "unsloth" else "adamw_torch",
        weight_decay=t["weight_decay"],
        max_grad_norm=t["max_grad_norm"],
        adam_beta1=t["adam_beta1"],
        adam_beta2=t["adam_beta2"],
        adam_epsilon=t["adam_epsilon"],
        per_device_train_batch_size=t["per_device_batch_size"],
        gradient_accumulation_steps=t["grad_accum"],
        num_generations=g["num_generations"],
        max_prompt_length=g["max_prompt_length"],
        max_completion_length=sampling["max_tokens"],
        temperature=sampling["temperature"],
        top_p=sampling["top_p"],
        top_k=top_k_off if sampling["top_k"] in (-1, 0) else sampling["top_k"],
        min_p=sampling["min_p"],
        repetition_penalty=sampling["repetition_penalty"],
        generation_kwargs={"presence_penalty": sampling["presence_penalty"],
                           "frequency_penalty": sampling["frequency_penalty"]},
        beta=g["beta"],
        num_iterations=g["num_iterations"],
        use_vllm=backend == "unsloth",
        bf16=dtype == "bfloat16",
        fp16=dtype == "float16",
        logging_steps=1,
        save_strategy="no",
        report_to=report_to,
        remove_unused_columns=False,
        log_completions=False,
    )
    if g.get("loss_type") is not None:
        kw["loss_type"] = g["loss_type"]
    if backend != "unsloth":
        kw["generation_kwargs"] = {}  # HF generate has no presence/frequency penalty (both 0 here)
    return kw


def filter_supported(kw: dict, config_cls, required=REQUIRED_GRPO_ARGS) -> tuple[dict, list[str]]:
    """Keep the kwargs the installed GRPOConfig accepts; a missing *required* one is an error."""
    params = set(inspect.signature(config_cls).parameters)
    missing = [k for k in required if k in kw and k not in params]
    if missing:
        raise RuntimeError(f"The installed TRL GRPOConfig has no {missing}: the frozen GRPO settings can't be applied")
    dropped = sorted(k for k in kw if k not in params)
    return {k: v for k, v in kw.items() if k in params}, dropped


# --- timing ---------------------------------------------------------------------------


def make_step_timer(reward_fn: GrpoReward, guard: dict | None):
    from transformers import TrainerCallback

    class StepTimer(TrainerCallback):
        """Wall time between consecutive optimizer-step ends, with the reward time inside it."""

        def __init__(self):
            self.steps: list[dict] = []
            self._t = None
            self._seen = 0

        def on_train_begin(self, args, state, control, **kw):
            self._t = time.perf_counter()

        def on_step_end(self, args, state, control, **kw):
            now = time.perf_counter()
            calls = reward_fn.calls[self._seen:]
            self._seen = len(reward_fn.calls)
            self.steps.append({
                "step": state.global_step,
                "seconds": now - self._t,
                "reward_seconds": sum(c["seconds"] for c in calls),
                "reward_calls": len(calls),
                "completions": sum(c["n_completions"] for c in calls),
                "searches": sum(c["n_searches"] for c in calls),
            })
            self._t = now
            if guard is not None and state.global_step == 1 and guard.get("calls", 0) == 0:
                raise RuntimeError("No vLLM generate call was seen in step 1: the sampling params can't be "
                                   "verified (the generation path bypasses vllm.LLM.generate)")
            s = self.steps[-1]
            print(f"step {s['step']}: {s['seconds']:.2f} s (reward {s['reward_seconds']:.2f} s, "
                  f"{s['searches']} searches)", flush=True)

    return StepTimer()


def summarize_timing(steps: list[dict], skip: int, total_steps: int) -> dict:
    kept = steps[skip:] if len(steps) > skip else steps
    if not kept:
        return {"n_steps_timed": 0}
    sec = [s["seconds"] for s in kept]
    rew = [s["reward_seconds"] for s in kept]
    step_s, reward_s = statistics.fmean(sec), statistics.fmean(rew)
    return {
        "n_steps_timed": len(kept),
        "skipped_first": len(steps) - len(kept),
        "step_s_mean": step_s,
        "step_s_median": statistics.median(sec),
        "step_s_max": max(sec),
        "reward_s_mean": reward_s,
        "non_reward_s_mean": step_s - reward_s,
        "searches_per_step_mean": statistics.fmean(s["searches"] for s in kept),
        "projection": {
            "steps": total_steps,
            "dense_h": step_s * total_steps / 3600,
            "binary_h_estimate": (step_s - reward_s) * total_steps / 3600,
            "basis": "mean of the timed steps; binary = step time minus reward time (binary scoring is ~ms)",
        },
    }


# --- models ---------------------------------------------------------------------------


def load_model_unsloth(cfg: dict, model_name: str, seed: int, dtype: str):
    import unsloth  # noqa: F401  (before transformers / peft / trl so its patches apply)
    import torch
    from unsloth import FastLanguageModel

    m, lo = cfg["model"], cfg["lora"]
    model, tok = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=m["max_seq_length"],
        load_in_4bit=m["load_in_4bit"],
        dtype=getattr(torch, dtype),
        fast_inference=True,
        max_lora_rank=lo["r"],
        gpu_memory_utilization=cfg["vllm"]["gpu_memory_utilization"],
        random_state=seed,
    )
    model = FastLanguageModel.get_peft_model(
        model, r=lo["r"], lora_alpha=lo["alpha"], lora_dropout=lo["dropout"], bias=lo["bias"],
        target_modules=lo["target_modules"], use_gradient_checkpointing="unsloth", random_state=seed,
    )
    return model, tok


def load_model_hf(cfg: dict, model_name: str, seed: int, sampling: dict):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.grpo_pool import sampling_generation_config

    torch.manual_seed(seed)
    lo = cfg["lora"]
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
    model.generation_config = sampling_generation_config(model.generation_config, sampling, 1)
    model = get_peft_model(model, LoraConfig(r=lo["r"], lora_alpha=lo["alpha"], lora_dropout=lo["dropout"],
                                             bias=lo["bias"], target_modules=lo["target_modules"], task_type="CAUSAL_LM"))
    return model, tok


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for pkg in ["torch", "transformers", "trl", "peft", "unsloth", "unsloth_zoo", "vllm", "bitsandbytes",
                "accelerate", "datasets", "huggingface_hub", "chess"]:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return out


def _jsonable(x):
    return json.loads(json.dumps(x, default=str))


# --- main -----------------------------------------------------------------------------


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="GRPO training (currently: the 20-step timing test).")
    ap.add_argument("--config", default="configs/grpo.yaml")
    ap.add_argument("--reward", choices=["dense", "binary", "binary01"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--max-steps", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", choices=["unsloth", "hf-cpu"], default="unsloth")
    ap.add_argument("--model", default=None, help="Override the Hub model (local smoke tests)")
    ap.add_argument("--offline", action="store_true", help="No HF_TOKEN needed (public / cached --model)")
    ap.add_argument("--limit", type=int, default=None, help="First N pool positions only (smoke tests)")
    ap.add_argument("--nodes", type=int, default=None, help="Override stockfish.live.nodes (smoke tests)")
    ap.add_argument("--engines", type=int, default=None, help="Override reward.engines")
    ap.add_argument("--wandb", action="store_true", help="Log to W&B (needs WANDB_API_KEY)")
    return ap.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    t_start = time.time()
    cfg = load_config(args.config)
    sampling = load_config(cfg["sampling_from"])["sampling"]
    rcfg = load_config(cfg["rewards_config"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if not args.offline and not os.environ.get("HF_TOKEN"):
        sys.exit("HF_TOKEN is not set (the SFT model is private); use --offline with a public --model for smoke tests")
    if args.wandb and not os.environ.get("WANDB_API_KEY"):
        sys.exit("--wandb needs WANDB_API_KEY")
    if args.model:
        model_name = args.model
    else:
        from huggingface_hub import whoami
        model_name = f"{whoami()['name']}/{cfg['model']['hub_repo']}"

    rows = load_grpo_rows(cfg["data"]["pool"], cfg["data"]["pool_ids"], cfg["data"]["solution_wp"])
    if args.limit:
        rows = rows[: args.limit]

    # Engines start before any CUDA work (spawned processes; each holds one Stockfish).
    engines, sf_settings = None, None
    if args.reward == "dense":
        sf_settings = engine_settings(rcfg["stockfish"], "live", nodes=args.nodes)
        n_engines = args.engines or cfg["reward"]["engines"] or os.cpu_count()
        engines = EnginePool(sf_settings, n_engines)
        print(f"{n_engines} Stockfish engines, {sf_settings['nodes']} nodes, {sf_settings['hash_mb']} MB hash", flush=True)
    reward_fn = GrpoReward(args.reward, rcfg["reward"], engines)

    if args.backend == "unsloth":
        import unsloth  # noqa: F401  (first: it patches vllm / transformers / trl on import)
        import torch

        from src.evaluate import dtype_for_capability
        cap = torch.cuda.get_device_capability()
        dtype = dtype_for_capability(cap)
        gpu = {"name": torch.cuda.get_device_name(), "capability": list(cap)}
        guard: dict | None = {}
        install_sampling_guard(sampling, guard)
        t0 = time.time()
        model, tok = load_model_unsloth(cfg, model_name, args.seed, dtype)
    else:
        dtype, gpu, guard = "float32", None, None
        t0 = time.time()
        model, tok = load_model_hf(cfg, model_name, args.seed, sampling)
    load_s = time.time() - t0

    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    prompts = [prompt_text(tok, r["fen"]) for r in rows]
    n_tok = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    if max(n_tok) > cfg["grpo"]["max_prompt_length"]:
        raise ValueError(f"Longest prompt is {max(n_tok)} tokens > max_prompt_length {cfg['grpo']['max_prompt_length']}")
    ds = Dataset.from_list([{"prompt": p, "fen": r["fen"], "solution": r["solution"],
                             "wp_solution": r["wp_solution"], "id": r["id"]} for p, r in zip(prompts, rows)])

    kw = grpo_kwargs(cfg, sampling, seed=args.seed, dtype=dtype, backend=args.backend, max_steps=args.max_steps,
                     out_dir=str(out / "trainer"), report_to="wandb" if args.wandb else "none",
                     top_k_off=top_k_off_value(GRPOConfig))
    kw, dropped = filter_supported(kw, GRPOConfig)
    if dropped:
        print(f"GRPOConfig in this TRL has no {dropped}; not set", flush=True)
    gargs = GRPOConfig(**kw)
    timer = make_step_timer(reward_fn, guard)
    trainer = GRPOTrainer(model=model, processing_class=tok, reward_funcs=[reward_fn], args=gargs,
                          train_dataset=ds, callbacks=[timer])

    t0 = time.time()
    try:
        trainer.train()
    finally:
        if engines is not None:
            engines.close()
    train_s = time.time() - t0

    timing = summarize_timing(timer.steps, cfg["timing"]["skip_first"], cfg["grpo"]["steps"])
    timing |= {"reward": args.reward, "steps": timer.steps, "reward_calls": reward_fn.calls,
               "model_load_s": load_s, "train_s": train_s, "script_s": time.time() - t_start}
    mem = None
    if args.backend == "unsloth":
        import torch
        mem = {"max_allocated_gb": torch.cuda.max_memory_allocated() / 1024**3,
               "max_reserved_gb": torch.cuda.max_memory_reserved() / 1024**3}
    run_info = {
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "argv": sys.argv[1:] if argv is None else argv,
        "model": model_name,
        "backend": args.backend,
        "dtype": dtype,
        "gpu": gpu,
        "gpu_memory": mem,
        "cpu": _cpu_name(),
        "vcpus": os.cpu_count(),
        "prompt_version": PROMPT_VERSION,
        "prompt_tokens_max": max(n_tok),
        "n_positions": len(rows),
        "config": cfg,
        "sampling": sampling,
        "sampling_seen_by_vllm": guard,
        "grpo_config": _jsonable(gargs.to_dict()),
        "grpo_kwargs_dropped": dropped,
        "stockfish": sf_settings,
        "engines": engines.n if engines else None,
        "versions": _versions(),
        "platform": platform.platform(),
        "git_commit": _git_commit(),
    }
    (out / "timing.json").write_text(json.dumps(_jsonable(timing), indent=2) + "\n")
    (out / "log_history.json").write_text(json.dumps(_jsonable(trainer.state.log_history), indent=2) + "\n")
    (out / "run_info.json").write_text(json.dumps(_jsonable(run_info), indent=2) + "\n")
    if timing.get("n_steps_timed"):
        p = timing["projection"]
        print(f"step {timing['step_s_mean']:.2f} s (reward {timing['reward_s_mean']:.2f} s) over "
              f"{timing['n_steps_timed']} steps -> {p['steps']} steps: dense {p['dense_h']:.2f} h, "
              f"binary ≈ {p['binary_h_estimate']:.2f} h", flush=True)
    return timing


if __name__ == "__main__":
    main()
