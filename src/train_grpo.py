"""GRPO training: TRL GRPOTrainer + Unsloth QLoRA with colocated vLLM sampling (docs/PLAN.md → GRPO).

Used for the 20-step timing test (PLAN pilot step 4, done 2026-12-12/13), the 500-step LR pilot
(pilot step 5) and the main runs. Every run trains on the 16,000-position pool and records wall time
per optimizer step, split into reward (engine) time and the rest.

Checkpoints and resume (``--hub``): every ``train.save_steps`` (250) the trainer saves a checkpoint;
HF pushes it to the run's private Hub repo ``{namespace}/tiny-gambits-{run}`` as ``last-checkpoint/``
(overwritten each time; for resume), and ``CheckpointUploader`` also keeps that step's adapter as
``checkpoints/step-{N}/`` (for the dev evals and learning curves). At the end the final adapter goes
to the repo root, plus ``train_info.json`` and the run's logs. ``--resume auto`` continues from
``last-checkpoint/`` if the repo has one, and skips training (downloading the logs) if the repo
already holds a finished run. ``--wandb`` logs TRL's metrics plus the reward-case fractions to W&B;
the W&B run id is stored in the Hub repo so a resumed session continues the same run.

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

Run (Colab L4), pilot: python -m src.train_grpo --config configs/grpo.yaml --reward binary --lr 1e-5 \
         --max-steps 500 --seed 0 --pilot --hub --wandb --resume auto
     timing test:  python -m src.train_grpo --config configs/grpo.yaml --reward dense --max-steps 20 --seed 1 --out <dir>
Writes ``train_info.json``, ``timing.json``, ``log_history.json``, ``run_info.json``, ``prompt_ids.jsonl``,
``groups.jsonl`` (per step and prompt: the 16 completions' reward cases, the sampled moves with counts and rewards
(``moves``, since 2026-12-15) and the group's class: all_correct /
all_wrong / all_illegal / zero_std_other / mixed; added 2026-12-14, so the pilot runs don't have it) into ``--out`` (default ``outputs/{run}``); trainer checkpoints go to ``{out}/trainer/``.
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
from src.train_sft import (
    hub_wandb_run_id,
    lr_tag,
    record_wandb_run_on_hub,
    resolve_wandb_entity,
    resumed_start_step,
    start_wandb_run,
)

SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty",
                 "presence_penalty", "frequency_penalty", "max_tokens")
# GRPOConfig fields that must exist in the installed TRL (else the frozen settings can't be applied).
REQUIRED_GRPO_ARGS = ("num_generations", "max_completion_length", "temperature", "top_p", "top_k", "min_p",
                      "repetition_penalty", "generation_kwargs", "beta", "entropy_coef", "num_iterations", "use_vllm",
                      "loss_type", "lr_scheduler_type", "warmup_steps", "save_steps", "push_to_hub",
                      "hub_model_id", "hub_strategy", "hub_private_repo")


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


# --- per-group outcomes (one group = the 16 completions of one prompt) -----------------------

CORRECT_CASES = ("solution", "checkmate")
WRONG_CASES = ("incorrect", "engine", "draw")  # legal, not correct: binary "incorrect"; dense "engine" / "draw"
# all_correct / all_wrong (legal, not correct) / all_illegal (incl. unparseable) are the zero-std groups of the
# binary reward; zero_std_other = equal rewards from mixed cases (binary01: wrong + illegal; dense: e.g. correct
# + wrong moves the engine also scores 1); mixed = the group has reward variance (the only groups that give a
# gradient under dapo). Under the dense reward all_wrong needs 16 wrong moves with identical engine rewards.
GROUP_CLASSES = ("all_correct", "all_wrong", "all_illegal", "zero_std_other", "mixed")


MOVE_KEY_CHARS = 32


def move_key(text: str) -> str:
    """A completion's sampled move as logged in groups.jsonl: the stripped, lowercased output (what the reward
    parses), cut to MOVE_KEY_CHARS. Legal moves are their UCI string; illegal / unparseable outputs keep their text."""
    return text.strip().lower()[:MOVE_KEY_CHARS]


def _add_move(moves: dict, key: str, n: int, case: str, reward: float) -> None:
    m = moves.get(key)
    if m is None:
        moves[key] = {"n": n, "case": case, "reward": reward}
        return
    m["n"] += n
    if m["reward"] != reward or m["case"] != case:  # the same text should always score the same
        m["varies"] = True


def group_outcomes(ids, rewards, cases, texts=None) -> dict[str, dict]:
    """Per prompt id (insertion order): completion count, case counts and reward range; with ``texts`` also
    ``moves`` = {move_key: {n, case, reward}} (which moves were sampled, how often, and what each scored)."""
    out: dict[str, dict] = {}
    texts = texts if texts is not None else [None] * len(ids)
    for i, r, c, t in zip(ids, rewards, cases, texts, strict=True):
        g = out.setdefault(i, {"n": 0, "cases": {}, "reward_min": r, "reward_max": r})
        g["n"] += 1
        g["cases"][c] = g["cases"].get(c, 0) + 1
        g["reward_min"], g["reward_max"] = min(g["reward_min"], r), max(g["reward_max"], r)
        if t is not None:
            _add_move(g.setdefault("moves", {}), move_key(t), 1, c, r)
    return out


def merge_group_outcomes(parts: list[dict[str, dict]]) -> dict[str, dict]:
    """Combine the group outcomes of several reward calls (a group split across calls is summed)."""
    out: dict[str, dict] = {}
    for part in parts:
        for i, g in part.items():
            if i not in out:
                out[i] = {"n": g["n"], "cases": dict(g["cases"]), "reward_min": g["reward_min"],
                          "reward_max": g["reward_max"]}
                if "moves" in g:
                    out[i]["moves"] = {k: dict(m) for k, m in g["moves"].items()}
                continue
            o = out[i]
            o["n"] += g["n"]
            for c, k in g["cases"].items():
                o["cases"][c] = o["cases"].get(c, 0) + k
            o["reward_min"], o["reward_max"] = min(o["reward_min"], g["reward_min"]), max(o["reward_max"], g["reward_max"])
            for k, m in g.get("moves", {}).items():
                _add_move(o.setdefault("moves", {}), k, m["n"], m["case"], m["reward"])
                if m.get("varies"):
                    o["moves"][k]["varies"] = True
    return out


def classify_group(g: dict) -> str:
    if g["reward_min"] != g["reward_max"]:
        return "mixed"
    n, cases = g["n"], g["cases"]
    if sum(cases.get(c, 0) for c in CORRECT_CASES) == n:
        return "all_correct"
    if sum(cases.get(c, 0) for c in WRONG_CASES) == n:
        return "all_wrong"
    if cases.get("illegal", 0) == n:
        return "all_illegal"
    return "zero_std_other"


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
        ids = kwargs.get("id")
        self.calls.append({
            "prompt_ids": list(dict.fromkeys(ids)) if ids is not None else None,  # distinct, in order
            "groups": (group_outcomes(ids, rewards, [d["case"] for _, d in res], [t for t, *_ in items])
                       if ids is not None else None),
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
                out_dir: str, report_to: str, top_k_off, lr: float | None = None, run_name: str | None = None,
                hub_id: str | None = None, save: bool = False) -> dict:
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
        learning_rate=t["lr"] if lr is None else lr,
        lr_scheduler_type=t["lr_scheduler"],
        warmup_steps=t["warmup_steps"],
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
        entropy_coef=g.get("entropy_coef", 0.0),  # entropy bonus (TRL 1.15; Unsloth supports a fixed coefficient)
        num_iterations=g["num_iterations"],
        use_vllm=backend == "unsloth",
        bf16=dtype == "bfloat16",
        fp16=dtype == "float16",
        logging_steps=1,
        save_strategy="steps" if save else "no",
        report_to=report_to,
        run_name=run_name,
        remove_unused_columns=False,
        log_completions=False,
    )
    if save:
        kw["save_steps"] = t["save_steps"]
        kw["save_total_limit"] = None  # keep every local checkpoint (adapter + optimizer state)
    if hub_id:
        if not save:
            raise ValueError("Pushing to the Hub needs checkpoint saving")
        kw.update(push_to_hub=True, hub_model_id=hub_id, hub_strategy="checkpoint",
                  hub_private_repo=cfg["hub"]["private"])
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


REWARD_CASES = {"binary": ("solution", "checkmate", "incorrect", "illegal"),
                "binary01": ("solution", "checkmate", "incorrect", "illegal"),
                "dense": ("solution", "checkmate", "draw", "engine", "illegal")}


def step_record(step: int, seconds: float, calls: list[dict], kind: str = "binary") -> dict:
    """One optimizer step's timing, reward cases and prompt ids, from the reward calls inside it."""
    cases = Counter()
    for c in calls:
        cases.update(c["cases"])
    n = sum(c["n_completions"] for c in calls)
    ids = [i for c in calls for i in (c.get("prompt_ids") or [])]
    groups = merge_group_outcomes([c["groups"] for c in calls if c.get("groups")])
    for g in groups.values():
        g["class"] = classify_group(g)
    counts = Counter(g["class"] for g in groups.values())
    return {
        "step": step,
        "seconds": seconds,
        "reward_seconds": sum(c["seconds"] for c in calls),
        "reward_calls": len(calls),
        "completions": n,
        "searches": sum(c["n_searches"] for c in calls),
        "cases": dict(cases),
        # every case of the reward kind present (0 when absent), so W&B curves have no gaps
        "case_frac": {k: cases.get(k, 0) / n for k in sorted(set(cases) | set(REWARD_CASES[kind]))} if n else {},
        "prompt_ids": ids,
        "groups": groups,  # {prompt id: {n, cases, reward_min, reward_max, moves, class}}
        "group_counts": {k: counts.get(k, 0) for k in GROUP_CLASSES},
        "n_groups": len(groups),
    }


def make_step_timer(reward_fn: GrpoReward, guard: dict | None, log_wandb: bool = False):
    from transformers import TrainerCallback

    class StepTimer(TrainerCallback):
        """Wall time between consecutive optimizer-step ends, with the reward time inside it.

        Steps are counted from this process's first step (after --resume that is not step 1)."""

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
            self.steps.append(step_record(state.global_step, now - self._t, calls, reward_fn.kind))
            self._t = now
            if guard is not None and len(self.steps) == 1 and guard.get("calls", 0) == 0:
                raise RuntimeError("No vLLM generate call was seen in the first step: the sampling params can't be "
                                   "verified (the generation path bypasses vllm.LLM.generate)")
            s = self.steps[-1]
            if log_wandb:
                import wandb

                if wandb.run is not None:  # HF's WandbCallback uses train/global_step as the x-axis
                    ng = s["n_groups"]
                    wandb.log({"train/global_step": s["step"], "time/step_s": s["seconds"],
                               "time/reward_s": s["reward_seconds"],
                               **{f"cases/{k}_frac": v for k, v in s["case_frac"].items()},
                               **({f"groups/{k}_frac": v / ng for k, v in s["group_counts"].items()} |
                                  {"groups/zero_std_frac": 1 - s["group_counts"]["mixed"] / ng} if ng else {})})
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


# --- run naming, Hub checkpoints, resume -------------------------------------------------

CKPT_FILES = ("adapter_config.json", "adapter_model.safetensors")
# Uploaded to the Hub repo root at the end; train_info.json goes last, since it marks a finished run.
RUN_FILES = ("log_history.json", "timing.json", "run_info.json", "prompt_ids.jsonl", "groups.jsonl",
             "train_info.json")
OPTIONAL_RUN_FILES = ("groups.jsonl",)  # absent from runs trained before 2026-12-14 (the LR pilot)


def apply_overrides(cfg: dict, sampling: dict, *, beta: float | None = None, temperature: float | None = None,
                    num_generations: int | None = None, entropy_coef: float | None = None) -> tuple[dict, dict, dict]:
    """Ablation overrides of frozen values (2026-12-15/16 diversity pilots): KL ``beta``, sampling ``temperature``,
    completions per prompt, entropy bonus ``entropy_coef``. Returns new (cfg, sampling, overrides); the inputs are not mutated. With more
    completions per prompt the prompts per step stay fixed and grad_accum grows (per_device_batch_size fixed)."""
    cfg = json.loads(json.dumps(cfg))
    sampling = dict(sampling)
    ov = {}
    if beta is not None:
        cfg["grpo"]["beta"] = ov["beta"] = float(beta)
    if temperature is not None:
        sampling["temperature"] = ov["temperature"] = float(temperature)
    if entropy_coef is not None:
        cfg["grpo"]["entropy_coef"] = ov["entropy_coef"] = float(entropy_coef)
    if num_generations is not None:
        g, t = cfg["grpo"], cfg["train"]
        total = g["prompts_per_step"] * num_generations
        if total % t["per_device_batch_size"]:
            raise ValueError(f"{g['prompts_per_step']} prompts x {num_generations} completions is not a multiple of "
                             f"per_device_batch_size {t['per_device_batch_size']}")
        g["num_generations"] = ov["num_generations"] = int(num_generations)
        t["grad_accum"] = ov["grad_accum"] = total // t["per_device_batch_size"]
    return cfg, sampling, ov


OVERRIDE_TO_GRPO_ARG = {"beta": "beta", "temperature": "temperature", "num_generations": "num_generations",
                        "entropy_coef": "entropy_coef", "grad_accum": "gradient_accumulation_steps"}


def check_overrides_applied(overrides: dict, gargs) -> None:
    """Fail if an override didn't reach the GRPOConfig (e.g. a renamed or dropped TRL argument)."""
    bad = {k: (v, getattr(gargs, OVERRIDE_TO_GRPO_ARG[k], None)) for k, v in overrides.items()
           if not math.isclose(float(getattr(gargs, OVERRIDE_TO_GRPO_ARG[k], float("nan"))), float(v))}
    if bad:
        raise RuntimeError(f"Overrides not applied to GRPOConfig (wanted, got): {bad}")


def grpo_run_name(reward: str, lr: float, seed: int, pilot: bool = False) -> str:
    """grpo-pilot-binary-lr1e-5-s0 (pilot) / grpo-dense-lr1e-5-s1 (main): output dir, Hub repo suffix, W&B run."""
    return f"grpo-{'pilot-' if pilot else ''}{reward}-lr{lr_tag(lr)}-s{seed}"


def checkpoint_dir_in_repo(step: int) -> str:
    return f"checkpoints/step-{step}"


def upload_checkpoint_adapter(api, hub_id: str, checkpoint_dir: str | Path, step: int) -> str:
    """Keep this checkpoint's adapter in the Hub repo as checkpoints/step-{step}/ (last-checkpoint/ is overwritten)."""
    checkpoint_dir = Path(checkpoint_dir)
    missing = [f for f in CKPT_FILES if not (checkpoint_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"{checkpoint_dir} has no {missing}: can't keep the step-{step} adapter")
    path = checkpoint_dir_in_repo(step)
    api.upload_folder(repo_id=hub_id, folder_path=str(checkpoint_dir), path_in_repo=path,
                      allow_patterns=list(CKPT_FILES), commit_message=f"adapter at step {step}")
    print(f"Hub: {hub_id}/{path}", flush=True)
    return path


def make_checkpoint_uploader(hub_id: str, api=None):
    from transformers import TrainerCallback

    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()

    class CheckpointUploader(TrainerCallback):
        def __init__(self):
            self.uploaded: list[int] = []

        def on_save(self, args, state, control, **kw):
            if state.is_world_process_zero:
                ck = Path(args.output_dir) / f"checkpoint-{state.global_step}"
                upload_checkpoint_adapter(api, hub_id, ck, state.global_step)
                self.uploaded.append(state.global_step)

    return CheckpointUploader()


def hub_run_state(api, hub_id: str) -> str:
    """'new' (no repo / nothing trained), 'partial' (has last-checkpoint/) or 'finished' (has train_info.json)."""
    from huggingface_hub.utils import RepositoryNotFoundError

    try:
        files = set(api.list_repo_files(hub_id))
    except RepositoryNotFoundError:
        return "new"
    if "train_info.json" in files:
        return "finished"
    if any(f.startswith("last-checkpoint/") for f in files):
        return "partial"
    return "new"


def fetch_finished_run(hub_id: str, out: Path, max_steps: int, download=None) -> dict:
    """Download a finished run's logs into ``out``; fail if it trained a different number of steps."""
    if download is None:
        from huggingface_hub import hf_hub_download as download
    out.mkdir(parents=True, exist_ok=True)
    for fn in RUN_FILES:
        try:
            download(hub_id, fn, local_dir=str(out))
        except Exception as e:  # EntryNotFoundError (huggingface_hub version-specific import path)
            if fn not in OPTIONAL_RUN_FILES or "EntryNotFound" not in type(e).__name__:
                raise
            print(f"{hub_id} has no {fn} (trained before it was logged)", flush=True)
    info = json.loads((out / "train_info.json").read_text())
    if info["n_steps"] != max_steps:
        raise RuntimeError(f"{hub_id} finished at {info['n_steps']} steps, not the requested {max_steps}")
    return info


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
    ap = argparse.ArgumentParser(description="GRPO training (timing test, LR pilot, main runs).")
    ap.add_argument("--config", default="configs/grpo.yaml")
    ap.add_argument("--reward", choices=["dense", "binary", "binary01"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--max-steps", type=int, required=True)
    ap.add_argument("--lr", type=float, default=None, help="Default: the config's train.lr")
    ap.add_argument("--pilot", action="store_true", help="Name the run grpo-pilot-... (PLAN pilot step 5)")
    ap.add_argument("--run-name", default=None, help="Default: grpo[-pilot]-{reward}-lr{lr}-s{seed}")
    ap.add_argument("--out", default=None, help="Default: {output_dir}/{run_name}")
    ap.add_argument("--hub", action="store_true",
                    help="Save checkpoints every train.save_steps and push them + the final adapter to the run's Hub repo")
    ap.add_argument("--resume", choices=["no", "auto"], default="no",
                    help="auto (needs --hub): continue from the repo's last-checkpoint/, or skip a finished run")
    ap.add_argument("--save-steps", type=int, default=None, help="Save local checkpoints every N steps (smoke tests)")
    ap.add_argument("--resume-from", default=None, help="Resume from a local checkpoint dir (smoke tests)")
    ap.add_argument("--backend", choices=["unsloth", "hf-cpu"], default="unsloth")
    ap.add_argument("--model", default=None, help="Override the Hub model (local smoke tests)")
    ap.add_argument("--offline", action="store_true", help="No HF_TOKEN needed (public / cached --model)")
    ap.add_argument("--limit", type=int, default=None, help="First N pool positions only (smoke tests)")
    ap.add_argument("--nodes", type=int, default=None, help="Override stockfish.live.nodes (smoke tests)")
    ap.add_argument("--engines", type=int, default=None, help="Override reward.engines")
    ap.add_argument("--wandb", action="store_true", help="Log to W&B (needs WANDB_API_KEY)")
    # Ablations of frozen values (diversity pilots, 2026-12-15); logged as "overrides" in run_info / train_info.
    ap.add_argument("--beta", type=float, default=None, help="Override grpo.beta (KL coefficient)")
    ap.add_argument("--temperature", type=float, default=None, help="Override the GRPO sampling temperature")
    ap.add_argument("--entropy-coef", type=float, default=None, help="Override grpo.entropy_coef (entropy bonus)")
    ap.add_argument("--num-generations", type=int, default=None,
                    help="Override completions per prompt (prompts per step fixed; grad_accum adjusted)")
    args = ap.parse_args(argv)
    if args.offline and (args.hub or args.wandb):
        ap.error("--offline can't be combined with --hub / --wandb")
    if args.resume != "no" and not args.hub:
        ap.error("--resume auto needs --hub")
    if args.resume_from and args.hub:
        ap.error("--resume-from is for local smoke tests; with --hub use --resume auto")
    return args


def main(argv=None) -> dict:
    args = parse_args(argv)
    t_start = time.time()
    cfg = load_config(args.config)
    sampling = load_config(cfg["sampling_from"])["sampling"]
    cfg, sampling, overrides = apply_overrides(cfg, sampling, beta=args.beta, temperature=args.temperature,
                                               num_generations=args.num_generations, entropy_coef=args.entropy_coef)
    if overrides:
        print(f"Overriding frozen values: {overrides}", flush=True)
    rcfg = load_config(cfg["rewards_config"])
    lr = float(cfg["train"]["lr"]) if args.lr is None else args.lr
    name = args.run_name or grpo_run_name(args.reward, lr, args.seed, args.pilot)
    out = Path(args.out or Path(cfg["output_dir"]) / name)
    out.mkdir(parents=True, exist_ok=True)
    if args.save_steps:
        cfg["train"]["save_steps"] = args.save_steps
    save = args.hub or bool(args.save_steps)

    if not args.offline and not os.environ.get("HF_TOKEN"):
        sys.exit("HF_TOKEN is not set (the SFT model is private); use --offline with a public --model for smoke tests")
    if args.wandb and not os.environ.get("WANDB_API_KEY"):
        sys.exit("--wandb needs WANDB_API_KEY")

    hub_id, api, resume_from = None, None, args.resume_from
    if args.hub:
        from huggingface_hub import HfApi, snapshot_download, whoami

        api = HfApi()
        ns = cfg["hub"]["namespace"] or whoami()["name"]
        hub_id = f"{ns}/{cfg['hub']['repo_prefix']}{name}"
        state = hub_run_state(api, hub_id)
        print(f"Hub repo {hub_id}: {state}", flush=True)
        if state != "new" and args.resume == "no":
            sys.exit(f"{hub_id} already has a {state} run; pass --resume auto (or pick another --run-name)")
        if state == "finished":
            info = fetch_finished_run(hub_id, out, args.max_steps)
            print(f"{name} already finished ({info['n_steps']} steps); logs downloaded to {out}, not retraining")
            return info | {"skipped": True}
        api.create_repo(hub_id, private=cfg["hub"]["private"], exist_ok=True)
        if state == "partial":
            snapshot_download(hub_id, allow_patterns=["last-checkpoint/*"], local_dir=str(out / "trainer"))
            resume_from = str(out / "trainer" / "last-checkpoint")
            print(f"Resuming from {hub_id} last-checkpoint (step {resumed_start_step(resume_from)})", flush=True)
    if args.wandb:
        os.environ.setdefault("WANDB_PROJECT", cfg["wandb"]["project"])
        os.environ["WANDB_ENTITY"] = resolve_wandb_entity()  # fail fast, before the model loads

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
                     top_k_off=top_k_off_value(GRPOConfig), lr=lr, run_name=name, hub_id=hub_id, save=save)
    kw, dropped = filter_supported(kw, GRPOConfig)
    if dropped:
        print(f"GRPOConfig in this TRL has no {dropped}; not set", flush=True)
    gargs = GRPOConfig(**kw)
    check_overrides_applied(overrides, gargs)

    wb_run = None
    if args.wandb:
        resume_id = hub_wandb_run_id(hub_id) if (hub_id and resume_from) else None
        wb_run = start_wandb_run(name, {
            "reward": args.reward, "lr": lr, "seed": args.seed, "max_steps": args.max_steps, "pilot": args.pilot,
            "model": model_name, "backend": args.backend, "dtype": dtype, "lora": cfg["lora"], "grpo": cfg["grpo"],
            "train": cfg["train"], "sampling": sampling, "overrides": overrides, "prompt_version": PROMPT_VERSION,
            "hub_repo": hub_id,
            "commit": _git_commit(),
        }, resume_id=resume_id)
        if hub_id and wb_run.id != resume_id:  # a new run (fresh start, or the old one couldn't be reopened)
            record_wandb_run_on_hub(hub_id, wb_run, cfg["hub"]["private"])

    timer = make_step_timer(reward_fn, guard, log_wandb=args.wandb)
    callbacks = [timer]
    uploader = None
    if hub_id:
        uploader = make_checkpoint_uploader(hub_id, api)
        callbacks.append(uploader)
    trainer = GRPOTrainer(model=model, processing_class=tok, reward_funcs=[reward_fn], args=gargs,
                          train_dataset=ds, callbacks=callbacks)

    start_step = resumed_start_step(resume_from)
    t0 = time.time()
    try:
        trainer.train(resume_from_checkpoint=resume_from)
    finally:
        if engines is not None:
            engines.close()
    train_s = time.time() - t0
    n_steps = trainer.state.global_step
    if save:
        trainer.save_model(str(out / "adapter"))  # final adapter (PEFT) for local merges

    timing = summarize_timing(timer.steps, cfg["timing"]["skip_first"], cfg["grpo"]["steps"])
    timing |= {"reward": args.reward,
               "steps": [{k: v for k, v in s.items() if k not in ("prompt_ids", "groups")} for s in timer.steps],
               "reward_calls": [{k: v for k, v in c.items() if k not in ("prompt_ids", "groups")}
                                for c in reward_fn.calls],
               "model_load_s": load_s, "train_s": train_s, "script_s": time.time() - t_start,
               "resumed_from_step": start_step}
    mem = None
    if args.backend == "unsloth":
        import torch
        mem = {"max_allocated_gb": torch.cuda.max_memory_allocated() / 1024**3,
               "max_reserved_gb": torch.cuda.max_memory_reserved() / 1024**3}
    run_info = {
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "argv": sys.argv[1:] if argv is None else argv,
        "run_name": name,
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
        "overrides": overrides,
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
    log_history = trainer.state.log_history  # restored from the checkpoint after a resume: the whole run
    rewards_logged = [e[k] for e in log_history for k in e if k == "reward"]
    train_info = {
        "run_name": name,
        "reward": args.reward,
        "lr": lr,
        "seed": args.seed,
        "pilot": args.pilot,
        "overrides": overrides,
        "max_steps": args.max_steps,
        "n_steps": n_steps,
        "resumed_from_step": start_step if resume_from else None,
        "steps_this_process": n_steps - start_step,
        "base_model": model_name,  # what the adapter is merged into (the merged SFT model)
        "backend": args.backend,
        "dtype": dtype,
        "gpu": gpu,
        "hub_repo": hub_id,
        "checkpoints_on_hub": [checkpoint_dir_in_repo(s) for s in uploader.uploaded] if uploader else [],
        "wandb_run_id": wb_run.id if wb_run else None,
        "wandb_project": wb_run.project if wb_run else None,
        "wandb_entity": wb_run.entity if wb_run else None,
        "mean_reward_last_50_logged": statistics.fmean(rewards_logged[-50:]) if rewards_logged else None,
        "train_s_this_process": train_s,
        "step_s_mean": timing.get("step_s_mean"),
        "git_commit": _git_commit(),
        "finished_utc": run_info["finished_utc"],
    }
    (out / "timing.json").write_text(json.dumps(_jsonable(timing), indent=2) + "\n")
    (out / "log_history.json").write_text(json.dumps(_jsonable(log_history), indent=2) + "\n")
    (out / "run_info.json").write_text(json.dumps(_jsonable(run_info), indent=2) + "\n")
    with open(out / "prompt_ids.jsonl", "w") as f:
        for s in timer.steps:
            f.write(json.dumps({"step": s["step"], "prompt_ids": s["prompt_ids"]}) + "\n")
    with open(out / "groups.jsonl", "w") as f:  # per step: every group's case counts and class (zero-std breakdown)
        for s in timer.steps:
            f.write(json.dumps(_jsonable({"step": s["step"], "groups": s["groups"]})) + "\n")
    (out / "train_info.json").write_text(json.dumps(_jsonable(train_info), indent=2) + "\n")

    if wb_run is not None:
        wb_run.summary.update({k: train_info[k] for k in ["n_steps", "step_s_mean", "mean_reward_last_50_logged",
                                                          "dtype", "git_commit"]})
        wb_run.finish()
    if hub_id:
        trainer.push_to_hub(commit_message=f"{name}: final adapter ({n_steps} steps)")
        for fn in RUN_FILES:  # train_info.json last: it marks the run as finished for --resume auto
            api.upload_file(path_or_fileobj=str(out / fn), path_in_repo=fn, repo_id=hub_id, commit_message=fn)
        print(f"Hub: final adapter + {list(RUN_FILES)} → {hub_id}", flush=True)
    if timing.get("n_steps_timed"):
        p = timing["projection"]
        print(f"step {timing['step_s_mean']:.2f} s (reward {timing['reward_s_mean']:.2f} s) over "
              f"{timing['n_steps_timed']} steps -> {p['steps']} steps: dense {p['dense_h']:.2f} h, "
              f"binary ≈ {p['binary_h_estimate']:.2f} h", flush=True)
    return train_info


if __name__ == "__main__":
    main()
