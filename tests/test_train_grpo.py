import dataclasses
import json
from types import SimpleNamespace

import chess
import pytest

from src.data import load_config
from src.rewards import binary_reward, stockfish_reward
from src.stockfish import default_binary_path
from src.train_grpo import (
    GrpoReward,
    _Collect,
    check_sampling_params,
    completion_text,
    filter_supported,
    grpo_kwargs,
    load_grpo_rows,
    prompt_text,
    summarize_timing,
    top_k_off_value,
)

CFG = load_config("configs/grpo.yaml")
SAMPLING = load_config(CFG["sampling_from"])["sampling"]
RCFG = load_config(CFG["rewards_config"])["reward"]

# White to move: Qxd8# is the solution; Qd7 / h3 legal wrong moves.
FEN = "3r2k1/5ppp/8/8/8/8/5PPP/3Q2K1 w - - 0 1"
# White to move: Qg7# (solution), Qg6 stalemate (draw, no engine), Qg2 quiet.
STALE = "7k/5K2/8/8/8/8/8/6Q1 w - - 0 1"


class FakeEngines:
    def __init__(self, wp):
        self.wp, self.searched = wp, []

    def search(self, keys):
        keys = sorted(keys)
        self.searched.append(keys)
        return {k: self.wp[k] for k in keys}


class FakeEvaluator:
    def __init__(self, wp):
        self.wp = wp

    def win_prob(self, board, move):
        return self.wp[(board.fen(), move.uci())]


# ---------- config ----------

def test_config_consistent_with_plan_and_sft():
    assert CFG["lora"] == load_config("configs/sft.yaml")["lora"]
    t, g = CFG["train"], CFG["grpo"]
    assert t["per_device_batch_size"] * t["grad_accum"] == g["prompts_per_step"] * g["num_generations"] == 128
    assert g["beta"] == 0.0 and SAMPLING["max_tokens"] == 16
    assert load_config(CFG["rewards_config"])["stockfish"]["live"] == {"nodes": 250000, "hash_mb": 16}


# ---------- data ----------

def test_load_grpo_rows_real_pool():
    rows = load_grpo_rows(CFG["data"]["pool"], CFG["data"]["pool_ids"], CFG["data"]["solution_wp"])
    assert len(rows) == 16000 and len({r["id"] for r in rows}) == 16000
    assert all(0.0 <= r["wp_solution"] <= 1.0 for r in rows)
    assert sorted({r["band"] for r in rows}) == list(range(8))


def test_load_grpo_rows_mismatch_fails(tmp_path):
    pool = tmp_path / "pool.jsonl"
    ids = tmp_path / "ids.txt"
    wp = tmp_path / "wp.jsonl"
    pool.write_text(json.dumps({"PuzzleId": "a", "ply": 0, "band": 0, "Rating": 900, "fen": FEN, "target": "d1d8"}) + "\n")
    ids.write_text("a:0\n")
    wp.write_text(json.dumps({"PuzzleId": "a", "ply": 0, "fen": FEN, "solution": "d1d8", "wp": 1.0}) + "\n")
    assert load_grpo_rows(pool, ids, wp)[0] == {"id": "a:0", "band": 0, "fen": FEN, "solution": "d1d8", "wp_solution": 1.0}
    wp.write_text(json.dumps({"PuzzleId": "a", "ply": 0, "fen": FEN, "solution": "d1d7", "wp": 1.0}) + "\n")
    with pytest.raises(ValueError, match="different fen/solution"):
        load_grpo_rows(pool, ids, wp)
    wp.write_text(json.dumps({"PuzzleId": "b", "ply": 0, "fen": FEN, "solution": "d1d8", "wp": 1.0}) + "\n")
    with pytest.raises(ValueError, match="no pre-computed"):
        load_grpo_rows(pool, ids, wp)


def test_prompt_text_uses_v1_messages_with_generation_prompt():
    seen = {}

    class Tok:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            seen.update(messages=messages, tokenize=tokenize, agp=add_generation_prompt)
            return "rendered"

    assert prompt_text(Tok(), FEN) == "rendered"
    assert seen["tokenize"] is False and seen["agp"] is True
    assert FEN in seen["messages"][1]["content"] and "White" in seen["messages"][1]["content"]


# ---------- rewards ----------

def test_completion_text_formats():
    assert completion_text("e2e4") == "e2e4"
    assert completion_text([{"role": "assistant", "content": "e2e4"}]) == "e2e4"
    with pytest.raises(TypeError):
        completion_text(3)


def test_binary_reward_matches_frozen_function():
    f = GrpoReward("binary", RCFG)
    comps = ["d1d8", "d1d7", "zz", "d1h8", " d1d8\n"]
    got = f(None, comps, fen=[FEN] * 5, solution=["d1d8"] * 5, wp_solution=[1.0] * 5)
    want = [binary_reward(c, chess.Board(FEN), chess.Move.from_uci("d1d8"), RCFG)[0] for c in comps]
    assert got == want == [1.0, 0.0, -1.0, -1.0, 1.0]
    assert f.__name__ == "binary_reward" and f.calls[0]["n_searches"] == 0


def test_binary01_reward_scores_illegal_zero():
    f = GrpoReward("binary01", RCFG)
    comps = ["d1d8", "d1d7", "zz", "d1h8", " d1d8\n"]
    got = f(None, comps, fen=[FEN] * 5, solution=["d1d8"] * 5, wp_solution=[1.0] * 5)
    assert got == [1.0, 0.0, 0.0, 0.0, 1.0] and f.__name__ == "binary01_reward"
    assert f.calls[0]["cases"] == {"solution": 2, "incorrect": 1, "illegal": 2}


def test_dense_reward_two_pass_matches_frozen_function_and_dedups():
    wp = {(FEN, "d1d7"): 0.0, (FEN, "h2h3"): 0.7, (STALE, "g1g2"): 0.9}
    eng = FakeEngines(wp)
    f = GrpoReward("dense", RCFG, eng)
    comps = ["d1d7", "d1d8", "h2h3", "d1d7", "xx", "g1g6", "g1g7", "g1g2"]
    fens = [FEN] * 5 + [STALE] * 3
    sols = ["d1d8"] * 5 + ["g1g7"] * 3
    wps = [0.99] * 5 + [1.0] * 3
    got = f(None, comps, fen=fens, solution=sols, wp_solution=wps)
    ev = FakeEvaluator(wp)
    want = [stockfish_reward(c, chess.Board(b), chess.Move.from_uci(s), ev, w, RCFG)[0]
            for c, b, s, w in zip(comps, fens, sols, wps)]
    assert got == pytest.approx(want)
    assert got == pytest.approx([-0.98, 1.0, 0.42, -0.98, -1.0, 0.0, 1.0, 0.8])
    # one search per distinct non-terminal legal move; solution / mate / stalemate / unparseable never searched
    assert eng.searched == [sorted(wp)]
    c = f.calls[0]
    assert c["n_searches"] == 3 and c["cases"] == {"engine": 4, "solution": 2, "illegal": 1, "draw": 1}


def test_collect_records_keys():
    col = _Collect()
    assert col.win_prob(chess.Board(FEN), chess.Move.from_uci("h2h3")) == 0.0
    assert col.keys == {(FEN, "h2h3")}


def test_dense_reward_needs_engines():
    with pytest.raises(ValueError):
        GrpoReward("dense", RCFG)
    with pytest.raises(ValueError):
        GrpoReward("other", RCFG)


# ---------- sampling ----------

def sp(**kw):
    base = dict(temperature=1.0, top_p=1.0, top_k=-1, min_p=0.0, repetition_penalty=1.0,
                presence_penalty=0.0, frequency_penalty=0.0, max_tokens=16, n=1, seed=None)
    return SimpleNamespace(**(base | kw))


def test_check_sampling_params():
    assert check_sampling_params(sp(), SAMPLING)["max_tokens"] == 16
    check_sampling_params(sp(top_k=0), SAMPLING)  # vLLM's other "off" value
    for bad in (dict(top_p=0.8), dict(top_k=20), dict(repetition_penalty=1.05), dict(max_tokens=32),
                dict(temperature=0.7)):
        with pytest.raises(RuntimeError, match="differ"):
            check_sampling_params(sp(**bad), SAMPLING)


# ---------- GRPOConfig kwargs ----------

def kwargs(backend="unsloth", top_k_off=None):
    return grpo_kwargs(CFG, SAMPLING, seed=1, dtype="bfloat16", backend=backend, max_steps=20,
                       out_dir="/tmp/x", report_to="none", top_k_off=top_k_off)


def test_grpo_kwargs_frozen_values():
    kw = kwargs()
    assert kw["num_generations"] == 16 and kw["max_completion_length"] == 16 and kw["beta"] == 0.0
    assert kw["temperature"] == 1.0 and kw["top_p"] == 1.0 and kw["top_k"] is None and kw["min_p"] == 0.0
    assert kw["repetition_penalty"] == 1.0 and kw["use_vllm"] and kw["bf16"] and not kw["fp16"]
    assert kw["generation_kwargs"] == {"presence_penalty": 0.0, "frequency_penalty": 0.0}
    assert kw["per_device_train_batch_size"] * kw["gradient_accumulation_steps"] == 128
    assert "loss_type" not in kw  # null -> TRL default
    cpu = kwargs("hf-cpu", 0)
    assert not cpu["use_vllm"] and cpu["optim"] == "adamw_torch" and cpu["top_k"] == 0


def test_grpo_kwargs_rejects_wrong_batch():
    bad = json.loads(json.dumps(CFG))
    bad["train"]["grad_accum"] = 2
    with pytest.raises(ValueError, match="prompts x"):
        grpo_kwargs(bad, SAMPLING, seed=1, dtype="bfloat16", backend="unsloth", max_steps=1, out_dir="x",
                    report_to="none", top_k_off=None)


def test_filter_supported_and_top_k_off():
    @dataclasses.dataclass
    class Cfg:
        num_generations: int = 8
        top_k: int = 0
        beta: float = 0.04

    kw, dropped = filter_supported({"num_generations": 16, "beta": 0.0, "log_completions": False}, Cfg)
    assert kw == {"num_generations": 16, "beta": 0.0} and dropped == ["log_completions"]
    with pytest.raises(RuntimeError, match="has no"):
        filter_supported({"temperature": 1.0}, Cfg)
    assert top_k_off_value(Cfg) == 0

    @dataclasses.dataclass
    class Cfg50:
        top_k: int = 50

    assert top_k_off_value(Cfg50) == -1


# ---------- timing ----------

def test_summarize_timing():
    steps = [{"seconds": s, "reward_seconds": r, "searches": n} for s, r, n in
             [(30, 5, 40), (12, 2, 30), (10, 2, 30), (14, 4, 50)]]
    t = summarize_timing(steps, skip=2, total_steps=2000)
    assert t["n_steps_timed"] == 2 and t["step_s_mean"] == 12 and t["reward_s_mean"] == 3
    assert t["searches_per_step_mean"] == 40
    assert t["projection"]["dense_h"] == pytest.approx(12 * 2000 / 3600)
    assert t["projection"]["binary_h_estimate"] == pytest.approx(9 * 2000 / 3600)
    assert summarize_timing([], 2, 2000) == {"n_steps_timed": 0}


# ---------- engine-backed ----------

@pytest.mark.skipif(not default_binary_path().exists(), reason="Stockfish 19 not installed")
def test_engine_pool_matches_single_evaluator():
    from src.stockfish import StockfishEvaluator
    from src.train_grpo import EnginePool

    settings = {"version": "19", "path": None, "threads": 1, "hash_mb": 16, "nodes": 2000}
    keys = [(FEN, "d1d7"), (FEN, "h2h3"), (FEN, "g1f1")]
    pool = EnginePool(settings, 2)
    try:
        got = pool.search(set(keys))
    finally:
        pool.close()
    with StockfishEvaluator(settings) as ev:
        want = {k: ev.win_prob(chess.Board(k[0]), chess.Move.from_uci(k[1])) for k in keys}
    assert got == want
