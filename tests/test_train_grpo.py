import dataclasses
import json
from types import SimpleNamespace

import chess
import pytest

from src.data import load_config
from src.rewards import binary_reward, stockfish_reward
from src.stockfish import default_binary_path
from src.train_grpo import (
    GROUP_CLASSES,
    OPTIONAL_RUN_FILES,
    RUN_FILES,
    GrpoReward,
    _Collect,
    check_sampling_params,
    checkpoint_dir_in_repo,
    classify_group,
    completion_text,
    fetch_finished_run,
    filter_supported,
    grpo_kwargs,
    grpo_run_name,
    group_outcomes,
    hub_run_state,
    load_grpo_rows,
    merge_group_outcomes,
    parse_args,
    prompt_text,
    step_record,
    summarize_timing,
    top_k_off_value,
    upload_checkpoint_adapter,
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


def test_config_frozen_pilot_values():
    g, t, p = CFG["grpo"], CFG["train"], CFG["pilot"]
    assert g["loss_type"] == "dapo" and g["num_iterations"] == 1
    assert t["lr_scheduler"] == "constant_with_warmup" and t["warmup_steps"] == 20 and "warmup_ratio" not in t
    assert t["save_steps"] == 250 and CFG["hub"]["private"] is True
    assert p["reward"] == "binary" and p["lrs"] == [3e-6, 1e-5, 3e-5] and p["steps"] == 500 and p["seed"] == 0
    assert p["eval_steps"] == [250, 500] and all(s % t["save_steps"] == 0 for s in p["eval_steps"])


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
    assert kw["loss_type"] == "dapo" and kw["num_iterations"] == 1
    assert kw["lr_scheduler_type"] == "constant_with_warmup" and kw["warmup_steps"] == 20
    assert kw["learning_rate"] == CFG["train"]["lr"] and kw["save_strategy"] == "no" and "push_to_hub" not in kw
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


def test_grpo_kwargs_lr_save_and_hub():
    kw = grpo_kwargs(CFG, SAMPLING, seed=0, dtype="bfloat16", backend="unsloth", max_steps=500, out_dir="/tmp/x",
                     report_to="wandb", top_k_off=None, lr=3e-5, run_name="r", hub_id="me/tiny-gambits-r", save=True)
    assert kw["learning_rate"] == 3e-5 and kw["run_name"] == "r" and kw["seed"] == 0
    assert kw["save_strategy"] == "steps" and kw["save_steps"] == 250 and kw["save_total_limit"] is None
    assert kw["push_to_hub"] and kw["hub_model_id"] == "me/tiny-gambits-r" and kw["hub_strategy"] == "checkpoint"
    assert kw["hub_private_repo"] is True
    with pytest.raises(ValueError, match="checkpoint saving"):
        grpo_kwargs(CFG, SAMPLING, seed=0, dtype="bfloat16", backend="unsloth", max_steps=500, out_dir="/tmp/x",
                    report_to="none", top_k_off=None, hub_id="me/r", save=False)


def test_filter_supported_requires_hub_and_frozen_fields():
    @dataclasses.dataclass
    class Old:
        num_generations: int = 8

    for k in ("hub_private_repo", "push_to_hub", "loss_type", "warmup_steps", "save_steps"):
        with pytest.raises(RuntimeError, match="has no"):
            filter_supported({k: 1}, Old)


# ---------- naming / Hub / resume ----------

def test_grpo_run_name():
    assert grpo_run_name("binary", 1e-5, 0, pilot=True) == "grpo-pilot-binary-lr1e-5-s0"
    assert grpo_run_name("binary", 3e-6, 0, pilot=True) == "grpo-pilot-binary-lr3e-6-s0"
    assert grpo_run_name("dense", 3e-5, 1) == "grpo-dense-lr3e-5-s1"
    assert checkpoint_dir_in_repo(250) == "checkpoints/step-250"


class FakeHub:
    def __init__(self, files=None):
        self.files, self.uploads = files, []

    def list_repo_files(self, repo_id):
        if self.files is None:
            from huggingface_hub.utils import RepositoryNotFoundError
            raise RepositoryNotFoundError("nope", response=SimpleNamespace(headers={}, status_code=404, request=None))
        return self.files

    def upload_folder(self, **kw):
        self.uploads.append(kw)


def test_hub_run_state():
    assert hub_run_state(FakeHub(None), "me/r") == "new"
    assert hub_run_state(FakeHub([".gitattributes", "wandb_run.json"]), "me/r") == "new"
    assert hub_run_state(FakeHub(["last-checkpoint/adapter_model.safetensors"]), "me/r") == "partial"
    assert hub_run_state(FakeHub(["last-checkpoint/x", "train_info.json"]), "me/r") == "finished"


def test_upload_checkpoint_adapter(tmp_path):
    api = FakeHub([])
    with pytest.raises(FileNotFoundError):
        upload_checkpoint_adapter(api, "me/r", tmp_path, 250)
    for f in ("adapter_config.json", "adapter_model.safetensors", "optimizer.pt"):
        (tmp_path / f).write_text("x")
    assert upload_checkpoint_adapter(api, "me/r", tmp_path, 250) == "checkpoints/step-250"
    up = api.uploads[0]
    assert up["repo_id"] == "me/r" and up["path_in_repo"] == "checkpoints/step-250"
    assert up["allow_patterns"] == ["adapter_config.json", "adapter_model.safetensors"]  # no optimizer state


def test_fetch_finished_run(tmp_path):
    got = []

    def download(repo, fn, local_dir):
        got.append(fn)
        if fn == "train_info.json":
            (tmp_path / fn).write_text(json.dumps({"n_steps": 500}))

    assert fetch_finished_run("me/r", tmp_path, 500, download)["n_steps"] == 500
    assert got == list(RUN_FILES) and got[-1] == "train_info.json"
    with pytest.raises(RuntimeError, match="not the requested"):
        fetch_finished_run("me/r", tmp_path, 2000, download)


def test_fetch_finished_run_tolerates_missing_optional_files(tmp_path):
    class EntryNotFoundError(Exception):
        pass

    def download(repo, fn, local_dir):
        if fn in OPTIONAL_RUN_FILES:
            raise EntryNotFoundError(fn)
        if fn == "train_info.json":
            (tmp_path / fn).write_text(json.dumps({"n_steps": 500}))

    assert fetch_finished_run("me/r", tmp_path, 500, download)["n_steps"] == 500

    def broken(repo, fn, local_dir):
        raise EntryNotFoundError(fn)  # a required file missing still fails

    with pytest.raises(EntryNotFoundError):
        fetch_finished_run("me/r", tmp_path, 500, broken)


def test_parse_args_guards():
    base = ["--reward", "binary", "--seed", "0", "--max-steps", "500"]
    a = parse_args(base + ["--hub", "--wandb", "--resume", "auto", "--pilot", "--lr", "3e-6"])
    assert a.hub and a.resume == "auto" and a.lr == 3e-6 and a.out is None
    for bad in (["--offline", "--hub"], ["--offline", "--wandb"], ["--resume", "auto"],
                ["--hub", "--resume-from", "/tmp/c"]):
        with pytest.raises(SystemExit):
            parse_args(base + bad)


# ---------- per-step records ----------

def test_reward_records_distinct_prompt_ids_in_order():
    f = GrpoReward("binary", RCFG)
    f(None, ["d1d8", "zz", "d1d7", "d1d8"], fen=[FEN] * 4, solution=["d1d8"] * 4, wp_solution=[1.0] * 4,
      id=["a:0", "a:0", "b:1", "b:1"])
    assert f.calls[0]["prompt_ids"] == ["a:0", "b:1"]


def test_step_record_cases_and_ids():
    calls = [{"seconds": 0.1, "n_completions": 4, "n_searches": 0, "cases": {"solution": 1, "illegal": 3},
              "prompt_ids": ["a:0"]},
             {"seconds": 0.2, "n_completions": 4, "n_searches": 0, "cases": {"incorrect": 4}, "prompt_ids": ["b:1"]}]
    r = step_record(7, 5.0, calls, "binary")
    assert r["step"] == 7 and r["completions"] == 8 and r["reward_seconds"] == pytest.approx(0.3)
    assert r["prompt_ids"] == ["a:0", "b:1"] and r["cases"] == {"solution": 1, "illegal": 3, "incorrect": 4}
    assert r["case_frac"] == {"checkmate": 0.0, "illegal": 0.375, "incorrect": 0.5, "solution": 0.125}
    assert step_record(1, 1.0, [], "binary")["case_frac"] == {}


def test_group_outcomes_and_classes():
    g = group_outcomes(["a", "a", "b", "b", "c", "c", "d", "d"], [1, 1, 0, 0, -1, -1, 1, 0],
                       ["solution", "checkmate", "incorrect", "incorrect", "illegal", "illegal", "solution", "incorrect"])
    assert list(g) == ["a", "b", "c", "d"]
    assert g["a"] == {"n": 2, "cases": {"solution": 1, "checkmate": 1}, "reward_min": 1, "reward_max": 1}
    assert [classify_group(g[k]) for k in "abcd"] == ["all_correct", "all_wrong", "all_illegal", "mixed"]
    # binary01: wrong + illegal both score 0 -> zero std but no single case
    assert classify_group({"n": 2, "cases": {"incorrect": 1, "illegal": 1}, "reward_min": 0, "reward_max": 0}) \
        == "zero_std_other"


def test_merge_group_outcomes_sums_split_groups():
    a = group_outcomes(["x", "x"], [1, 1], ["solution", "solution"])
    b = group_outcomes(["x", "y"], [0, -1], ["incorrect", "illegal"])
    m = merge_group_outcomes([a, b])
    assert m["x"] == {"n": 3, "cases": {"solution": 2, "incorrect": 1}, "reward_min": 0, "reward_max": 1}
    assert classify_group(m["x"]) == "mixed" and classify_group(m["y"]) == "all_illegal"
    assert a["x"]["n"] == 2  # inputs not mutated


def test_reward_records_groups_and_step_record_counts():
    f = GrpoReward("binary", RCFG)
    # FEN's solution is d1d8; "zz" is unparseable -> illegal
    f(None, ["d1d8", "d1d8", "zz", "zz", "d1d8", "zz"], fen=[FEN] * 6, solution=["d1d8"] * 6,
      wp_solution=[1.0] * 6, id=["a:0", "a:0", "b:1", "b:1", "c:0", "c:0"])
    groups = f.calls[0]["groups"]
    assert groups["a:0"]["cases"] == {"solution": 2} and groups["b:1"]["cases"] == {"illegal": 2}
    r = step_record(3, 1.0, f.calls, "binary")
    assert r["n_groups"] == 3 and list(r["group_counts"]) == list(GROUP_CLASSES)
    assert r["group_counts"] == {"all_correct": 1, "all_wrong": 0, "all_illegal": 1, "zero_std_other": 0, "mixed": 1}
    assert r["groups"]["c:0"]["class"] == "mixed"
    assert step_record(1, 1.0, [], "binary")["n_groups"] == 0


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


def test_group_outcomes_log_moves_and_merge():
    from src.train_grpo import group_outcomes, merge_group_outcomes, move_key

    assert move_key("  E2E4 \n") == "e2e4" and len(move_key("x" * 100)) == 32
    a = group_outcomes(["p", "p", "q"], [0.0, 0.0, -1.0], ["incorrect", "incorrect", "illegal"], ["d1d7", " d1d7", "a8a1"])
    assert a["p"]["moves"] == {"d1d7": {"n": 2, "case": "incorrect", "reward": 0.0}}
    b = group_outcomes(["p", "p"], [1.0, 0.0], ["solution", "incorrect"], ["d1d8", "d1d7"])
    m = merge_group_outcomes([a, b])
    assert m["p"]["moves"] == {"d1d7": {"n": 3, "case": "incorrect", "reward": 0.0},
                               "d1d8": {"n": 1, "case": "solution", "reward": 1.0}}
    assert a["p"]["moves"]["d1d7"]["n"] == 2  # inputs not mutated
    c = group_outcomes(["p"], [0.5], ["engine"], ["d1d7"])
    assert merge_group_outcomes([a, c])["p"]["moves"]["d1d7"]["varies"] is True
    assert "moves" not in group_outcomes(["p"], [0.0], ["incorrect"])["p"]


def test_apply_overrides():
    from src.train_grpo import apply_overrides, grpo_kwargs

    cfg = {"grpo": {"beta": 0.0, "prompts_per_step": 8, "num_generations": 16, "max_prompt_length": 256,
                    "num_iterations": 1, "loss_type": "dapo"},
           "train": {"per_device_batch_size": 32, "grad_accum": 4}}
    sampling = {"temperature": 1.0}
    c, s, ov = apply_overrides(cfg, sampling)
    assert ov == {} and c == cfg and s == sampling
    c, s, ov = apply_overrides(cfg, sampling, beta=0.04, temperature=1.2, num_generations=32)
    assert ov == {"beta": 0.04, "temperature": 1.2, "num_generations": 32, "grad_accum": 8}
    assert c["grpo"]["beta"] == 0.04 and c["grpo"]["num_generations"] == 32 and c["train"]["grad_accum"] == 8
    assert s["temperature"] == 1.2 and c["grpo"]["prompts_per_step"] == 8
    assert cfg["grpo"]["beta"] == 0.0 and cfg["train"]["grad_accum"] == 4 and sampling["temperature"] == 1.0  # not mutated
    with pytest.raises(ValueError, match="multiple"):
        apply_overrides(cfg, sampling, num_generations=6)


def test_overrides_reach_grpo_config():
    import yaml

    from src.train_grpo import apply_overrides, grpo_kwargs

    cfg = yaml.safe_load(open("configs/grpo.yaml"))
    sampling = yaml.safe_load(open(cfg["sampling_from"]))["sampling"]
    c, s, _ = apply_overrides(cfg, sampling, beta=0.04, temperature=1.2, num_generations=32)
    kw = grpo_kwargs(c, s, seed=0, dtype="bfloat16", backend="unsloth", max_steps=500, out_dir="/tmp/x",
                     report_to="none", top_k_off=-1)
    assert kw["beta"] == 0.04 and kw["temperature"] == 1.2 and kw["num_generations"] == 32
    assert kw["per_device_train_batch_size"] * kw["gradient_accumulation_steps"] == 8 * 32


def test_entropy_override_and_applied_check():
    import types

    import yaml

    from src.train_grpo import apply_overrides, check_overrides_applied, grpo_kwargs

    cfg = yaml.safe_load(open("configs/grpo.yaml"))
    assert cfg["grpo"]["entropy_coef"] == 0.0
    sampling = yaml.safe_load(open(cfg["sampling_from"]))["sampling"]
    kw = grpo_kwargs(cfg, sampling, seed=0, dtype="bfloat16", backend="unsloth", max_steps=1, out_dir="/tmp/x",
                     report_to="none", top_k_off=-1)
    assert kw["entropy_coef"] == 0.0
    c, s, ov = apply_overrides(cfg, sampling, beta=0.3, temperature=1.2, entropy_coef=0.03, num_generations=32)
    assert ov == {"beta": 0.3, "temperature": 1.2, "entropy_coef": 0.03, "num_generations": 32, "grad_accum": 8}
    kw = grpo_kwargs(c, s, seed=0, dtype="bfloat16", backend="unsloth", max_steps=1, out_dir="/tmp/x",
                     report_to="none", top_k_off=-1)
    assert kw["entropy_coef"] == 0.03 and kw["beta"] == 0.3
    g = types.SimpleNamespace(beta=0.3, temperature=1.2, entropy_coef=0.03, num_generations=32,
                              gradient_accumulation_steps=8)
    check_overrides_applied(ov, g)
    g.entropy_coef = 0.0
    with pytest.raises(RuntimeError, match="entropy_coef"):
        check_overrides_applied(ov, g)
