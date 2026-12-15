import json

import chess
import pytest

from src.train_grpo import classify_group
from src.grpo_diagnostics import (
    analyze,
    classify_pattern,
    compare_greedy,
    first_seen_step,
    greedy_pool,
    groups_by_step,
    groups_solve_rate,
    window_means,
    windows,
    zero_std_vs_trl,
)

# White to move: d1d8 mates (back rank), d1d7 is legal but wrong, a8a1 is illegal (no piece on a8)
FEN = "6k1/5ppp/8/8/8/8/5PPP/3Q2K1 w - - 0 1"


def rec(i, status, output="x"):
    return {"id": i, "status": status, "output": output, "band": 0, "ply": 0}


def test_greedy_pool_scores_like_the_reward():
    class Fake:
        def __init__(self):
            self.batches = []

        def generate(self, batch):
            self.batches.append(len(batch))
            return ["d1d8", "d1d7", "a8a1", "nonsense"][: len(batch)]

    rows = [{"PuzzleId": "p", "ply": k, "band": 1, "fen": FEN, "solution": "d1d8"} for k in range(4)]
    fake = Fake()
    out = greedy_pool(rows, fake, batch_size=4)
    assert [r["status"] for r in out] == ["correct", "wrong", "illegal", "unparseable"]
    assert out[0]["id"] == "p:0" and out[3]["id"] == "p:3" and fake.batches == [4]
    assert chess.Board(FEN).is_legal(chess.Move.from_uci("d1d8"))


def test_first_seen_step():
    ids = [{"step": 2, "prompt_ids": ["b", "a"]}, {"step": 1, "prompt_ids": ["a", "c"]}]
    assert first_seen_step(ids) == {"a": 1, "c": 1, "b": 2}


def test_compare_greedy_and_mcnemar_direction():
    a = {"1": rec("1", "correct", "e2e4"), "2": rec("2", "wrong", "a2a3"), "3": rec("3", "illegal", "z")}
    b = {"1": rec("1", "correct", "e2e4"), "2": rec("2", "correct", "b2b3"), "3": rec("3", "wrong", "h2h3")}
    c = compare_greedy(a, b, ["1", "2", "3"])
    assert c["sft_acc"] == pytest.approx(1 / 3) and c["grpo_acc"] == pytest.approx(2 / 3)
    assert c["mcnemar"]["only_first"] == 1 and c["mcnemar"]["only_second"] == 0  # GRPO-only correct first
    assert c["same_output_frac"] == pytest.approx(1 / 3)
    assert c["transitions"] == {"correct->correct": 1, "illegal->wrong": 1, "wrong->correct": 1}
    assert c["sft_illegal_rate"] == pytest.approx(1 / 3) and c["grpo_illegal_rate"] == 0
    assert compare_greedy(a, b, []) == {"n": 0}


def _comp(delta, p):
    return {"n": 100, "delta": delta, "mcnemar": {"p": p}}


def test_classify_pattern():
    assert classify_pattern(_comp(0.1, 0.001), _comp(0.0, 1.0), 0.05)["pattern"] == "memorization"
    assert classify_pattern(_comp(0.1, 0.001), _comp(0.05, 0.01), 0.05)["pattern"] == "generalization"
    assert classify_pattern(_comp(0.01, 0.5), _comp(0.0, 1.0), 0.05)["pattern"].startswith("no greedy change")
    assert classify_pattern(_comp(-0.1, 0.001), _comp(0.0, 1.0), 0.05)["pattern"] == "greedy got worse"


def test_windows_line_up_positions_and_steps():
    a = {i: rec(i, "correct" if i in ("a", "b") else "wrong") for i in "abcd"}
    b = {i: rec(i, "correct" if i == "a" else "wrong") for i in "abcd"}
    seen = {"a": 1, "b": 1, "c": 3, "d": 4}
    solve = {1: 0.2, 2: 0.4, 3: 0.6, 4: 0.8}
    screen = {"a": 8, "b": 8, "c": 4, "d": 0}
    w = windows(a, b, seen, solve, screen, size=2, groups_solve={"a": 0.5, "b": 1.0})
    assert [x["steps"] for x in w] == ["1-2", "3-4"]
    assert w[0] == {"steps": "1-2", "n_positions": 2, "train_sampled_solve": pytest.approx(0.3),
                    "screen_sampled_solve": 0.5, "sft_greedy_acc": 1.0, "grpo500_greedy_acc": 0.5,
                    "groups_run_sampled_solve": 0.75}
    assert w[1]["groups_run_sampled_solve"] is None and w[1]["screen_sampled_solve"] == pytest.approx(4 / 32)


def _g(cls, cases, n=16):
    return {"n": n, "cases": cases, "class": cls}


def test_groups_by_step_window_means_and_trl_check():
    groups = [
        {"step": 1, "groups": {"a": _g("all_correct", {"solution": 16}), "b": _g("mixed", {"solution": 4, "incorrect": 12})}},
        {"step": 2, "groups": {"a": _g("all_wrong", {"incorrect": 16}), "b": _g("all_illegal", {"illegal": 16})}},
    ]
    rows = groups_by_step(groups)
    assert rows[0]["all_correct_frac"] == 0.5 and rows[0]["mixed_frac"] == 0.5 and rows[0]["zero_std_frac"] == 0.5
    assert rows[1]["zero_std_frac"] == 1.0 and rows[1]["all_illegal_frac"] == 0.5
    assert rows[0]["binary_zero_std_frac"] == 0.5 and rows[0]["signal_beyond_binary_frac"] == 0.0
    w = window_means(rows, size=2)
    assert w == [{"steps": "1-2", "all_correct_frac": 0.25, "all_wrong_frac": 0.25, "all_illegal_frac": 0.25,
                  "zero_std_other_frac": 0.0, "mixed_frac": 0.25, "zero_std_frac": 0.75,
                  "binary_zero_std_frac": 0.75, "signal_beyond_binary_frac": 0.0}]
    lh = [{"step": 1, "frac_reward_zero_std": 0.5}, {"step": 2, "frac_reward_zero_std": 0.875}, {"loss": 1}]
    assert zero_std_vs_trl(rows, lh) == {"steps_compared": 2, "max_abs_diff": pytest.approx(0.125)}
    assert groups_solve_rate(groups) == {"a": 1.0, "b": 0.25}  # first exposure only


def test_analyze_end_to_end(tmp_path):
    ids = ["p1:0", "p2:0", "p3:1", "p4:0"]
    pool = tmp_path / "pool.jsonl"
    pool.write_text("".join(json.dumps({"PuzzleId": i.split(":")[0], "ply": int(i.split(":")[1]), "band": 0,
                                        "Rating": 800, "fen": FEN, "target": "d1d8", "n_correct": k}) + "\n"
                            for i, k in zip(ids, [2, 5, 9, 14])))
    (tmp_path / "ids.txt").write_text("\n".join(ids) + "\n")
    res = tmp_path / "res"
    for label, statuses in {"sft": ["correct", "wrong", "wrong", "illegal"],
                            "grpo": ["correct", "correct", "wrong", "wrong"]}.items():
        d = res / "diagnostics" / "pool-greedy" / label
        d.mkdir(parents=True)
        d.joinpath("positions.jsonl").write_text("".join(json.dumps(rec(i, s, s)) + "\n" for i, s in zip(ids, statuses)))
    run = res / "train-run"
    run.mkdir()
    run.joinpath("prompt_ids.jsonl").write_text(json.dumps({"step": 1, "prompt_ids": ["p1:0", "p2:0"]}) + "\n")
    run.joinpath("timing.json").write_text(json.dumps({"steps": [{"step": 1, "completions": 32,
                                                                  "cases": {"solution": 8, "incorrect": 24}}]}))
    grun = res / "groups-run"
    grun.mkdir()
    grun.joinpath("prompt_ids.jsonl").write_text(run.joinpath("prompt_ids.jsonl").read_text())
    grun.joinpath("groups.jsonl").write_text(json.dumps({"step": 1, "groups": {
        "p1:0": _g("all_correct", {"solution": 16}), "p2:0": _g("mixed", {"solution": 2, "illegal": 14})}}) + "\n")
    grun.joinpath("log_history.json").write_text(json.dumps([{"step": 1, "frac_reward_zero_std": 0.5}]))
    cfg = {"pilot": {"results_dir": str(res)}, "data": {"pool": str(pool), "pool_ids": str(tmp_path / "ids.txt")}}

    s = analyze(cfg, "sft", "grpo", "train-run", "groups-run", 0.05)
    assert s["n_seen"] == 2 and s["n_unseen"] == 2
    assert s["greedy"]["seen"]["sft_acc"] == 0.5 and s["greedy"]["seen"]["grpo_acc"] == 1.0
    assert s["greedy"]["unseen"]["delta"] == 0
    assert s["pattern"]["pattern"].startswith("no greedy change")  # 1 discordant pair is far from significant
    assert s["by_screen_bin"]["seen"]["1-3"]["n"] == 1 and s["by_screen_bin"]["unseen"]["12-15"]["n"] == 1
    assert s["windows"][0]["train_sampled_solve"] == 0.25 and s["windows"][0]["groups_run_sampled_solve"] == 0.5625
    assert s["groups"]["check_vs_trl_frac_reward_zero_std"] == {"steps_compared": 1, "max_abs_diff": 0.0}
    assert s["groups"]["prompt_order_same_as_train_run"] is True
    for fn in ("summary.json", "windows.csv", "groups_by_step.csv"):
        assert (res / "diagnostics" / fn).exists()

    d = res / "diagnostics" / "pool-greedy" / "other"
    d.mkdir(parents=True)
    d.joinpath("positions.jsonl").write_text("".join(json.dumps(rec(i, "wrong", "w")) + "\n" for i in ids))
    s2 = analyze(cfg, "sft", "grpo", "train-run", None, 0.05, out="dense", compare="other")
    assert (res / "diagnostics" / "dense" / "summary.json").exists() and s2["out"] == "dense"
    v = s2["vs_compare"]
    assert v["compare"] == "other" and v["seen"]["sft_acc"] == 0 and v["seen"]["grpo_acc"] == 1.0
    assert v["all"]["mcnemar"]["only_first"] == 2

    run.joinpath("prompt_ids.jsonl").write_text(json.dumps({"step": 1, "prompt_ids": ["zz:0"]}) + "\n")
    with pytest.raises(ValueError, match="outside the greedy results"):
        analyze(cfg, "sft", "grpo", "train-run", None, 0.05)


def _dense(cases, rmin, rmax, n=16):
    g = {"n": n, "cases": cases, "reward_min": rmin, "reward_max": rmax}
    return g | {"class": classify_group(g)}


def test_dense_groups_signal_beyond_binary():
    groups = [{"step": 1, "groups": {
        "a": _dense({"engine": 16}, -0.8, 0.9),               # all wrong, engine tells them apart: signal binary lacks
        "b": _dense({"engine": 10, "draw": 6}, 0.2, 0.2),     # all wrong, identical rewards: zero-std all_wrong
        "c": _dense({"solution": 4, "engine": 12}, 1.0, 1.0),  # correct + wrong scored 1: zero-std, but binary has signal
        "d": _dense({"solution": 8, "engine": 8}, -0.5, 1.0),  # mixed under both
    }}]
    assert [g["class"] for g in groups[0]["groups"].values()] == ["mixed", "all_wrong", "zero_std_other", "mixed"]
    r = groups_by_step(groups)[0]
    assert r["zero_std_frac"] == 0.5 and r["binary_zero_std_frac"] == 0.5 and r["signal_beyond_binary_frac"] == 0.25


def _mg(moves, cls, rmin, rmax):
    n = sum(m["n"] for m in moves.values())
    cases = {}
    for m in moves.values():
        cases[m["case"]] = cases.get(m["case"], 0) + m["n"]
    return {"n": n, "cases": cases, "reward_min": rmin, "reward_max": rmax, "class": cls, "moves": moves}


def test_moves_analysis(tmp_path):
    from src.grpo_diagnostics import analyze_moves, group_move_stats, moves_windows

    one = _mg({"d1d7": {"n": 16, "case": "engine", "reward": -1.0}}, "all_wrong", -1.0, -1.0)
    many = _mg({f"m{k}": {"n": 2, "case": "incorrect", "reward": 0.0} for k in range(8)}, "all_wrong", 0.0, 0.0)
    mixed = _mg({"d1d8": {"n": 4, "case": "solution", "reward": 1.0},
                 "d1d7": {"n": 12, "case": "incorrect", "reward": 0.0}}, "mixed", 0.0, 1.0)
    st = group_move_stats(one)
    assert st["distinct"] == 1 and st["mode"] == "d1d7" and st["mode_share"] == 1.0
    assert group_move_stats(mixed)["mode"] == "d1d7" and group_move_stats(mixed)["mode_share"] == 0.75
    groups = [{"step": 1, "groups": {"a": one, "b": many}}, {"step": 2, "groups": {"c": mixed}}]
    rows = {r["bucket"]: r for r in moves_windows(groups, {"sft": {"a": "d1d7", "b": "zz"}}, size=50)}
    assert rows["all_wrong_at_floor"]["distinct_1_frac"] == 1.0 and rows["all_wrong_at_floor"]["mode_is_sft_greedy_frac"] == 1.0
    assert rows["all_wrong"]["mean_distinct"] == 8 and rows["all_wrong"]["distinct_4-8_frac"] == 1.0
    assert rows["all_wrong"]["mode_is_sft_greedy_frac"] == 0.0 and rows["mixed"]["mode_is_sft_greedy_frac"] is None

    res = tmp_path / "res"
    (res / "run").mkdir(parents=True)
    (res / "run" / "groups.jsonl").write_text("".join(json.dumps(g) + "\n" for g in groups))
    d = res / "diagnostics" / "pool-greedy" / "sft"
    d.mkdir(parents=True)
    d.joinpath("positions.jsonl").write_text(json.dumps({"id": "a", "output": " D1D7"}) + "\n")
    s = analyze_moves({"pilot": {"results_dir": str(res)}}, [("run", ["sft"])])
    allw = s["run"]["summary"]["all"]["all_wrong_at_floor"]
    assert allw["one_move_frac"] == 1.0 and allw["mode_is_sft_greedy_frac"] == 1.0 and allw["distinct_hist"] == {1: 1}
    assert s["run"]["summary"]["moves_with_varying_reward"] == 0
    assert (res / "diagnostics" / "moves" / "summary.json").exists() and (res / "diagnostics" / "moves" / "run_windows.csv").exists()
    analyze_moves({"pilot": {"results_dir": str(res)}}, [("run", [])], out="variant")
    assert (res / "diagnostics" / "moves" / "variant" / "summary.json").exists()
    with pytest.raises(ValueError, match="no moves"):
        moves_windows([{"step": 1, "groups": {"a": {k: v for k, v in one.items() if k != "moves"}}}], {})
