import json

from src.compare_runs import compare, main


def _row(pid, outs, outcome, first, solved):
    return {"PuzzleId": pid, "model_outputs": outs, "outcome": outcome, "first_move_correct": first, "solved": solved}


def _write(d, rows):
    d.mkdir(parents=True)
    (d / "puzzles.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "metrics.json").write_text(json.dumps({"first_move_acc": 0.5, "full_solution_acc": 0.5, "illegal_rate": 0, "unparseable_rate": 0}))
    (d / "run_info.json").write_text(json.dumps({"model": str(d), "backend": "vllm", "dtype": "float16"}))


REF = [_row("a", ["e2e4"], "solved", True, True), _row("b", ["d2d4", "c2c4"], "wrong", True, False), _row("c", ["a1a2"], "illegal", False, False)]


def test_identical_runs():
    r = compare({x["PuzzleId"]: x for x in REF}, {x["PuzzleId"]: x for x in REF})
    assert (r["n"], r["identical"], r["differing"]) == (3, 3, [])


def test_a_later_ply_difference_counts_and_flips_are_tallied():
    other = [REF[0], _row("b", ["d2d4", "c2c3"], "solved", True, True), _row("c", ["a1a2"], "illegal", False, False)]
    r = compare({x["PuzzleId"]: x for x in REF}, {x["PuzzleId"]: x for x in other})
    assert r["identical"] == 2 and [d["PuzzleId"] for d in r["differing"]] == ["b"]
    assert r["correctness_flips"]["solved"] == {"ref_only": 0, "other_only": 1}
    assert r["correctness_flips"]["first_move_correct"] == {"ref_only": 0, "other_only": 0}


def test_subset_run_compares_only_common_puzzles(tmp_path):
    _write(tmp_path / "ref", REF)
    _write(tmp_path / "other", REF[:2])
    r = main([str(tmp_path / "ref"), str(tmp_path / "other"), "--out", str(tmp_path / "c.json")])
    assert (r["n"], r["identical"], r["missing_in_other"]) == (2, 2, 1)
    assert json.loads((tmp_path / "c.json").read_text())["identical"] == 2
