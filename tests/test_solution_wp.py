import json

import pytest

from src.solution_wp import (
    load_pool,
    merge_in_pool_order,
    position_id,
    summarize,
    verify_indices,
)
from src.stockfish import default_binary_path

# White to move: Qxd8# (back rank). Black to move: Qxd1#. Quiet-ish position: Kg1, Qd1 vs Rd8.
ROWS = [
    {"PuzzleId": "00aa1", "ply": 0, "band": 0, "Rating": 900, "fen": "3r2k1/5ppp/8/8/8/8/5PPP/3Q2K1 w - - 0 1", "target": "d1d8", "n_correct": 3},
    {"PuzzleId": "00aa2", "ply": 1, "band": 3, "Rating": 1500, "fen": "3q2k1/5ppp/8/8/8/8/5PPP/3R2K1 b - - 0 1", "target": "d8d1", "n_correct": 9},
    {"PuzzleId": "00aa3", "ply": 0, "band": 7, "Rating": 2300, "fen": "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", "target": "a1a8", "n_correct": 1},
]


def write_pool(tmp_path, rows, ids=None):
    pool = tmp_path / "pool.jsonl"
    pool.write_text("".join(json.dumps(r) + "\n" for r in rows))
    idf = tmp_path / "ids.txt"
    idf.write_text("\n".join(ids if ids is not None else [position_id(r) for r in rows]) + "\n")
    return pool, idf


def test_load_pool_ok_and_puzzle_ids_stay_strings(tmp_path):
    rows = load_pool(*write_pool(tmp_path, ROWS))
    assert [r["PuzzleId"] for r in rows] == ["00aa1", "00aa2", "00aa3"]
    assert rows[0]["solution"] == "d1d8" and "target" not in rows[0] and "n_correct" not in rows[0]


def test_load_pool_id_list_mismatch_fails(tmp_path):
    ids = [position_id(r) for r in ROWS][::-1]
    with pytest.raises(ValueError, match="does not match"):
        load_pool(*write_pool(tmp_path, ROWS, ids))


def test_load_pool_illegal_target_fails(tmp_path):
    bad = [dict(ROWS[0], target="e2e4")] + ROWS[1:]  # no piece on e2
    with pytest.raises(ValueError, match="illegal"):
        load_pool(*write_pool(tmp_path, bad))


def test_load_pool_finished_position_fails(tmp_path):
    mated = dict(ROWS[0], fen="R5k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1", target="g8f8")
    with pytest.raises(ValueError, match="already over"):
        load_pool(*write_pool(tmp_path, [mated]))


def test_merge_in_pool_order_and_missing():
    rows = [{"PuzzleId": p, "ply": 0} for p in ("a", "b", "c")]
    done = {f"{p}:0": {"PuzzleId": p, "ply": 0, "wp": i} for i, p in enumerate("cab")}
    assert [r["PuzzleId"] for r in merge_in_pool_order(rows, done)] == ["a", "b", "c"]
    del done["b:0"]
    with pytest.raises(RuntimeError, match="missing"):
        merge_in_pool_order(rows, done)


def test_verify_indices_fixed_and_spread():
    assert verify_indices(16000, 50)[:3] == [0, 320, 640] and len(verify_indices(16000, 50)) == 50
    assert verify_indices(3, 50) == [0, 1, 2]


def test_summarize_counts():
    res = [{"band": b, "wp": w, "score_mate": m, "depth": 10} for b, w, m in
           [(0, 1.0, 3), (0, 0.4, None), (1, 0.95, None)]]
    s = summarize(res)
    assert s["overall"]["n"] == 3 and s["overall"]["n_wp_lt_0.5"] == 1 and s["overall"]["n_wp_eq_1"] == 1
    assert s["by_band"]["0"]["n_mate_score"] == 1 and s["by_band"]["1"]["n_wp_lt_0.9"] == 0


# ---------- engine: compute, resume, verify (tiny node count) ----------

needs_engine = pytest.mark.skipif(not default_binary_path().exists(), reason="Stockfish 19 not installed")
SETTINGS = {"version": "19", "path": None, "threads": 1, "hash_mb": 16, "nodes": 5000}


@needs_engine
def test_compute_resume_and_verify(tmp_path):
    from src.solution_wp import compute, verify_solution_wp

    rows = load_pool(*write_pool(tmp_path, ROWS))
    out = tmp_path / "out"
    full = compute(rows, SETTINGS, out, workers=2)
    assert [position_id(r) for r in full] == [position_id(r) for r in rows]
    assert all(r["wp"] == 1.0 for r in full)  # all three solutions are mate in 1
    assert not (out / "solution_wp.partial.jsonl").exists()
    first = (out / "solution_wp.jsonl").read_text()

    # Resume: a partial file with one finished row -> only the other two are searched, same output.
    out2 = tmp_path / "out2"
    out2.mkdir()
    (out2 / "solution_wp.partial.jsonl").write_text(json.dumps(full[1]) + "\n")
    compute(rows, SETTINGS, out2, workers=1)
    assert compute.last_searched == 2
    assert (out2 / "solution_wp.jsonl").read_text() == first

    assert verify_solution_wp(SETTINGS, out / "solution_wp.jsonl", 3)["mismatches"] == []
    tampered = [dict(r) for r in full]
    tampered[2]["w"], tampered[2]["wp"] = 999, 0.9995
    (out / "solution_wp.jsonl").write_text("".join(json.dumps(r) + "\n" for r in tampered))
    res = verify_solution_wp(SETTINGS, out / "solution_wp.jsonl", 3)
    assert [m["id"] for m in res["mismatches"]] == ["00aa3:0"]


@needs_engine
def test_resume_with_different_settings_refused(tmp_path):
    from src.solution_wp import compute

    rows = load_pool(*write_pool(tmp_path, ROWS[:1]))
    out = tmp_path / "out"
    out.mkdir()
    (out / "settings.json").write_text(json.dumps(dict(SETTINGS, nodes=1)))
    with pytest.raises(RuntimeError, match="started with"):
        compute(rows, SETTINGS, out, workers=1)
