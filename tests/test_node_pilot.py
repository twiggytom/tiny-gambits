import json

import chess
import pytest

from src.node_pilot import (
    analyze,
    bucket,
    build_input_rows,
    build_tasks,
    draw_sample,
    error_stats,
    pairwise_ordering,
    save_or_verify_ids,
    spearman,
    task_key,
    wrong_moves,
)
from src.stockfish import default_binary_path

# White to move: Qxd8# is the solution; Qd7, h3, Kf1 are legal wrong moves; Qd2-d8?? n/a.
FEN = "3r2k1/5ppp/8/8/8/8/5PPP/3Q2K1 w - - 0 1"
# White to move: Qg7# (solution) vs. Qg6 stalemate (a drawing wrong move) vs. Qg2 (quiet).
STALE = "7k/5K2/8/8/8/8/8/6Q1 w - - 0 1"


def screen_row(pid, band, completions, statuses, fen=FEN, target="d1d8", ply=0):
    return {"PuzzleId": pid, "ply": ply, "band": band, "Rating": 1000 + band, "fen": fen, "target": target,
            "completions": completions, "statuses": statuses}


def test_wrong_moves_distinct_sorted_canonical():
    r = screen_row("a", 0, ["h2h3", " h2h3", "d1d7", "d1d8", "zz", "g1f1"],
                   ["wrong", "wrong", "wrong", "correct", "unparseable", "wrong"])
    assert wrong_moves(r) == ["d1d7", "g1f1", "h2h3"]


def test_wrong_moves_rejects_inconsistent_status():
    with pytest.raises(ValueError):
        wrong_moves(screen_row("a", 0, ["d1d8"], ["wrong"]))  # the solution marked wrong
    with pytest.raises(ValueError):
        wrong_moves(screen_row("a", 0, ["d1h8"], ["wrong"]))  # illegal marked wrong


def make_screen():
    rows = []
    for band in (0, 1):
        for i in range(5):
            st = ["wrong", "correct"] if i else ["illegal", "correct"]  # i == 0: no wrong move
            rows.append(screen_row(f"p{band}{i}", band, ["h2h3", "d1d8"], st))
    return rows


def test_draw_sample_per_band_eligibility_determinism_order():
    screen = make_screen()
    ids = {f"{r['PuzzleId']}:0" for r in screen}
    a = draw_sample(screen, ids, 2, 1, seed=0)
    assert [r["band"] for r in a].count(0) == 2 and [r["band"] for r in a].count(1) == 2
    assert all(r["wrong"] for r in a) and all(r["PuzzleId"][-1] != "0" for r in a)
    assert [r["PuzzleId"] for r in draw_sample(screen[::-1], ids, 2, 1, seed=0)] == [r["PuzzleId"] for r in a]
    seeds = {tuple(r["PuzzleId"] for r in draw_sample(screen, ids, 2, 1, seed=s)) for s in range(6)}
    assert len(seeds) > 1


def test_draw_sample_only_pool_positions_and_short_band_fails():
    screen = make_screen()
    ids = {"p01:0", "p02:0", "p11:0", "p12:0"}
    a = draw_sample(screen, ids, 2, 1, seed=0)
    assert {r["PuzzleId"] for r in a} == {"p01", "p02", "p11", "p12"}
    with pytest.raises(ValueError, match="only 2 eligible"):
        draw_sample(screen, ids, 3, 1, seed=0)


def test_build_input_rows_flags_draws_and_checks_anchor():
    r = dict(screen_row("s", 2, [], [], fen=STALE, target="g1g7"), wrong=["g1g2", "g1g6"])
    anchor = {"s:0": {"fen": STALE, "solution": "g1g7", "wp": 1.0, "w": 1000, "d": 0, "l": 0}}
    (row,) = build_input_rows([r], anchor)
    assert row["wrong_moves"] == ["g1g2"] and row["draw_moves"] == ["g1g6"] and row["wp_2m"] == 1.0
    with pytest.raises(ValueError, match="does not match"):
        build_input_rows([r], {"s:0": dict(anchor["s:0"], solution="g1g2")})


def test_save_or_verify_ids(tmp_path):
    p = tmp_path / "ids.txt"
    save_or_verify_ids(["a:0", "b:1"], p)
    save_or_verify_ids(["a:0", "b:1"], p)
    with pytest.raises(ValueError):
        save_or_verify_ids(["b:1", "a:0"], p)


def test_spearman():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 1, 1], [1, 2, 3]) is None
    assert spearman([1, 2, 2, 3], [1, 2, 3, 4]) == pytest.approx(0.9486833, rel=1e-6)  # ties averaged


def test_pairwise_ordering_counts():
    g = [[(1.0, 0.9), (0.0, 0.1), (0.0, 0.2), (-1.0, 0.1)]]
    c = pairwise_ordering(g)
    # pairs: (1,0)agree (1,0)agree (1,-1)agree (0,0)true_tie (0,-1)cand_tie (0,-1)agree
    assert c == {"pairs": 6, "true_tie": 1, "agree": 4, "disagree": 0, "cand_tie": 1, "agree_rate": 0.8}
    assert pairwise_ordering([[(0.5, -0.2), (0.4, 0.3)]])["disagree"] == 1


def test_error_stats_and_buckets():
    s = error_stats([(1.0, 0.9), (-1.0, -0.5), (0.0, 0.0)])
    assert s["n"] == 3 and s["mae"] == pytest.approx(0.2) and s["bias"] == pytest.approx((-0.1 + 0.5) / 3)
    assert s["max_abs"] == pytest.approx(0.5) and s["share_abs_gt_0.25"] == pytest.approx(1 / 3)
    assert s["same_bucket"] == pytest.approx(2 / 3)  # -0.5 is middle, -1.0 is loses
    assert (bucket(0.95), bucket(0.0), bucket(-0.9)) == ("keeps", "middle", "loses")
    assert error_stats([]) == {"n": 0}


def fake_rows():
    return [{"PuzzleId": "x", "ply": 0, "band": 0, "fen": FEN, "solution": "d1d8", "wp_2m": 0.99,
             "w_2m": 980, "d_2m": 20, "l_2m": 0, "wrong_moves": ["d1d7", "h2h3"], "draw_moves": []}]


def test_build_tasks_reference_first_then_candidates_descending():
    tasks = build_tasks(fake_rows(), {"nodes": 100, "hash_mb": 256}, [10, 50], 16)
    assert [(t["move"], t["nodes"]) for t in tasks[:3]] == [("d1d8", 100), ("d1d7", 100), ("h2h3", 100)]
    assert [t["nodes"] for t in tasks[3:]] == [50, 50, 10, 10]
    assert len({task_key(t) for t in tasks}) == len(tasks)


def test_analyze_on_fake_searches():
    rows = fake_rows()
    wp = {("d1d8", 100): 1.0, ("d1d7", 100): 0.0, ("h2h3", 100): 0.6,
          ("d1d7", 10): 0.1, ("h2h3", 10): 0.6}
    searches = {}
    for (m, n), v in wp.items():
        h = 256 if n == 100 else 16
        searches[f"x:0|{m}|{n}|{h}"] = {"wp": v, "w": int(v * 1000), "d": 0, "l": 1000 - int(v * 1000),
                                        "score_cp": 0, "score_mate": None, "nodes": n, "hash_mb": h, "sec": 0.01}
    res = analyze(rows, searches, {"nodes": 100, "hash_mb": 256}, [10], 16)
    assert res["counts"]["engine_wrong_moves"] == 2
    a = res["anchor_check"]["overall"]
    assert a["signed_mean"] == pytest.approx(-0.01) and a["n_identical_wdl"] == 0
    m = {r["move"]: r for r in res["moves"]}
    assert m["d1d7"]["true"] == -1.0 and m["d1d7"]["cand_10"] == pytest.approx(-0.8)
    assert m["h2h3"]["true"] == pytest.approx(0.2) and m["h2h3"]["err_10"] == pytest.approx(0.0)
    c = res["comparison"]["10"]["overall"]
    assert c["mae"] == pytest.approx(0.1) and c["ordering"]["agree"] == 1
    assert set(res["timing_local"]) == {"10n/16MB", "100n/256MB"}


# ---------- engine-backed (tiny node counts) ----------

needs_engine = pytest.mark.skipif(not default_binary_path().exists(), reason="Stockfish 19 not installed")
BASE = {"version": "19", "path": None, "threads": 1}


@needs_engine
def test_run_searches_workers_and_resume(tmp_path):
    from src.node_pilot import run_searches

    tasks = build_tasks(fake_rows(), {"nodes": 3000, "hash_mb": 32}, [500, 1000], 16)
    strip = lambda d: {k: {kk: vv for kk, vv in v.items() if kk != "sec"} for k, v in d.items()}  # noqa: E731
    settings = {"x": 1}
    a = run_searches(tasks, BASE, tmp_path / "a", 1, settings)
    b = run_searches(tasks, BASE, tmp_path / "b", 2, settings)
    assert strip(a) == strip(b)
    assert (tmp_path / "a" / "searches.jsonl").exists() and not (tmp_path / "a" / "searches.partial.jsonl").exists()

    c_dir = tmp_path / "c"
    c_dir.mkdir()
    first = json.loads((tmp_path / "a" / "searches.jsonl").read_text().splitlines()[0])
    (c_dir / "searches.partial.jsonl").write_text(json.dumps(first) + "\n")
    c = run_searches(tasks, BASE, c_dir, 1, settings)
    assert run_searches.last_n == len(tasks) - 1 and strip(c) == strip(a)

    d_dir = tmp_path / "d"
    d_dir.mkdir()
    (d_dir / "settings.json").write_text(json.dumps({"x": 2}))
    with pytest.raises(RuntimeError, match="different settings"):
        run_searches(tasks, BASE, d_dir, 1, settings)
