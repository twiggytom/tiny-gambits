import pytest

from src.sf_timing import check_bench, sample_pairs, timing_pairs
from src.stockfish import default_binary_path

ROWS = [
    {"fen": "3r2k1/5ppp/8/8/8/8/5PPP/3Q2K1 w - - 0 1", "wrong_moves": ["h2h3", "d1d7"]},
    {"fen": "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", "wrong_moves": ["g1f1"]},
]


def test_check_bench():
    check_bench("2497913", "2497913")
    with pytest.raises(RuntimeError, match="!= Mac"):
        check_bench("2497914", "2497913")
    with pytest.raises(RuntimeError, match="No expected"):
        check_bench("2497913", None)


def test_timing_pairs_fixed_order_and_sampling():
    pairs = timing_pairs(ROWS)
    assert pairs == timing_pairs(ROWS[::-1]) and len(pairs) == 3
    s = sample_pairs(pairs, 2, seed=0, nodes=10_000)
    assert len(s) == 2 and s == sample_pairs(pairs, 2, seed=0, nodes=10_000)
    assert len(sample_pairs(pairs, 200, seed=0, nodes=10_000)) == 3


@pytest.mark.skipif(not default_binary_path().exists(), reason="Stockfish 19 not installed")
def test_time_candidate_runs():
    from src.sf_timing import time_candidate

    settings = {"version": "19", "path": None, "threads": 1, "hash_mb": 16, "nodes": 2000}
    r = time_candidate(settings, timing_pairs(ROWS), engines=2)
    assert r["n"] == 3 and r["engines"] == 2 and r["throughput_per_s"] > 0 and r["max_s"] >= r["p50_s"]
