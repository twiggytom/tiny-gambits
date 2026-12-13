"""Engine tests: need the pinned Stockfish 19 binary (`python -m src.stockfish --install`).

The node count here (TEST_NODES) is only for tests, not the experiment's node limit.
"""

import chess
import pytest

from src.rewards import stockfish_reward
from src.data import load_config
from src.stockfish import StockfishEvaluator, default_binary_path, engine_settings

TEST_NODES = 20_000

pytestmark = pytest.mark.skipif(
    not default_binary_path().exists(), reason="Stockfish 19 not installed (python -m src.stockfish --install)"
)


def cfg(**kw):
    base = {"version": "19", "path": None, "threads": 1, "hash_mb": 16, "nodes": TEST_NODES}
    base.update(kw)
    return base


@pytest.fixture(scope="module")
def ev():
    with StockfishEvaluator(cfg()) as e:
        yield e


M = chess.Move.from_uci

# White to move, Ra8# available.
WHITE_MATE = "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"
# Black to move, Ra1# available (mirror).
BLACK_MATE = "r5k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1"
# White to move: Qxd8# (back rank) vs. Qd7?? Rxd7 (hangs the queen).
WIN_ROOK = "3r2k1/5ppp/8/8/8/8/5PPP/3Q2K1 w - - 0 1"
# Colour-swapped: black to move, Qxd1# vs. Qd2?? Rxd2.
BLACK_WIN_ROOK = "3q2k1/5ppp/8/8/8/8/5PPP/3R2K1 b - - 0 1"


def test_nodes_null_refuses_to_start():
    with pytest.raises(ValueError, match="nodes"):
        StockfishEvaluator(cfg(nodes=None))


def test_wrong_version_refuses_to_start():
    with pytest.raises(RuntimeError, match="Stockfish 18"):
        StockfishEvaluator(cfg(version="18"))


def test_mate_in_one_is_certain_win(ev):
    assert ev.win_prob(chess.Board(WHITE_MATE), M("a1a8")) == 1.0
    assert ev.win_prob(chess.Board(BLACK_MATE), M("a8a1")) == 1.0


def test_perspective_is_side_to_move(ev):
    # Black to move: wp is black's (the model's side), so the mate is high and the blunder low.
    b = chess.Board(BLACK_WIN_ROOK)
    assert ev.win_prob(b, M("d8d1")) > 0.95
    assert ev.win_prob(b, M("d8d2")) < 0.2


def test_blunder_scores_lower_than_winning_move(ev):
    b = chess.Board(WIN_ROOK)
    good = ev.win_prob(b, M("d1d8"))  # Qxd8#
    bad = ev.win_prob(b, M("d1d7"))  # Qd7?? Rxd7
    assert good > 0.95 and bad < 0.2


def test_root_moves_restricted_to_given_move(ev):
    # h3?? (allows Rxd1+) is evaluated as itself, not replaced by the engine's best (Qxd8#).
    b = chess.Board(WIN_ROOK)
    assert ev.win_prob(b, M("h2h3")) < 0.2


def test_cache_hit_and_no_board_mutation(ev):
    b = chess.Board(WIN_ROOK)
    fen = b.fen()
    ev.win_prob(b, M("h2h3"))
    hits = ev.hits
    ev.win_prob(b, M("h2h3"))
    assert ev.hits == hits + 1 and b.fen() == fen


def test_illegal_move_raises(ev):
    with pytest.raises(ValueError):
        ev.win_prob(chess.Board(WHITE_MATE), M("a1h8"))


def test_deterministic_and_order_independent():
    boards = [(WIN_ROOK, "h2h3"), (WIN_ROOK, "d1d5"), (WHITE_MATE, "g1f1"), (BLACK_MATE, "h7h6")]
    with StockfishEvaluator(cfg()) as a:
        first = [a.win_prob(chess.Board(f), M(m)) for f, m in boards]
    with StockfishEvaluator(cfg()) as b:
        second = [b.win_prob(chess.Board(f), M(m)) for f, m in reversed(boards)][::-1]
    assert first == second


RCFG = {"illegal_penalty": -1.0, "binary_correct": 1.0, "binary_incorrect": 0.0, "draw": 0.0}


def test_reward_end_to_end(ev):
    b = chess.Board(WIN_ROOK)
    wp_sol = ev.win_prob(b, M("d1d8"))
    assert wp_sol == 1.0
    assert stockfish_reward("d1d8", b, M("d1d8"), ev, wp_sol, RCFG)[0] == 1.0
    r, d = stockfish_reward("d1d7", b, M("d1d8"), ev, wp_sol, RCFG)  # Qd7?? hangs the queen
    assert d["case"] == "engine" and d["wp_solution"] == 1.0 and r < -0.5
    r, d = stockfish_reward("h2h4", b, M("d1d8"), ev, wp_sol, RCFG)  # allows Rxd1+
    assert d["case"] == "engine" and r < -0.5
    assert stockfish_reward("zzz", b, M("d1d8"), ev, wp_sol, RCFG)[0] == -1.0


def test_engine_handles_drawing_move_if_asked(ev):
    # The reward never sends a game-ending move to the engine, but the restricted root search
    # itself is well-defined there: Qg6 stalemate scores a draw (0.5).
    b = chess.Board("7k/5K2/8/8/8/8/8/6Q1 w - - 0 1")
    assert ev.win_prob(b, M("g1g6")) == pytest.approx(0.5)


def test_analyse_move_fields(ev):
    a = ev.analyse_move(chess.Board(WHITE_MATE), M("a1a8"))
    assert a["wp"] == 1.0 and (a["w"], a["d"], a["l"]) == (1000, 0, 0)
    assert a["score_mate"] == 1 and a["score_cp"] is None and a["pv"][0] == "a1a8"
    b = ev.analyse_move(chess.Board(WIN_ROOK), M("h2h3"))
    assert b["w"] + b["d"] + b["l"] == 1000 and b["wp"] == pytest.approx((b["w"] + b["d"] / 2) / 1000)
    assert b["depth"] > 0 and b["nodes"] >= TEST_NODES and len(b["pv"]) <= 5


def test_engine_settings_profiles():
    sf = load_config("configs/rewards.yaml")["stockfish"]
    s = engine_settings(sf, "solution")
    assert s == {"version": "19", "path": None, "threads": 1, "hash_mb": 256, "nodes": 2_000_000}
    assert engine_settings(sf, "live")["hash_mb"] == 16 and engine_settings(sf, "live")["nodes"] == 250_000
    assert engine_settings(sf, "pilot", nodes=5000, hash_mb=16) == dict(s, nodes=5000, hash_mb=16)
    with pytest.raises(ValueError):
        engine_settings(sf, "nope")


def test_deterministic_with_hash_256():
    pairs = [(WIN_ROOK, "h2h3"), (WIN_ROOK, "d1d5"), (BLACK_WIN_ROOK, "h7h6")]
    runs = []
    for order in (pairs, pairs[::-1]):
        with StockfishEvaluator(cfg(hash_mb=256)) as e:
            got = {(f, m): e.analyse_move(chess.Board(f), M(m)) for f, m in order}
        runs.append(got)
    assert runs[0] == runs[1]
