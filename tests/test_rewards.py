import chess
import pytest

from src.chess_utils import player_positions
from src.data import load_config
from src.rewards import binary01_reward, binary_reward, dense_reward_from_wp, game_end_after, stockfish_reward

CFG = {"illegal_penalty": -1.0, "binary01_illegal": 0.0, "binary_correct": 1.0, "binary_incorrect": 0.0, "draw": 0.0}
M = chess.Move.from_uci

# White to move: Ra8# (solution) and Rb8# (alternative mate); Kf1 / h3 are quiet.
TWO_MATES = "6k1/5ppp/8/8/8/8/5PPP/RR4K1 w - - 0 1"
SOLUTION = M("a1a8")
# White to move: Qg7# (solution, defended by Kf7) vs. Qg6 stalemate.
STALEMATE = "7k/5K2/8/8/8/8/8/6Q1 w - - 0 1"
# White to move: Nxd4 leaves K+N vs K (insufficient material).
INSUFFICIENT = "7k/8/8/8/3r4/8/2N5/6K1 w - - 0 1"
# Halfmove clock 149: any quiet non-pawn move triggers the 75-move rule.
SEVENTYFIVE = "7k/8/8/8/8/8/8/R5K1 w - - 149 120"


class FakeEvaluator:
    """Returns preset win probabilities per move uci; records every call."""

    def __init__(self, wps=None):
        self.wps = wps or {}
        self.calls: list[str] = []

    def win_prob(self, board, move):
        self.calls.append(move.uci())
        return self.wps[move.uci()]


def dense(text, wps=None, fen=TWO_MATES, solution=SOLUTION, board=None):
    """``wps`` maps uci -> wp; the solution's entry is the pre-computed wp_solution (default 1.0)."""
    wps = dict(wps or {})
    wp_solution = wps.pop(solution.uci(), 1.0)
    ev = FakeEvaluator(wps)
    r, d = stockfish_reward(text, board or chess.Board(fen), solution, ev, wp_solution, CFG)
    return r, d, ev


def binary(text, fen=TWO_MATES, solution=SOLUTION, board=None):
    return binary_reward(text, board or chess.Board(fen), solution, CFG)


def test_config_file_values():
    cfg = load_config("configs/rewards.yaml")["reward"]
    assert cfg == CFG
    sf = load_config("configs/rewards.yaml")["stockfish"]
    assert sf["live"]["nodes"] == 250_000  # frozen 2026-12-12 from the node-limit pilot
    assert sf["solution"]["nodes"] == 2_000_000 and sf["solution"]["hash_mb"] == 256
    assert sf["live"]["hash_mb"] == 16 and sf["pilot"]["reference"] == {"nodes": 10_000_000, "hash_mb": 256} and sf["pilot"]["candidate_hash_mb"] == 16 and sf["threads"] == 1


# ---------- shared: illegal / unparseable ----------

@pytest.mark.parametrize("text", ["", "Ra8#", "hello", "a1", "a1a9"])
def test_unparseable_is_penalty_under_both(text):
    r, d, ev = dense(text)
    assert r == -1.0 and d["status"] == "unparseable" and d["case"] == "illegal" and ev.calls == []
    r, d = binary(text)
    assert r == -1.0 and d["status"] == "unparseable"


@pytest.mark.parametrize("text", ["a1b2", "a1h8", "e4e4", "g1g3"])
def test_illegal_is_penalty_under_both(text):
    r, d, ev = dense(text)
    assert r == -1.0 and d["status"] == "illegal" and ev.calls == []
    r, d = binary(text)
    assert r == -1.0 and d["status"] == "illegal"


# ---------- binary ----------

def test_binary_solution_is_one():
    r, d = binary("a1a8")
    assert r == 1.0 and d["case"] == "solution"


def test_binary_alternative_mate_is_one():
    r, d = binary("b1b8")
    assert r == 1.0 and d["case"] == "checkmate"


def test_binary_other_legal_move_is_zero():
    for text in ["g1f1", "h2h3", "b1b7"]:
        r, d = binary(text)
        assert r == 0.0 and d["case"] == "incorrect"


def test_binary_stalemate_is_zero():
    assert binary("g1g6", STALEMATE, M("g1g7"))[0] == 0.0


# ---------- binary 0/1 (no format penalty) ----------

@pytest.mark.parametrize("text", ["", "Ra8#", "hello", "a1", "a1a9", "a1b2", "a1h8", "e4e4", "g1g3"])
def test_binary01_illegal_and_unparseable_score_zero(text):
    r, d = binary01_reward(text, chess.Board(TWO_MATES), SOLUTION, CFG)
    assert r == 0.0 and d["case"] == "illegal"
    assert d == binary(text)[1]  # same details as the binary reward, only the value differs


@pytest.mark.parametrize("text,fen,sol", [("a1a8", TWO_MATES, SOLUTION), ("b1b8", TWO_MATES, SOLUTION),
                                          ("g1f1", TWO_MATES, SOLUTION), ("h2h3", TWO_MATES, SOLUTION),
                                          ("g1g6", STALEMATE, M("g1g7")), ("g1g7", STALEMATE, M("g1g7"))])
def test_binary01_equals_binary_on_legal_moves(text, fen, sol):
    assert binary01_reward(text, chess.Board(fen), sol, CFG) == binary_reward(text, chess.Board(fen), sol, CFG)


def test_binary01_values_come_from_config():
    cfg = dict(CFG, binary01_illegal=0.25)
    assert binary01_reward("zz", chess.Board(TWO_MATES), SOLUTION, cfg)[0] == 0.25


# ---------- stockfish (dense): no-engine cases ----------

def test_dense_solution_is_one_without_engine():
    r, d, ev = dense("a1a8")
    assert r == 1.0 and d["case"] == "solution" and d["diff"] == 0.0 and ev.calls == []


def test_dense_alternative_mate_is_one_without_engine():
    r, d, ev = dense("b1b8")
    assert r == 1.0 and d["case"] == "checkmate" and d["termination"] == "checkmate" and ev.calls == []


def test_dense_stalemate_is_zero_without_engine():
    r, d, ev = dense("g1g6", fen=STALEMATE, solution=M("g1g7"))
    assert r == 0.0 and d["case"] == "draw" and d["termination"] == "stalemate" and ev.calls == []


def test_dense_insufficient_material_is_zero_without_engine():
    r, d, ev = dense("c2d4", fen=INSUFFICIENT, solution=M("g1f2"))
    assert r == 0.0 and d["termination"] == "insufficient_material" and ev.calls == []


def test_dense_seventyfive_move_rule_is_zero_without_engine():
    r, d, ev = dense("a1a2", fen=SEVENTYFIVE, solution=M("a1a8"))
    assert r == 0.0 and d["termination"] == "seventyfive_moves" and ev.calls == []


def test_game_end_after_does_not_mutate():
    b = chess.Board(STALEMATE)
    fen = b.fen()
    assert game_end_after(b, M("g1g6")) is chess.Termination.STALEMATE
    assert game_end_after(b, M("g1g2")) is None
    assert b.fen() == fen


# ---------- stockfish (dense): engine cases ----------

def test_dense_worse_move_formula():
    r, d, ev = dense("g1f1", {"g1f1": 0.70, "a1a8": 0.95})
    assert r == pytest.approx(0.5) and d["case"] == "engine"
    assert d["wp_model"] == 0.70 and d["wp_solution"] == 0.95 and d["diff"] == pytest.approx(-0.25)
    assert ev.calls == ["g1f1"]  # only the model's move is searched


def test_dense_better_than_solution_is_clipped_to_one():
    assert dense("g1f1", {"g1f1": 0.99, "a1a8": 0.60})[0] == 1.0


def test_dense_equal_wp_is_one():
    assert dense("g1f1", {"g1f1": 1.0, "a1a8": 1.0})[0] == 1.0


def test_dense_won_to_lost_is_minus_one():
    assert dense("g1f1", {"g1f1": 0.0, "a1a8": 1.0})[0] == -1.0


def test_dense_quiet_move_in_stalemate_position_uses_engine():
    r, d, ev = dense("g1g2", {"g1g2": 0.9, "g1g7": 1.0}, fen=STALEMATE, solution=M("g1g7"))
    assert r == pytest.approx(0.8) and ev.calls == ["g1g2"]


@pytest.mark.parametrize("wm", [0.0, 0.1, 0.5, 0.9, 1.0])
@pytest.mark.parametrize("ws", [0.0, 0.3, 0.5, 1.0])
def test_range(wm, ws):
    assert -1.0 <= dense_reward_from_wp(wm, ws) <= 1.0


def test_whitespace_follows_check_move():
    assert dense(" a1a8\n")[0] == 1.0 and binary(" a1a8\n")[0] == 1.0


def test_uses_position_after_setup_move():
    # Lichess format: FEN before the opponent's setup move. After d7d8 White plays e2e8.
    fen, moves = "4r1k1/3q1ppp/8/8/8/8/4QPPP/4R1K1 b - - 0 1", "d7d8 e2e8 d8e8 e1e8"
    board, sol = player_positions(fen, moves)[0]
    assert sol == M("e2e8")
    assert dense("e2e8", board=board, solution=sol)[0] == 1.0
    assert binary("e2e8", board=board, solution=sol)[0] == 1.0
    assert dense("d7d8", board=board, solution=sol)[0] == -1.0  # the setup move itself
    assert binary("e2e4", board=board, solution=sol)[0] == 0.0
    r, _, ev = dense("e2e4", {"e2e4": 0.5, "e2e8": 0.9}, board=board, solution=sol)
    assert r == pytest.approx(0.2) and ev.calls == ["e2e4"]


def test_dense_wp_solution_out_of_range_raises():
    with pytest.raises(ValueError):
        dense("g1f1", {"g1f1": 0.5, "a1a8": 1.5})
