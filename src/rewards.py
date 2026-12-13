"""GRPO rewards (frozen 2026-12-12, docs/PLAN.md → Rewards). ``cfg`` = the ``reward:`` block of
``configs/rewards.yaml``.

Binary (discrete, sparse):
    illegal / unparseable -> -1;  solution move or any checkmating move -> 1;  any other legal move -> 0.

Binary 0/1 (discrete, sparse, no format penalty; added 2026-12-13): identical to Binary except
    illegal / unparseable -> 0 (``binary01_illegal``), so every output that isn't correct scores 0.

Stockfish (continuous, dense), checked in this order:
    1. illegal / unparseable                -> -1
    2. the solution move                    -> 1    (no search)
    3. a checkmating move                   -> 1    (no search)
    4. a move that ends the game in a draw  -> 0    (no search): stalemate, insufficient material,
       75-move rule. Repetition can't be seen: positions are bare FENs without history.
    5. otherwise  r = 1 + 2 * min(0, wp(model move) - wp(solution move))   in [-1, 1]

``wp`` is the engine's WDL expectation (W + D/2) for the model's side after a search restricted to
that move from the puzzle position (``src.stockfish.StockfishEvaluator.win_prob``).
``wp(solution move)`` is pre-computed (2M nodes, ``src/solution_wp.py``) and passed in; only the
model's move is searched live (the ``live`` profile's node limit). Decided 2026-12-12.
Steps 2–4 never start the engine: a finished game has nothing to search.
"""

from __future__ import annotations

import chess

from src.chess_utils import MoveStatus, check_move, is_correct_move


def dense_reward_from_wp(wp_model: float, wp_solution: float) -> float:
    return 1.0 + 2.0 * min(0.0, wp_model - wp_solution)


def game_end_after(board: chess.Board, move: chess.Move) -> chess.Termination | None:
    """How the game ends right after the (legal) ``move``, or None. Does not mutate ``board``."""
    after = board.copy(stack=False)
    after.push(move)
    outcome = after.outcome(claim_draw=False)
    return outcome.termination if outcome is not None else None


def _details(status: MoveStatus, move: chess.Move | None) -> dict:
    return {
        "status": status.value,
        "move": move.uci() if move is not None else None,
        "case": None,  # illegal | solution | checkmate | draw | engine | incorrect
        "termination": None,
        "wp_model": None,
        "wp_solution": None,
        "diff": None,
    }


def binary_reward(
    text: str, board: chess.Board, solution_move: chess.Move, cfg: dict
) -> tuple[float, dict]:
    """Discrete reward for the model output ``text`` on ``board`` (the position the model saw)."""
    status, move = check_move(text, board)
    d = _details(status, move)
    if status is not MoveStatus.LEGAL:
        d["case"] = "illegal"
        return float(cfg["illegal_penalty"]), d
    if is_correct_move(board, move, solution_move):
        d["case"] = "solution" if move == solution_move else "checkmate"
        return float(cfg["binary_correct"]), d
    d["case"] = "incorrect"
    return float(cfg["binary_incorrect"]), d


def binary01_reward(
    text: str, board: chess.Board, solution_move: chess.Move, cfg: dict
) -> tuple[float, dict]:
    """``binary_reward`` with illegal / unparseable outputs scored ``binary01_illegal`` (0) instead of
    ``illegal_penalty``; every other case is ``binary_reward`` unchanged."""
    r, d = binary_reward(text, board, solution_move, cfg)
    if d["case"] == "illegal":
        r = float(cfg["binary01_illegal"])
    return r, d


def stockfish_reward(
    text: str,
    board: chess.Board,
    solution_move: chess.Move,
    evaluator,
    wp_solution: float,
    cfg: dict,
) -> tuple[float, dict]:
    """Continuous reward for the model output ``text`` on ``board`` (the position the model saw).

    ``evaluator`` needs ``win_prob(board, move) -> float``; it is only called in step 5, and only
    for the model's move. ``wp_solution`` is the pre-computed wp of ``solution_move``.
    """
    status, move = check_move(text, board)
    d = _details(status, move)
    if status is not MoveStatus.LEGAL:
        d["case"] = "illegal"
        return float(cfg["illegal_penalty"]), d
    if move == solution_move:
        d.update(case="solution", diff=0.0)
        return 1.0, d
    end = game_end_after(board, move)
    if end is not None:
        d["termination"] = end.name.lower()
        if end is chess.Termination.CHECKMATE:
            d["case"] = "checkmate"
            return 1.0, d
        d["case"] = "draw"
        return float(cfg["draw"]), d
    if not 0.0 <= wp_solution <= 1.0:
        raise ValueError(f"wp_solution must be in [0, 1], got {wp_solution}")
    wp_m = evaluator.win_prob(board, move)
    d.update(case="engine", wp_model=wp_m, wp_solution=wp_solution, diff=wp_m - wp_solution)
    return dense_reward_from_wp(wp_m, wp_solution), d
