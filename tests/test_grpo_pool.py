import json
import sys
import types

import chess
import pandas as pd
import pytest
import yaml

from src.chess_utils import player_positions
from src.grpo_pool import (
    VLLMSampler,
    build_positions,
    format_summary,
    position_seed,
    resolve_split_ids,
    sample_positions,
    sampling_kwargs,
    score_positions,
    score_sample,
    select_candidates,
    summarize,
)

PUZZLE_A = ("4r1k1/3q1ppp/8/8/8/8/4QPPP/4R1K1 b - - 0 1", "d7d8 e2e8 d8e8 e1e8")  # 2 player moves
PUZZLE_C = ("6k1/6pp/8/8/8/8/5PPP/RR4K1 b - - 0 1", "g8h8 a1a8")  # 1 player move, mate
# Real Lichess puzzle 00008: 3 player moves.
PUZZLE_D = ("r6k/pp2r2p/4Rp1Q/3p4/8/1N1P2R1/PqP2bPP/7K b - - 0 24", "f2g3 e6e7 b2b1 b3c1 b1c1 h6c1")

CONFIG = yaml.safe_load(open("configs/grpo_pool.yaml"))
KEEP = CONFIG["keep"]


def _df(puzzles, bands=None):
    bands = bands or [i % 8 for i in range(len(puzzles))]
    return pd.DataFrame(
        [(f"p{i}", fen, moves, b, 1000 + 200 * b) for i, ((fen, moves), b) in enumerate(zip(puzzles, bands))],
        columns=["PuzzleId", "FEN", "Moves", "band", "Rating"],
    )


def _key(board):
    return " ".join(board.fen().split()[:4])


# --- config -----------------------------------------------------------------


def test_config_sampling_is_frozen_grpo_setting():
    s = CONFIG["sampling"]
    assert s == {
        "temperature": 1.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0,
        "presence_penalty": 0.0, "frequency_penalty": 0.0, "max_tokens": 16,
    }
    assert CONFIG["n_samples"] == 16
    assert KEEP == {"min_correct": 1, "max_correct": 15}


def test_sampling_kwargs_requires_every_param():
    s = dict(CONFIG["sampling"])
    assert sampling_kwargs(s, 16) == s | {"n": 16}
    del s["top_k"]
    with pytest.raises(ValueError, match="top_k"):
        sampling_kwargs(s, 16)


# --- candidates and positions -----------------------------------------------


def test_select_candidates_is_per_band_prefix():
    df = pd.DataFrame({"PuzzleId": [f"x{i}" for i in range(12)], "band": [0, 1, 0, 1, 0, 1, 0, 1, 2, 2, 2, 0]})
    sel = select_candidates(df, 2)
    assert sel["PuzzleId"].tolist() == ["x0", "x2", "x1", "x3", "x8", "x9"]
    with pytest.raises(ValueError, match="Band 2"):
        select_candidates(df, 4)


def test_resolve_split_ids_saves_then_verifies(tmp_path):
    path = tmp_path / "pilot.txt"
    assert resolve_split_ids(["a", "b"], path) == ["a", "b"]
    assert path.read_text().split() == ["a", "b"]
    assert resolve_split_ids(["a", "b"], path) == ["a", "b"]
    with pytest.raises(ValueError, match="differs"):
        resolve_split_ids(["a", "c"], path)


def test_one_position_per_player_move():
    pos, dropped = build_positions(_df([PUZZLE_A, PUZZLE_C, PUZZLE_D]), set())
    assert dropped == 0 and len(pos) == 2 + 1 + 3
    a = pos[pos.PuzzleId == "p0"]
    assert a["ply"].tolist() == [0, 1] and a["target"].tolist() == ["e2e8", "e1e8"]
    for fen, target in zip(pos["fen"], pos["target"]):
        assert chess.Board(fen).is_legal(chess.Move.from_uci(target))
    # setup move applied: the first position is FEN after d7d8, White to move
    assert chess.Board(a["fen"].iloc[0]).turn == chess.WHITE


def test_leakage_rule_drops_eval_positions():
    second = player_positions(*PUZZLE_A)[1][0]
    pos, dropped = build_positions(_df([PUZZLE_A, PUZZLE_C]), {_key(second)})
    assert dropped == 1 and len(pos) == 2
    assert _key(second) not in {" ".join(f.split()[:4]) for f in pos["fen"]}


def test_position_seed_stable_and_distinct():
    assert position_seed(0, "abc", 1) == position_seed(0, "abc", 1)
    assert 0 <= position_seed(0, "abc", 1) < 2**31
    seeds = {position_seed(s, p, k) for s in (0, 1) for p in ("abc", "abd") for k in (0, 1)}
    assert len(seeds) == 8


# --- scoring ----------------------------------------------------------------


def test_score_sample():
    board, sol = player_positions(*PUZZLE_C)[0]  # Ra8# (a1a8), Rb8# (b1b8) is also mate
    assert score_sample("a1a8", board, sol) == "correct"
    assert score_sample("  A1A8\n", board, sol) == "correct"
    assert score_sample("b1b8", board, sol) == "correct"  # alternative mate
    assert score_sample("g1f1", board, sol) == "wrong"
    assert score_sample("a1h8", board, sol) == "illegal"
    assert score_sample("e4e4", board, sol) == "illegal"  # same-square
    assert score_sample("Ra8#", board, sol) == "unparseable"
    assert score_sample("a1a8 a1a8", board, sol) == "unparseable"
    assert score_sample("", board, sol) == "unparseable"


def test_score_sample_king_takes_rook_castling():
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    assert score_sample("e1h1", board, chess.Move.from_uci("e1g1")) == "correct"


def test_score_positions_counts():
    pos, _ = build_positions(_df([PUZZLE_C]), set())
    scored = score_positions(pos, [["a1a8", "b1b8", "g1f1", "zz", "a1h8", "A1A8"]])
    r = scored.iloc[0]
    assert (r.n_correct, r.n_wrong, r.n_illegal, r.n_unparseable) == (3, 1, 1, 1)
    assert r.n_distinct == 5
    assert r.statuses == ["correct", "correct", "wrong", "unparseable", "illegal", "correct"]


# --- summary ----------------------------------------------------------------


def _scored(rows):
    """rows: (PuzzleId, ply, band, n_correct, n_illegal, n_unparseable)"""
    df = pd.DataFrame(rows, columns=["PuzzleId", "ply", "band", "n_correct", "n_illegal", "n_unparseable"])
    return df.assign(n_distinct=2, n_wrong=16 - df.n_correct - df.n_illegal - df.n_unparseable)


def test_summarize_buckets():
    scored = _scored([
        ("a", 0, 0, 0, 16, 0),   # never
        ("a", 1, 0, 5, 0, 0),    # mixed
        ("b", 0, 0, 16, 0, 0),   # always
        ("c", 0, 1, 15, 0, 1),   # mixed
        ("d", 0, 1, 1, 0, 0),    # mixed
    ])
    s = summarize(scored, 16, KEEP, full_per_band=5000)
    b0, b1, ov = s["by_band"][0], s["by_band"][1], s["overall"]
    assert (b0["puzzles"], b0["positions"], b0["never_solved"], b0["mixed"], b0["always_solved"]) == (2, 3, 1, 1, 1)
    assert b0["puzzles_with_mixed_position"] == 1
    assert b0["first_position"]["mixed"] == 0 and b0["first_position"]["positions"] == 2
    assert b0["illegal_rate"] == pytest.approx(16 / 48)
    assert b0["projected_mixed_positions_per_full_band"] == 2500.0
    assert (b1["mixed"], b1["mixed_frac"]) == (2, 1.0)
    assert ov["mixed"] == 3 and ov["positions"] == 5 and ov["puzzles"] == 4
    assert ov["n_correct_hist"][0] == 1 and ov["n_correct_hist"][16] == 1 and sum(ov["n_correct_hist"]) == 5
    assert ov["mean_pass_rate"] == pytest.approx((0 + 5 + 16 + 15 + 1) / 80)
    assert set(s["by_ply"]) == {0, 1}
    json.dumps(s)  # serializable
    assert "all" in format_summary(s)


# --- sampling plumbing --------------------------------------------------------


class FakeSampler:
    """Answers the solution for even seeds' first sample; records batches and seeds."""

    def __init__(self):
        self.seen = []

    def sample(self, batch, seeds):
        self.seen.append((len(batch), list(seeds)))
        return [[f"s{seed}"] * 2 for seed in seeds]


def test_sample_positions_uses_per_position_seeds_and_batches():
    pos, _ = build_positions(_df([PUZZLE_A, PUZZLE_C, PUZZLE_D]), set())
    fake = FakeSampler()
    out = sample_positions(pos, fake, seed=7, batch_size=4)
    assert [b for b, _ in fake.seen] == [4, 2]
    expected = [position_seed(7, p, k) for p, k in zip(pos.PuzzleId, pos.ply)]
    assert [s for _, seeds in fake.seen for s in seeds] == expected
    assert out == [[f"s{s}"] * 2 for s in expected]
    # order independence: a reversed subset gets the same seeds for the same positions
    fake2 = FakeSampler()
    sample_positions(pos.iloc[::-1].head(3), fake2, seed=7, batch_size=8)
    assert fake2.seen[0][1] == expected[::-1][:3]


def test_vllm_sampler_sets_every_param_per_request(monkeypatch):
    """Without vLLM installed: a fake vllm module records the SamplingParams kwargs."""
    created = []

    class FakeParams:
        def __init__(self, **kw):
            created.append(kw)

    class FakeOut:
        def __init__(self, n):
            self.outputs = [types.SimpleNamespace(text="e2e4") for _ in range(n)]

    class FakeLLM:
        def __init__(self, model, dtype, seed):
            self.args = (model, dtype, seed)

        def get_tokenizer(self):
            return types.SimpleNamespace(apply_chat_template=lambda m, tokenize, add_generation_prompt: str(m))

        def generate(self, prompts, params, use_tqdm):
            assert isinstance(params, list) and len(params) == len(prompts)
            return [FakeOut(16) for _ in prompts]

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=FakeLLM, SamplingParams=FakeParams))
    sampler = VLLMSampler("m", CONFIG["sampling"], 16, seed=0, dtype="float16")
    out = sampler.sample([[{"role": "user", "content": "x"}]] * 2, [11, 12])
    assert len(out) == 2 and all(len(o) == 16 for o in out)
    assert created == [CONFIG["sampling"] | {"n": 16, "seed": 11}, CONFIG["sampling"] | {"n": 16, "seed": 12}]
