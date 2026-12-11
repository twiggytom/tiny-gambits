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
    draw_pool,
    format_pool_summary,
    format_summary,
    pool_summary,
    position_id,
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


# --- pool draw ----------------------------------------------------------------


def _screen(n_per_band=(30, 30), seed=0):
    """Fake screen: band b has n_per_band[b] positions over puzzles of 3 plies, n_correct cycling 0..16."""
    rows, i = [], 0
    for band, count in enumerate(n_per_band):
        for j in range(count):
            rows.append({"PuzzleId": f"b{band}p{j // 3:03d}", "ply": j % 3, "band": band, "Rating": 1000 + 200 * band + j,
                         "fen": "x", "target": "e2e4", "n_correct": i % 17})
            i += 1
    return pd.DataFrame(rows)


def test_draw_pool_per_band_only_kept_and_unique():
    scored = _screen((40, 40))
    pool = draw_pool(scored, 10, KEEP, seed=0)
    assert pool.groupby("band").size().to_dict() == {0: 10, 1: 10}
    assert pool["n_correct"].between(1, 15).all()
    assert not pool.duplicated(["PuzzleId", "ply"]).any()
    assert list(pool["band"]) == sorted(pool["band"])  # ordered by band


def test_draw_pool_deterministic_and_order_independent():
    scored = _screen((40, 40))
    a = draw_pool(scored, 10, KEEP, seed=0)
    b = draw_pool(scored.sample(frac=1, random_state=123), 10, KEEP, seed=0)
    pd.testing.assert_frame_equal(a, b)
    c = draw_pool(scored, 10, KEEP, seed=1)
    assert list(zip(a.PuzzleId, a.ply)) != list(zip(c.PuzzleId, c.ply))


def test_draw_pool_raises_on_short_band():
    scored = _screen((40, 12))
    kept1 = int(scored[(scored.band == 1) & scored.n_correct.between(1, 15)].shape[0])
    with pytest.raises(ValueError, match="band"):
        draw_pool(scored, kept1 + 1, KEEP, seed=0)
    assert len(draw_pool(scored, kept1, KEEP, seed=0)) == 2 * kept1


def test_draw_pool_all_drawn_when_exact():
    scored = _screen((17, 17))  # n_correct 0..16 in band 0 -> exactly 15 kept
    pool = draw_pool(scored, 15, KEEP, seed=0)
    assert sorted(pool[pool.band == 0]["n_correct"]) == list(range(1, 16))


def test_pool_summary_and_position_id():
    pool = draw_pool(_screen((40, 40)), 10, KEEP, seed=0)
    s = pool_summary(pool, 16)
    assert s["overall"]["positions"] == 20 and s["by_band"][0]["positions"] == 10
    assert sum(s["by_band"][1]["by_ply"].values()) == 10
    assert sum(s["overall"]["n_correct_hist"]) == 20 and s["overall"]["n_correct_hist"][0] == 0
    assert s["by_band"][0]["rating"]["max"] < s["by_band"][1]["rating"]["min"]
    assert s["by_band"][0]["puzzles"] <= 10
    json.dumps(s)
    assert "all" in format_pool_summary(s)
    assert position_id("00008", 2) == "00008:2"


def test_draw_cli_writes_pool_and_split(tmp_path, monkeypatch):
    from src import grpo_pool_draw

    cfg = dict(CONFIG, results_dir=str(tmp_path / "res"), data_config=str(tmp_path / "data.yaml"),
               pool={"per_band": 10, "split_name": "grpo_pool"})
    (tmp_path / "data.yaml").write_text(yaml.safe_dump({"out_dir": str(tmp_path / "splits")}))
    (tmp_path / "splits").mkdir()
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    run = tmp_path / "res" / "scr"
    run.mkdir(parents=True)
    scored = _screen((40, 40)).assign(PuzzleId=lambda d: "0" + d.PuzzleId)  # leading zero must survive
    scored.to_json(run / "positions.jsonl", orient="records", lines=True)

    argv = ["--config", str(tmp_path / "cfg.yaml"), "--run-name", "scr", "--seed", "0"]
    grpo_pool_draw.main(argv)
    ids = (tmp_path / "splits" / "grpo_pool.txt").read_text().split()
    pool = pd.read_json(run / "pool.jsonl", lines=True, dtype={"PuzzleId": str})
    assert len(ids) == 20 and ids == [f"{p}:{k}" for p, k in zip(pool.PuzzleId, pool.ply)]
    assert all(i.startswith("0b") for i in ids)
    summary = json.loads((run / "pool_summary.json").read_text())
    assert summary["draw"]["per_band"] == 10 and summary["overall"]["positions"] == 20
    grpo_pool_draw.main(argv)  # re-run verifies the same id list
    with pytest.raises(ValueError, match="differs"):
        grpo_pool_draw.main(argv[:-1] + ["1"])  # a different seed is refused against the saved list
