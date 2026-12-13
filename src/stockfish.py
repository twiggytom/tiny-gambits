"""Stockfish wrapper: pinned binary, node-limited search, engine-reported win probability.

Win probability of a move = the engine's own WDL (``UCI_ShowWDL``) expectation ``W + D/2``,
from the side to move, after a search restricted to that move (UCI ``searchmoves``) from the
position *before* the move. So the model's move and the solution move are scored from the same
root, the same side, with the same node budget.

Every search starts from a cleared hash (``ucinewgame``) on a bare FEN (no move history), with
``Threads=1`` and a fixed node limit, so a result depends only on (FEN, move, nodes): it is
deterministic and independent of the order of evaluations. Results are cached by (FEN, move).

Install the pinned release:   python -m src.stockfish --install
Bench signature (compare across Kaggle / Colab / local):
                              python -m src.stockfish --config configs/rewards.yaml --bench
"""

from __future__ import annotations

import argparse
import hashlib
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

import chess
import chess.engine

from src.data import load_config

VERSION = "19"
DEFAULT_DIR = Path.home() / ".cache" / "tiny-gambits" / "stockfish"
_RELEASE = f"https://github.com/official-stockfish/Stockfish/releases/download/sf_{VERSION}"

# Official sf_19 release assets (published 2026-09-05); sha256 from the GitHub release metadata.
# Kaggle and Colab both use the same linux-x86-64 asset.
RELEASES = {
    ("Linux", "x86_64"): (
        "stockfish-linux-x86-64-universal.tar.gz",
        "9defc0d4e55d49c65a6d042f3e571a39fcea499ade6dbe741b53b8c65e03611f",
    ),
    ("Linux", "aarch64"): (
        "stockfish-linux-arm64-universal.tar.gz",
        "fe26cfd1d9db4c8af3d21e24d9ff34cacb31c1f940085a7583da11796f2bac01",
    ),
    ("Darwin", "arm64"): (
        "stockfish-macos-universal.tar.gz",
        "a1f0e3bcc5a6927a11fe6fc8e54a779754645f3c2bae2cf13420fd1957adaa77",
    ),
    ("Darwin", "x86_64"): (
        "stockfish-macos-universal.tar.gz",
        "a1f0e3bcc5a6927a11fe6fc8e54a779754645f3c2bae2cf13420fd1957adaa77",
    ),
}


def _release_for_platform() -> tuple[str, str]:
    key = (platform.system(), platform.machine())
    if key not in RELEASES:
        raise RuntimeError(f"No pinned Stockfish {VERSION} release for platform {key}")
    return RELEASES[key]


def default_binary_path(dest: Path = DEFAULT_DIR) -> Path:
    asset, _ = _release_for_platform()
    return dest / "stockfish" / asset.removesuffix(".tar.gz")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def install_stockfish(dest: Path = DEFAULT_DIR) -> Path:
    """Download + verify (sha256) + unpack the pinned release for this platform. Idempotent."""
    asset, sha = _release_for_platform()
    binary = default_binary_path(dest)
    if binary.exists():
        return binary
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / asset
    if not archive.exists() or _sha256(archive) != sha:
        print(f"Downloading {_RELEASE}/{asset}", flush=True)
        tmp = archive.with_suffix(".part")
        with urllib.request.urlopen(f"{_RELEASE}/{asset}") as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        tmp.rename(archive)
    got = _sha256(archive)
    if got != sha:
        archive.unlink()
        raise RuntimeError(f"sha256 mismatch for {asset}: got {got}, expected {sha}")
    with tarfile.open(archive) as tar:
        tar.extractall(dest, filter="data")
    if not binary.exists():
        raise RuntimeError(f"Archive {asset} did not contain {binary}")
    binary.chmod(0o755)
    return binary


def resolve_binary(cfg: dict) -> Path:
    path = cfg.get("path")
    return Path(path) if path else default_binary_path()


PROFILES = ("solution", "pilot", "live")


def engine_settings(cfg: dict, profile: str, nodes: int | None = None, hash_mb: int | None = None) -> dict:
    """Flat evaluator settings from the ``stockfish:`` config block and one profile.

    ``solution`` (pre-computed solution wp), ``pilot`` (node-limit pilot; pass ``nodes``),
    ``live`` (GRPO model moves). ``nodes`` / ``hash_mb`` override the profile's values
    (the pilot has no single setting, so it always passes both).
    """
    if profile not in PROFILES:
        raise ValueError(f"Unknown Stockfish profile {profile!r}; expected one of {PROFILES}")
    prof = cfg[profile]
    return {
        "version": cfg["version"],
        "path": cfg.get("path"),
        "threads": cfg["threads"],
        "hash_mb": hash_mb if hash_mb is not None else prof.get("hash_mb"),
        "nodes": nodes if nodes is not None else prof.get("nodes"),
    }


class StockfishEvaluator:
    """Node-limited Stockfish returning engine-WDL win probabilities for a given move.

    ``cfg`` is the ``stockfish:`` block of ``configs/rewards.yaml``. Use as a context manager.
    """

    def __init__(self, cfg: dict):
        if cfg.get("nodes") is None:
            raise ValueError(
                "stockfish.nodes is not set (decided by the node-limit pilot); refusing to start"
            )
        self.nodes = int(cfg["nodes"])
        self.version = str(cfg["version"])
        self.threads = int(cfg["threads"])
        self.hash_mb = int(cfg["hash_mb"])
        self.binary = resolve_binary(cfg)
        if not self.binary.exists():
            raise FileNotFoundError(
                f"Stockfish binary not found at {self.binary}; run `python -m src.stockfish --install`"
            )
        self.engine = chess.engine.SimpleEngine.popen_uci(str(self.binary))
        try:
            name = self.engine.id.get("name", "")
            if name != f"Stockfish {self.version}":
                raise RuntimeError(f"Expected engine 'Stockfish {self.version}', got {name!r}")
            self.engine.configure(
                {"Threads": self.threads, "Hash": self.hash_mb, "UCI_ShowWDL": True}
            )
        except Exception:
            self.engine.quit()
            raise
        self.cache: dict[tuple[str, str], float] = {}
        self.hits = 0
        self.misses = 0

    def __enter__(self) -> "StockfishEvaluator":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self.engine.quit()

    def analyse_move(self, board: chess.Board, move: chess.Move) -> dict:
        """Search ``board`` restricted to ``move``; everything from the side to move's view.

        Returns ``wp`` (WDL expectation W + D/2), ``w``/``d``/``l`` (engine permille),
        ``score_cp`` / ``score_mate`` (one of them None), ``depth``, ``seldepth``, ``nodes``
        (actually searched) and ``pv`` (first 5 moves, UCI). ``move`` must be legal on ``board``.
        Does not mutate ``board``. Cached by (FEN, move).
        """
        if not board.is_legal(move):
            raise ValueError(f"Illegal move {move.uci()} for {board.fen()}")
        key = (board.fen(), move.uci())
        if key in self.cache:
            self.hits += 1
            return self.cache[key]
        self.misses += 1
        root = board.copy(stack=False)  # bare FEN, no move history
        info = self.engine.analyse(
            root,
            chess.engine.Limit(nodes=self.nodes),
            root_moves=[move],
            game=object(),  # a new game id -> python-chess sends ucinewgame (clears the hash)
        )
        pv = info.get("pv")
        if not pv or pv[0] != move:
            raise RuntimeError(f"Search ignored searchmoves: pv {pv} for move {move.uci()} on {key[0]}")
        if "wdl" not in info:
            raise RuntimeError(f"Engine did not report WDL for {key}")
        wdl = info["wdl"].pov(root.turn)
        score = info["score"].pov(root.turn)
        out = {
            "wp": float(wdl.expectation()),
            "w": int(wdl.wins),
            "d": int(wdl.draws),
            "l": int(wdl.losses),
            "score_cp": score.score(),
            "score_mate": score.mate(),
            "depth": info.get("depth"),
            "seldepth": info.get("seldepth"),
            "nodes": info.get("nodes"),
            "pv": [m.uci() for m in pv[:5]],
        }
        self.cache[key] = out
        return out

    def win_prob(self, board: chess.Board, move: chess.Move) -> float:
        """Engine WDL expectation (W + D/2) for the side to move on ``board`` if it plays ``move``."""
        return self.analyse_move(board, move)["wp"]

    def info(self) -> dict:
        """Settings to record in run_info.json."""
        return {
            "engine": self.engine.id.get("name"),
            "binary": str(self.binary),
            "binary_sha256": _sha256(self.binary),
            "nodes": self.nodes,
            "threads": self.threads,
            "hash_mb": self.hash_mb,
            "wdl": "engine UCI_ShowWDL, expectation W + D/2, side to move",
            "search": "root_moves=[move] from the pre-move position, ucinewgame before each search",
            "cache_hits": self.hits,
            "cache_misses": self.misses,
        }


def bench_signature(binary: Path) -> str:
    """Run ``stockfish bench`` (default settings) and return its 'Nodes searched' line."""
    out = subprocess.run(
        [str(binary), "bench"], capture_output=True, text=True, check=True
    )
    lines = [l for l in (out.stdout + out.stderr).splitlines() if "Nodes searched" in l]
    if not lines:
        raise RuntimeError("bench output had no 'Nodes searched' line")
    return lines[-1].split(":")[-1].strip()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Install / check the pinned Stockfish binary.")
    ap.add_argument("--config", default="configs/rewards.yaml")
    ap.add_argument("--install", action="store_true", help="Download + verify the pinned release")
    ap.add_argument("--bench", action="store_true", help="Print the engine's bench node signature")
    args = ap.parse_args(argv)
    if args.install:
        print(install_stockfish())
    if args.bench:
        binary = resolve_binary(load_config(args.config)["stockfish"])
        print(f"{binary}\nbench signature (nodes searched): {bench_signature(binary)}")
    if not (args.install or args.bench):
        ap.print_help(sys.stderr)


if __name__ == "__main__":
    main()
