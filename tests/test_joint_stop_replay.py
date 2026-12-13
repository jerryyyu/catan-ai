import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
torch = pytest.importorskip("torch")
from scripts import joint_stop_replay as r  # noqa: E402


def test_exact_join_before_targets():
    row = dict(
        seed=9, seat=1, turn=42, step=123, kind="road", plan=[{"type": "build_road", "edge": [2, 4]}], t12s=[0.1, 0.3]
    )
    game = dict(seed=9, turns=60, winner=1, rows=[row])
    expected = dict(game, rows=[dict(row, labels=[1.0, 0.0], outcome=[0.2, 0.1])])
    _, pairs = r.align(expected, (game, [(1, 2, 3, 4)]))
    assert pairs[0][-1].tolist() == [1.0, 0.0] and "labels" not in game["rows"][0]
    for k, v in [("seat", 2), ("plan", []), ("step", 125), ("t12s", [0.1, 0.31])]:
        with pytest.raises(ValueError):
            r.align(expected, (dict(game, rows=[dict(row, **{k: v})]), [(1, 2, 3, 4)]))
    with pytest.raises(ValueError):
        r.align(expected, (game, []))
    with pytest.raises(ValueError):
        r.align(expected, (dict(game, winner=2), [(1, 2, 3, 4)]))


def test_tied_and_missing():
    tie = [dict(outcome=[0.3, 0.3])]
    r.check_scores(tie, tie)
    for changed in ([], [dict(outcome=[0.3, 0.30000001])], [dict(outcome=[float("nan"), 0.3])]):
        with pytest.raises(ValueError):
            r.check_scores(tie, changed)


def test_changed_seal(tmp_path):
    (tmp_path / "DONE.json").write_text("{}")
    with pytest.raises(ValueError):
        r.reference(tmp_path)


@pytest.mark.skipif("STOP_REFERENCE" not in os.environ, reason="requires verified #405 and Cython")
def test_recovered_block():
    _, games = r.reference(Path(os.environ["STOP_REFERENCE"]))
    seeds = range(r.s.FIRST, r.s.FIRST + 32)
    with r.s.ProcessPoolExecutor(2, mp_context=r.s.multiprocessing.get_context("spawn")) as pool:
        batch = [r.align(games[k], result) for k, result in zip(seeds, pool.map(r.replay, seeds), strict=True)]
    expected = [row for k in seeds for row in games[k]["rows"]]
    r.check_scores(expected, r.s.score_batch(r.s.student(), batch))
    assert len(expected) > 0
