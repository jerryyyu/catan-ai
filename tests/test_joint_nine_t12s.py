import os
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("torch")
from scripts import joint_nine_t12s as m  # noqa: E402


def test_compare_includes_masked_and_checks_alignment():
    entries = [("shard", 1), ("shard", 2)]
    games = {
        ("shard", 1): [[0, 0, 1, 1, 8, True, False, 0.2], [1, 1, 2, 0, 8, True, True, 0.4]],
        ("shard", 2): [[3, 2, 3, 2, 8, False, True, 0.6]],
    }
    prior = dict(
        y=np.array([True, False]),
        public=np.array([8, 8]),
        masked=np.array([True, False]),
        counts=np.array([1, 1]),
        scores=np.array([[0.0, 0.0], [1.0, -1.0]]),
    )
    result = m.compare(games, entries, prior)
    assert result["primary"]["brier"][0] == pytest.approx(0.36)
    assert result["primary"]["rows"] == 2 and "advance" not in result["descriptive"]
    for key in ("y", "masked", "public", "counts"):
        bad = prior[key].copy()
        bad[0] = 0
        with pytest.raises(ValueError):
            m.compare(games, entries, dict(prior, **{key: bad}))
    with pytest.raises(ValueError, match="probability"):
        games["shard", 2][0][7] = float("nan")
        m.compare(games, entries, prior)


@pytest.mark.skipif(not os.getenv("CATAN_NINE_FIXTURE"), reason="sealed fixture required")
def test_fast_match():
    from zipfile import ZipFile

    root = Path(os.environ["CATAN_NINE_FIXTURE"])
    bot = m.runtime()
    with ZipFile(root / "input/greedy-0/games.zip") as archive:
        game = next(r for r in m.end.continuation_games(root / "greedy", 0) if r["seed"] == 11600019)
        data = m.ref.unpack(archive.read(str(game["seed"])))
        expected = m.end.baseline(bot, game, data)
        actual = m.end.baseline(bot, game, data, fast=True)
        assert expected == actual
        rows = m.matched(data, actual)
        assert rows and any(r[6] for r in rows)
        print(len(rows), sum(r[6] for r in rows))
        actual[0]["points"] += 1
        with pytest.raises(ValueError, match="public"):
            m.matched(data, actual)
