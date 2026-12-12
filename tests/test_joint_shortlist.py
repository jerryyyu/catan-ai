from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts.joint_shortlist import shortlist, summarize  # noqa: E402


def test_shortlist_preserves_ties_and_order():
    assert shortlist([1, 1, 3, 2], 3) == [0, 2, 3]
    assert shortlist([1, 2], 4) == [0, 1]
    for scores in ([], [float('nan')], [float('inf')]):
        with pytest.raises(ValueError):
            shortlist(scores, 4)


def test_gate_requires_both_speed_and_agreement():
    cfg = dict(games=3, seed=1, bootstrap=100, max_p95_ms=2000)
    row = dict(full=1, hybrid=0, policy=0, chosen=0, shortlist=[0], ms=dict(full=8, hybrid=5))
    games = {s: [row]*8 for s in range(3)}
    assert summarize(games, cfg)['passed']
    row['ms']['hybrid'] = 9
    assert not summarize(games, cfg)['passed']
    row['ms']['hybrid'] = 4
    row['full'] = 0
    assert not summarize(games, cfg)['passed']
    with pytest.raises(ValueError):
        summarize({}, cfg)
