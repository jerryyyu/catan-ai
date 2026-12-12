from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts.joint_corpus_audit import eligible, reconcile  # noqa: E402


def test_exclude_fallback_without_replacing_it_from_holdout():
    games = [dict(seed=s, exported=True, native_fallbacks=int(s == 18), healthy=True,
                  truncated=False, crash=None, rejected=[0]*4, winner_position=2) for s in range(18, 21)]
    rows = eligible(games, 2)
    assert rows == [(19, 'greedy-seat-2')]
    assert reconcile({0: rows, 1: [(40, 'greedy-seat-1')]}, {0: rows}) == dict(
        train=0, dev=1, missing_shards=[1], missing_games=1)


@pytest.mark.parametrize('actual', [{1: [(19, 'a')]}, {0: [(19, 'b')]}, {0: [(19, 'a')]*2}, {0: []}])
def test_reject_drift_or_extra_shard(actual):
    with pytest.raises(ValueError):
        reconcile({0: [(19, 'a')]}, actual)
