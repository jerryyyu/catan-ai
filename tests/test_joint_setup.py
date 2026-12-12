from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts.joint_setup import check_cache, ranks, summarize  # noqa: E402


def test_first_legal_tie_break_and_bad_scores():
    assert ranks([2., 1., 2.], 2) == dict(best=0, rank=2)
    with pytest.raises(ValueError, match='nonfinite'):
        ranks([1., np.nan], 0)


def test_factual_cache_rejects_changed_history_or_outcome():
    before = dict(graph=[[1]], history=[0], actions=[[1], [2]])
    after = dict(graph=[[2]], history=[7])
    data = dict(offsets=[0, 2], labels=np.array([[1, 0, -100], [-100, 0, 0]]),
                graph=np.array([[[1]], [[2]]]), history=[[0], [7]], actions=[[1], [2]])
    check_cache(data, 0, before, after, 1, 1)
    with pytest.raises(ValueError, match='state'):
        check_cache(data, 0, before, dict(after, history=[9]), 1, 1)
    with pytest.raises(ValueError, match='decision'):
        check_cache(data, 0, before, after, 1, 0)


def test_game_pairing_and_two_part_gate():
    a = dict(p1=dict(rank=5, best=0), value=dict(rank=2, best=2), policy=dict(rank=1, best=1),
             p1_win=.5, value_win=.25, won=0)
    b = dict(a, policy=a['p1'])
    cfg = dict(seed=172, resamples=200)
    games = {i: [a]*4 + [b]*4 for i in range(2)}
    report = summarize(games, cfg)
    assert report['passed']
    assert report['first']['recall_gain_ci95'] == [1., 1.]
    assert report['second']['recall_gain_ci95'] == [0., 0.]
    assert report['all']['recall_gain_ci95'] == [.5, .5]
    assert report['all']['brier_gain_ci95'] == [.1875, .1875]
    assert not summarize({1: [dict(a, value_win=.75)]*8}, cfg)['passed']
