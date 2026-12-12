import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts.joint_confirm import GLOBAL, PLAYER_START, HEADS, KINDS, counts, decision, summarize  # noqa: E402


def test_confirm_public_points_and_distinct_partners():
    actions = np.zeros((3, 16), dtype=int)
    actions[:, 0] = [GLOBAL, PLAYER_START+3, PLAYER_START+1]
    actions[:, 1] = KINDS.index('settle')
    actions[:, 5] = HEADS.index('confirmation')
    graph = np.zeros((GLOBAL+1, 20))
    graph[actions[1:, 0], 6] = [.5, .3]
    logits = np.array([2., 1., 0.])
    row = decision(actions, 1, graph, logits)
    assert row['points'] == [5, 3]
    assert counts(row).tolist() == [1, 0, 0, 1, 0, 1, 0, .5]
    actions[1, 0] = PLAYER_START
    with pytest.raises(ValueError):
        decision(actions, 1, graph, logits)


def test_ties_and_cancellation_are_scored_separately():
    single = dict(points=[3], logits=[0, 1], target=1)
    tied = dict(points=[3, 3], logits=[1, 3, 2], target=1)
    cancel = dict(points=[3, 4], logits=[3, 2, 1], target=0)
    games = {str(i): [single, tied, cancel] for i in range(100)}
    m = summarize(games)
    assert m['single']['lowest'] == 1
    assert m['multi']['lowest'] == .25
    assert m['multi']['correct_cancel_rate'] == .5
    assert m['partner']['gain_ci95'] == [.25, .25]
    assert m['raw']['gain_ci95'] == [.75, .75]
    assert m['raw']['passed']
    assert not summarize({'0': games['0']})['raw']['passed']
