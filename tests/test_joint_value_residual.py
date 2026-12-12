from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts.joint_value_residual import (GLOBAL, KINDS, PLAYER_START, features, fit, probability,  # noqa: E402
                                          summarize, turns)


def test_actor_total_uses_own_cards_only():
    g = np.zeros((1, GLOBAL+1, 35))
    g[0, PLAYER_START:GLOBAL, 6] = [.7, .8, .5, .2]
    g[0, PLAYER_START, 17] = .4
    x = features(g, [1.])
    assert x[0, :5].tolist() == [1., 1., 4., 2., 1.]
    g[0, PLAYER_START+1:GLOBAL, 8:18] = 9
    np.testing.assert_array_equal(features(g, [1.]), x)


def test_end_turn_includes_forced_but_not_masked_multiple():
    actions = np.zeros((6, 16), int)
    actions[[0, 2, 3], 1] = KINDS.index('end_turn')
    d = dict(actions=actions, offsets=np.array([0, 1, 3, 5, 6]), labels=np.array([[-100], [1], [-100], [-100]]))
    assert turns(d).tolist() == [0, 1]


def test_fit_retains_log_odds_prior_and_finds_signal():
    x = np.array([[1., -1., 0.], [1., -1., 1.]]*100)
    np.testing.assert_allclose(fit(x, probability(x[:, 1]), 30), [0., 1., 0.], atol=1e-10)
    assert fit(x, x[:, 2], 30)[2] > 0


def test_gate_requires_late_gain_over_control():
    row = dict(points=7, winner=0, joint=.1, t12s=.4, calibrated=.5, corrected=.3, blend=.35)
    m = summarize({s: [row, dict(row, points=6, corrected=.95)] for s in range(5)}, dict(seed=7, bootstrap=50))
    assert m['all']['gain_ci'][0] > 0 and m['late']['gain_ci'][0] < 0 and not m['passed']
