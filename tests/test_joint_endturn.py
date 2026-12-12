from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')
from scripts.joint_endturn import compare_event, predict, summarize  # noqa: E402
from catan_ai.unified_graph_features import GLOBAL  # noqa: E402


def test_parity_checks_masked_rows_and_history():
    data = dict(graph=np.ones((1, 1, 1)), history=np.array([[1, 3]]), labels=np.array([[-100, 0]]))
    inputs = dict(graph=[[1]], history=[1, 3])
    compare_event(data, 0, inputs, -100)
    with pytest.raises(ValueError):
        compare_event(data, 0, dict(inputs, history=[3, 1]), -100)
    with pytest.raises(ValueError):
        compare_event(data, 0, inputs, 0)


def test_actor_probability_and_relative_label_are_distinct():
    class Stub:
        def encode(self, graph, history):
            return graph

        def value(self, tokens):
            return tokens

    probs = torch.tensor([[.1, .2, .3, .4], [.4, .1, .2, .3]])
    data = dict(graph=probs.log()[:, None, :].expand(2, GLOBAL + 1, 4).numpy(),
                history=np.zeros((2, 1)))
    rows = predict(Stub(), data, [dict(index=1, winner=3), dict(index=0, winner=0)])
    assert rows[0]['joint'] == pytest.approx(.4)
    assert rows[0]['nll4'] == pytest.approx(-np.log(.3))
    assert rows[1]['joint'] == pytest.approx(.1)
    assert rows[1]['nll4'] == pytest.approx(-np.log(.1))


def test_bootstrap_keeps_games_intact_and_weights_every_turn():
    cfg = dict(seed=172, bootstrap_samples=2000)
    better = dict(joint=1., t12s=.5, winner=0, nll4=0.)
    worse = dict(joint=.5, t12s=0., winner=1, nll4=1.)
    report = summarize({1: [better]*9, 2: [worse]}, cfg)
    assert report['n'] == 10
    assert report['joint_brier'] == .025
    assert report['t12s_brier'] == .225
    assert report['gain_ci95'] == [-.25, .25]
    assert not report['passed']
    assert summarize({1: [better], 2: [better]}, cfg)['passed']
    with pytest.raises(ValueError):
        summarize({1: []}, cfg)
