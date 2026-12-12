from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')
from scripts import joint_actor_ablation as a  # noqa: E402


def test_same_start_and_independent_gradients(monkeypatch):
    torch.manual_seed(71)
    base = torch.nn.Linear(4, 4).requires_grad_(False)
    x, f = torch.randn(80, 4), torch.randn(80, 19)
    z = a.actor(base(x))
    assert torch.allclose(z.sigmoid(), base(x).softmax(1)[:, 0])
    layers = a.heads(base, 19)
    out = a.outputs(layers, x, f, z)
    assert torch.equal(a.actor(out['four']), z)
    assert torch.equal(out['actor'], z) and torch.equal(out['residual'], z)
    monkeypatch.setitem(a.PLAN, 'epochs', 2)
    fit = a.fit(base, (x, f, None, torch.arange(80) % 4, None))
    pred = a.outputs(fit, x, f, z)
    assert all(not torch.equal(out[k], v) for k, v in pred.items())
    assert torch.equal(z, a.actor(base(x)))


def test_strategic_ignores_rival_private_fields():
    graph = np.zeros((1, a.GLOBAL+1, 35), dtype=np.float32)
    graph[:, a.PLAYER_START, 6] = .8
    features, points = a.strategic(graph)
    assert points.tolist() == [8]
    graph[:, a.PLAYER_START+1:a.GLOBAL, 8:18] = 1.
    assert np.array_equal(features, a.strategic(graph)[0])
    graph[:, a.PLAYER_START, 17] = .2
    assert a.strategic(graph)[0][0, 3] == pytest.approx(.9)


def test_game_bootstrap_and_public_nine(monkeypatch):
    monkeypatch.setitem(a.PLAN, 'draws', 500)
    points = np.array([9, 9, 3, 9, 9, 3])
    y = np.array([0., 0., 1.]*2)
    good = (y-.5)*4
    scores = dict(base=np.zeros(6), four=good, actor=good, residual=-good)
    r = a.report(y, scores, [3, 3], points, points == 3)
    assert r['passed'] == dict(four=True, actor=True, residual=False)
    assert r['replicated'] and r['panels']['nine']['metrics']['base']['bias_lower'] == .5
    assert r['panels']['nine']['n'] == 4 and r['panels']['nine']['games'] == 2
    with pytest.raises(ValueError):
        a.report(y, scores, [1, 1], points, points == 3)
