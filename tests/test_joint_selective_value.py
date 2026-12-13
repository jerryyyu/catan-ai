from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')
from scripts import joint_selective_value as s  # noqa: E402
from scripts.joint_fit import JointModel, board_layout  # noqa: E402
from catan_ai.unified_graph_features import GLOBAL, FEATURES  # noqa: E402
from catan_ai.unified_history import HISTORY  # noqa: E402


def test_cached_fit_matches_reinserted_critic_and_preserves_parent(monkeypatch):
    torch.manual_seed(172)
    model = JointModel(board_layout(), width=16).eval().requires_grad_(False)
    original = deepcopy(model.state_dict())
    g = torch.randn(7, GLOBAL+1, FEATURES)
    h = torch.zeros(7, HISTORY, dtype=torch.long)
    h[2:, -3:] = 2
    before, final = s.tokens(model, g, h)
    tail = s.Tail(model.global_attention)
    torch.testing.assert_close(tail(before), final)
    assert not model.global_attention.norm1._forward_hooks
    monkeypatch.setitem(s.PLAN, 'batch', 4)
    monkeypatch.setitem(s.PLAN, 'epochs', 2)
    arms, stats = s.fit(tail, model.value, before, torch.arange(7) % 4)
    assert [r['steps'] for r in stats] == [2, 2]
    assert not torch.equal(arms.tail.linear1.weight, tail.linear1.weight)
    assert all(torch.equal(v, original[k]) for k, v in model.state_dict().items())
    clone = deepcopy(model)
    for k in ('linear1', 'linear2', 'norm2'):
        getattr(clone.global_attention, k).load_state_dict(getattr(arms.tail, k).state_dict())
    clone.value.load_state_dict(arms.tuned.state_dict())
    torch.testing.assert_close(clone.value(clone.encode(g, h)[:, GLOBAL]), arms.tuned(arms.tail(before)))
    assert not torch.equal(arms.linear(final), arms.tuned(arms.tail(before)))


def test_total_late_gate_can_veto_overall_gain(monkeypatch):
    monkeypatch.setitem(s.ref.PLAN, 'draws', 1000)
    labels = np.zeros(200, int)
    public = np.tile([9, 6, 3, 3], 50)
    total = np.tile([9, 9, 3, 3], 50)
    scores = dict(linear=np.zeros(200), tuned=np.full(200, 3.))
    args = (labels, scores, [4]*50, public, total, public == 3)
    assert s.report(*args)['advance']
    scores['tuned'][public == 6] = -3.
    result = s.report(*args)
    panels = result['panels']
    assert panels['all']['metrics']['tuned']['gain_lower'] > 0
    assert panels['public7']['gain'] > 0 > panels['total7']['gain']
    assert not result['advance']


def test_extract_partial_batch_and_private_boundary(monkeypatch):
    model = JointModel(board_layout(), width=16).eval().requires_grad_(False)
    tail = s.Tail(model.global_attention)
    graph = np.zeros((3, GLOBAL+1, FEATURES), np.float32)
    graph[:, GLOBAL-4, 6] = [.6, .8, .9]
    graph[:, GLOBAL-4, 17] = [.2, .2, 0.]
    game = dict(graph=graph, history=np.zeros((3, HISTORY), int), labels=np.array([[-1, 2], [0, 0], [0, 1]]))
    monkeypatch.setattr(s.ref, 'unpack', lambda raw: game)
    monkeypatch.setattr(s.ref, 'turn_rows', lambda data: np.arange(3))
    monkeypatch.setitem(s.PLAN, 'encoder_batch', 2)
    from unittest.mock import Mock
    args = (model, tail, {'a': Mock()}, [('a', 1)])
    (x, y, public, total, masked), counts, peak = s.extract(*args)
    assert counts == [3] and x.shape == (3, 16) and peak < .001
    assert y.tolist() == [2, 0, 1] and masked.tolist() == [True, False, False]
    assert public.tolist() == [6, 8, 9] and total.tolist() == [7, 9, 9]
    graph[1, GLOBAL-2, 17] = .2
    with pytest.raises(ValueError, match='private'):
        s.extract(*args)
