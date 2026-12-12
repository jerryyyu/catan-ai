from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')
from scripts import joint_scale_value as v  # noqa: E402


def test_masked_end_turn_and_history():
    graph = np.zeros((4, v.GLOBAL+1, 9))
    for i, phase in enumerate(('actions', 'actions', 'roll', 'actions')):
        graph[i, -1, v.PHASES.index(phase)] = 1
    d = dict(graph=graph, history=np.array([[0], [0], [v.END], [0]]),
             offsets=np.arange(5), actions=np.array([[0, v.KINDS.index('end_turn')]]*4),
             labels=np.array([[-100, 0, -100]]*4))
    assert list(v.turn_rows(d)) == [1]
    d['labels'][1, 0] = 0
    assert list(v.turn_rows(d)) == [1]
    d['history'][2, 0] = 0
    with pytest.raises(ValueError):
        v.turn_rows(d)


def test_fit_and_compare(tmp_path):
    p = tmp_path/'x.pt'
    torch.save((torch.eye(4), torch.arange(4)), p)
    head = torch.nn.Linear(4, 4).requires_grad_(False)
    layer = v.train(head, [(p, v.sha256(p))])
    assert not torch.equal(layer.weight, head.weight)
    assert v.compare([[1, .2, 1, .19, .99]]*3)['passed']
    assert not v.compare([[1, .2, 1, .19, 1.01]]*3)['passed']


@pytest.mark.parametrize('policy', [-100, 0])
def test_terminal_handoff_has_no_roll_successor(policy):
    graph = np.zeros((1, v.GLOBAL+1, 9))
    graph[0, -1, v.PHASES.index('actions')] = 1
    d = dict(graph=graph, history=np.array([[0]]), offsets=np.array([0, 1]),
             actions=np.array([[0, v.KINDS.index('end_turn')]]),
             labels=np.array([[policy, 1, -100]]))
    assert list(v.turn_rows(d)) == [0]
    d['labels'][0, 1] = 0
    with pytest.raises(ValueError):
        v.turn_rows(d)
