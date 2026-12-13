from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')
from scripts import joint_compact_policy as c, joint_query as q  # noqa: E402
from scripts.joint_model import JointModel, HEADS, joint_losses  # noqa: E402
from scripts.t13_policy_data import board_layout  # noqa: E402
from catan_ai.unified_graph_features import FEATURES, GLOBAL  # noqa: E402
from catan_ai.unified_history import HISTORY  # noqa: E402


@pytest.mark.parametrize('width', [0, 1, 257])
def test_packed_training_parity(width):
    torch.manual_seed(172)
    model = JointModel(board_layout(), width=16)
    graph = torch.randn(4, GLOBAL+1, FEATURES)
    history = torch.zeros(4, HISTORY, dtype=torch.long)
    history[1, -2:] = 1
    legal = torch.zeros(4, max(1, width), dtype=torch.bool)
    legal[0, :width] = True
    legal[2, 1:width:2] = True
    actions = torch.zeros(*legal.shape, 16, dtype=torch.long)
    actions[..., 0] = torch.randint(0, 8, legal.shape)
    actions[..., 5] = torch.randint(len(HEADS), legal.shape)
    actions[..., 6:] = torch.randint(3, (*legal.shape, 10))
    x = graph, history, actions, legal
    y = dict(value=torch.arange(4), placement_value=torch.tensor([2, -100, 1, -100]),
             policy=torch.tensor([0 if width else -100, -100, 1 if width>1 else -100, -100]),
             belief=torch.ones(4, 3, 5))
    original = q.forward(model, *x, q.query_indices(actions, legal))
    packed = c.forward(model, *c.prepare(x, 'cpu'))
    torch.testing.assert_close(original, packed, atol=3e-5, rtol=3e-5)
    assert torch.equal(original['policy'].argmax(1), packed['policy'].argmax(1))

    def gradients(out):
        loss = sum(joint_losses(out, y).values())
        return torch.autograd.grad(loss, tuple(model.parameters()), allow_unused=True)

    torch.testing.assert_close(gradients(original), gradients(packed), atol=1e-4, rtol=1e-4)


def test_illegal_slots_ignored_and_legal_node_checked():
    actions = torch.zeros(2, 2, 16, dtype=torch.long)
    actions[0, 0, 0] = GLOBAL+1
    legal = torch.tensor([[False, True], [True, False]])
    assert len(c.pack(actions, legal, 2).actions) == 2
    legal[0, 0] = True
    with pytest.raises(ValueError, match='node'):
        c.pack(actions, legal)


def test_paired_speed_gate():
    assert c.compare_speed([[12, 10]]*24)['passed']
    assert not c.compare_speed([[12, 10]]*22+[[10, 15]]*2)['passed']
    with pytest.raises(ValueError):
        c.compare_speed([[10, 9]]*23)


def test_cpu_parity_harness():
    import numpy as np
    model = JointModel(board_layout(), width=16)
    row = (np.zeros((GLOBAL+1, FEATURES), np.float32), np.zeros(HISTORY, np.int32),
           np.zeros((2, 16), np.int32), np.array([0, 1, -100]), np.ones((3, 5)))
    assert max(c.parity(model, [row]*3, 'cpu')) < 1e-4
