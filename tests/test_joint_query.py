from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')

from scripts.joint_query import GLOBAL, PLAYER_START, forward, query_indices  # noqa: E402
from scripts.joint_model import JointModel  # noqa: E402
from scripts.t13_policy_data import board_layout  # noqa: E402
from catan_ai.unified_graph_features import FEATURES  # noqa: E402
from catan_ai.unified_history import HISTORY  # noqa: E402


@pytest.mark.parametrize('train', [True, False])
def test_query_outputs_and_gradients(train):
    torch.manual_seed(172212)
    model = JointModel(board_layout(), width=16).train(train)
    graph = torch.randn(3, GLOBAL+1, FEATURES)
    history = torch.zeros(3, HISTORY, dtype=torch.long)
    history[1, -3:] = torch.tensor([32, 9, 7])
    history[2] = 99
    actions = torch.zeros(3, 6, 16, dtype=torch.long)
    actions[0, :, 0] = torch.tensor([0, 22, 22, 77, PLAYER_START+2, GLOBAL])
    actions[1, :, 0] = 9
    mask = torch.arange(6)[None, :] < torch.tensor([6, 2, 0])[:, None]
    idx = query_indices(actions, mask)
    assert idx.shape == (3, 8)
    assert set(idx[2].tolist()) == set(range(PLAYER_START, GLOBAL+2))
    inputs = (graph, history, actions, mask)
    with torch.set_grad_enabled(train):
        old = model(*inputs)
        new = forward(model, *inputs, idx)
        for key in old:
            torch.testing.assert_close(old[key], new[key], atol=2e-6, rtol=2e-5)
        if train:
            def gradients(out):
                loss = sum(t.square().mean() for k, t in out.items() if k != 'policy')
                return torch.autograd.grad(loss + out['policy'][mask].square().mean(),
                                           list(model.parameters()), allow_unused=True)
            for a, b in zip(gradients(old), gradients(new), strict=True):
                torch.testing.assert_close(a, b, atol=3e-6, rtol=3e-5)
