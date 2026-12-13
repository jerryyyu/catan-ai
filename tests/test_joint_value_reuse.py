# ruff: noqa: E402
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

torch = pytest.importorskip("torch")
from catan_ai.engine import Game
from catan_ai.unified_graph import GraphPolicyValue
from catan_ai.unified_graph_features import FEATURES, GLOBAL, PLAYER_START, EDGE_START, topology
from catan_ai.unified_history import HISTORY
from scripts.joint_value_reuse import menu_logits


@pytest.fixture
def menu():
    with torch.random.fork_rng():
        torch.manual_seed(172)
        model = GraphPolicyValue(topology(Game.new(list("abcd"), 172).board), width=32).eval()
        x = torch.randn(6, GLOBAL + 1, FEATURES)
        x[1:, :PLAYER_START] = x[0, :PLAYER_START].clone()
        x[2, EDGE_START, 0] += 1
        x[4, 0, 1] += 1
        h = torch.zeros(6, HISTORY, dtype=torch.long)
        h[1, -2:] = torch.tensor([2, 3])
        h[3] = 5
        return model, x, h


def test_reuse(menu, monkeypatch):
    model, x, h = menu
    sizes = []
    import scripts.joint_value_reuse as reuse

    original = reuse.attention

    def record(layer, tokens, *args):
        if layer is model.local[0]:
            sizes.append(tuple(tokens.shape[:2]))
        return original(layer, tokens, *args)

    monkeypatch.setattr(reuse, "attention", record)
    with torch.inference_mode():
        for idx in ([0, 1, 2, 3, 4, 5], [2], [4, 2, 0], [1, 3, 1]):
            expected = model.value(model.encode(x[idx], h[idx])[:, GLOBAL])
            actual = menu_logits(model, x[idx], h[idx])
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
            assert actual[:, 0].argmax() == expected[:, 0].argmax()
    assert sizes[0] == (3, PLAYER_START)


def test_guard(menu):
    model, x, h = menu
    with pytest.raises(ValueError, match="eval"):
        menu_logits(model.train(), x, h)
    model.eval()
    for i, j in [(0, GLOBAL), (GLOBAL, 0)]:
        model.local_mask[i, j] = False
        with pytest.raises(ValueError, match="connects"):
            menu_logits(model, x, h)
        model.local_mask[i, j] = True
