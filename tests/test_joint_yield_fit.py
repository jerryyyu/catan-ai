from pathlib import Path
import sys
import numpy as np
import pytest

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root / "src")]
torch = pytest.importorskip("torch")
from scripts import joint_yield_fit as m  # noqa: E402
from scripts.joint_cache import pack  # noqa: E402
from catan_ai.unified_graph_features import FEATURES, PHASES  # noqa: E402
from catan_ai.unified_history import HISTORY  # noqa: E402


class Archive(dict):
    read = dict.__getitem__


def sample(leak=False):
    rows = []
    for phase in ["actions", "roll", "actions"]:
        graph = np.zeros((m.GLOBAL + 1, FEATURES), dtype=np.float32)
        graph[-1, PHASES.index(phase)] = 1
        graph[m.PLAYER_START, 6] = 0.6
        graph[m.PLAYER_START, 17] = 0.2
        graph[m.PLAYER_START + 1, 8] = int(leak)
        history = [0] * HISTORY
        if phase == "roll":
            history[-1] = m.base.END
        rows.append((dict(graph=graph, history=history, actions=[]), dict(value=1)))
    return pack(rows)


def test_masked_and_terminal_handoffs_and_privacy(monkeypatch):
    monkeypatch.setitem(m.PLAN, "width", 3)
    model = m.base.JointModel(m.base.board_layout(), width=16).eval()
    archives = {"a": Archive({"1": sample(), "2": sample(True)})}
    (x, f, y, points, mask), counts = m.extract(model, archives, [("a", 1)], "cpu")
    assert counts == [2] and x.shape == (2, 16) and f.shape == (2, 44)
    assert mask.all() and y.tolist() == [1, 1] and points.tolist() == [7, 7]
    with pytest.raises(ValueError, match="private"):
        m.extract(model, archives, [("a", 2)], "cpu")


def test_initial_parity_shared_order_and_frozen_parent(monkeypatch):
    monkeypatch.setitem(m.PLAN, "batch", 3)
    model = torch.nn.Linear(8, 4).requires_grad_(False)
    x = torch.randn(11, 8)
    f = torch.zeros(11, 44)
    y = torch.arange(11) % 4
    initial = model(x)
    torch.testing.assert_close(m.Readout(model, True)(x, torch.randn_like(f)), initial)
    heads = m.fit(model, (x, f, y, None, None))
    assert torch.equal(heads["ordinary"](x, f), heads["production"](x, f))
    assert torch.equal(initial, model(x)) and not torch.equal(initial, heads["ordinary"](x, f))
    heads = m.fit(model, (x, torch.randn_like(f), y, None, None))
    assert heads["production"].extra.weight.abs().sum() > 0


def test_board_bootstrap_with_unequal_turn_counts_and_late_guard():
    y = torch.tensor([0, 0, 0, 0])
    points = torch.tensor([7, 6, 6, 6])
    z = torch.zeros(4, 4)
    better = z.clone()
    better[:, 0] = 3
    scores = dict(parent=z, ordinary=z, production=better)
    r = m.compare(scores, y, points, [1, 3])
    assert r["replicate"] and r["late_rows"] == 1
    assert r["interval"] == pytest.approx([r["relative_gain"]] * 2)
    better[0, 0] = -1
    r = m.compare(scores, y, points, [1, 3])
    assert r["relative_gain"] > 0 and r["interval"][0] < 0 and not r["replicate"]
    with pytest.raises(ValueError):
        m.compare(scores, y, points, [1, 2])
