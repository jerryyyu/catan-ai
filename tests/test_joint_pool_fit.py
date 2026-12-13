from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip("torch")
from scripts import joint_pool_fit as m  # noqa: E402
from test_joint_yield_fit import Archive, sample  # noqa: E402


def test_masked_pooled_features_and_hidden_boundary(monkeypatch):
    monkeypatch.setitem(m.prior.PLAN, "width", 3)
    model = m.prior.base.JointModel(m.prior.base.board_layout(), width=16).eval()
    z = {"a": Archive({"1": sample(), "2": sample(True)})}
    data, counts = m.prior.extract(model, z, [("a", 1)], "cpu", pool=m.pool)
    x, extra, y, points, masked = data
    assert counts == [2] and x.shape == (2, 16) and extra.shape == (2, 112)
    assert masked.all() and y.tolist() == [1, 1] and points.tolist() == [7, 7]
    with pytest.raises(ValueError, match="private"):
        m.prior.extract(model, z, [("a", 2)], "cpu", pool=m.pool)


def test_same_start_and_root_blind_to_board():
    torch.manual_seed(100)
    x, extra = torch.randn(32, 8), torch.randn(32, 56)
    parent = torch.nn.Linear(8, 4).requires_grad_(False)
    initial = parent(x)
    assert torch.equal(initial, m.Residual(parent)(x, extra))
    heads = m.fit(parent, (x, extra, torch.arange(32) % 4, None, None))
    assert torch.equal(initial, parent(x))
    restored = m.make_heads(parent)
    restored.load_state_dict(heads.state_dict())
    for k in ("root", "ordinary", "pooled"):
        assert torch.equal(restored[k](x, extra), heads[k](x, extra))
        assert not torch.equal(initial, heads[k](x, extra))
        assert torch.equal(heads[k](x, extra), heads[k](x, -extra)) == (k != "pooled")


def test_token_attribution_requires_improvement_over_nonlinear():
    z = torch.zeros(7, 4)
    y, points = torch.zeros(7, dtype=torch.long), torch.arange(7) + 2
    strong = z.clone()
    strong[:, 0] = 2
    s = dict(parent=z, ordinary=z, root=strong, pooled=strong)
    r = m.compare(s, y, points, [2, 5])
    assert r["replicate"] and not r["token_gain_supported"]
    s["root"] = z
    assert m.compare(s, y, points, [2, 5])["token_gain_supported"]
    s["pooled"] = z
    assert not m.compare(s, y, points, [2, 5])["replicate"]
