import numpy as np
import pytest

torch = pytest.importorskip("torch")
from scripts import joint_mixed_cache as c  # noqa: E402


def test_verified_cache_and_role(tmp_path):
    path = tmp_path / "shard-00-dev.npz"
    jobs = [j for j in c.f.pilot.expected(0).values() if j["role"] == "dev"]
    a = dict(games=[[j["seed"], j["rotation"], 1] for j in jobs], x=np.ones((64, 2)))
    pin = c.save(path, a)
    pins = {"shard-00": dict(train=pin, dev=pin)}
    _, _, data = next(c.blocks(tmp_path, pins, "dev"))
    np.testing.assert_array_equal(data["x"], a["x"])
    path.rename(tmp_path / "shard-00-train.npz")
    with pytest.raises(ValueError, match="split"):
        next(c.blocks(tmp_path, pins, "train"))
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        next(c.blocks(tmp_path, pins, "dev"))


def test_driver_rotation_and_actor_label(monkeypatch):
    jobs = [dict(pattern="HGGG", seed=42, rotation=r) for r in range(4)]
    games = np.array([[42, r, 2] for r in range(4)])
    data = dict(
        x=np.zeros((8, 2), np.float32),
        t12s=np.array([0.75, 0.1] * 4),
        winner=np.array([0, 2] * 4),
        actor=np.array([(r + j) % 4 for r in range(4) for j in range(2)]),
    )
    monkeypatch.setattr(c, "blocks", lambda *a: [(jobs, games, data)])
    monkeypatch.setattr(c.f.panel, "DRAWS", 64)
    heads = {k: torch.nn.Linear(2, 4, bias=False) for k in c.f.panel.ARMS[:3]}
    report = c.evaluate(None, None, heads)
    assert report["all"]["boards"] == 1 and report["all"]["ends"] == 8
    h = report["driver_H"]["metrics"]
    assert h["t12s"]["actor_brier"] == 0.0625 and h["outcome"]["actor_brier"] == 0.5625
    assert report["driver_G"]["metrics"]["parent"]["actor_brier"] == 0.0625
    assert report["all"]["metrics"]["parent"]["four_seat_nll"] == pytest.approx(np.log(4))
    c.parity(report, report)
    with pytest.raises(ValueError, match="keys"):
        c.parity(report, {"all": report["all"]})
    with pytest.raises(AssertionError):
        c.parity(report["driver_G"], report["driver_H"])


def test_training_reproduces_saved_heads(monkeypatch):
    x = torch.randn(19, 3)
    y = torch.eye(4)[torch.arange(19) % 4]
    soft = 0.75 * y + 0.25 / 4
    head = torch.nn.Linear(3, 4)
    a, b = c.f.train(head, x, y, soft)
    heads = dict(parent=head, outcome=a, distilled=b)
    games = np.array([[42, 0, len(y)]])
    data = dict(x=x.numpy(), y=y.numpy(), soft=soft.numpy())
    monkeypatch.setattr(c, "blocks", lambda *a: [(None, games, data)])
    c.verify_training(None, None, games.tolist(), heads)
    data["x"] = -data["x"]
    with pytest.raises(AssertionError):
        c.verify_training(None, None, games.tolist(), heads)
