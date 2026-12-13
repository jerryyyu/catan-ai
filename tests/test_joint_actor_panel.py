import os
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip("torch")
from scripts import joint_actor_panel as a  # noqa: E402


def test_chain_rule():
    z = torch.tensor([[0.5, 0.1, 0.25, 0.15]] * 4, dtype=torch.float64).log()
    x = a.losses(z, torch.arange(4))
    np.testing.assert_allclose(x[:, 0], np.log(2))
    np.testing.assert_allclose(x[:, 1], -np.log([1.0, 0.2, 0.5, 0.3]))
    np.testing.assert_allclose(x[:, 2], 0.5)
    assert np.isfinite(a.losses(z * 10000, torch.arange(4))).all()
    with pytest.raises(ValueError):
        a.losses(z, torch.arange(4) + 1)


def test_whole_game_and_conditional_denominators():
    ids = np.array([0, 0, 1, 1, 1])
    vp = np.array([7, 3, 8, 4, 2])
    wins = np.array([0, 1, 0, 0, 1])
    p = np.full(5, 0.5)
    rows = np.column_stack((np.full(5, np.log(2)), [1, 0, 2, 3, 0], p))
    other = rows.copy()
    other[ids == 0, 0] += 0.5
    result = a.summarize(ids, vp, wins, p, {"parent": rows, "other": other}, 2)
    r = result["all"]["models"]["other"]
    assert r["conditional"] == 2
    assert r["opponent"] == 1.2
    assert r["actor_vs_t12s"] == pytest.approx([0.2, 0, 0.5])
    assert result["late"]["models"]["other"]["actor_vs_parent"][0] == pytest.approx(0.25)
    with pytest.raises(ValueError):
        a.summarize(ids, vp, wins, p * 2, {"parent": rows}, 2)


@pytest.mark.skipif("ACTOR_FIXTURE" not in os.environ, reason="requires local #398 training receipt")
def test_replay_actor1059():
    root = Path(os.environ["ACTOR_FIXTURE"])
    torch.set_num_threads(1)
    pin = "c0c71fb241ba2c17db9a3c3e998ea53d3f6920da6c70a5e1a50551a907917432"
    base, snapshots = a.q.inputs(root / "order/runs/prefix/fit", root / "order/runs/arms", [pin], ("control",))
    stats, parity = a.evaluate(root / "valpanel/runs/reference", base, snapshots)
    print(parity)
    for phase, actor, opp, t12s in [
        ("all", 0.47985364, 0.70382272, 0.48771537),
        ("late", 0.52596913, 0.51994589, 0.51687999),
    ]:
        r = stats[phase]["models"]["control"]
        assert r["actor"] == pytest.approx(actor, abs=2e-6)
        assert r["opponent"] == pytest.approx(opp, abs=2e-6)
        assert stats[phase]["t12s"] == pytest.approx(t12s, abs=2e-6)


def test_calibration_includes_edges_and_decomposes_brier():
    r = a.calibration(np.array([0.0, 0.1, 0.9, 1.0]), np.array([0, 0, 1, 0]))
    assert r["count"] == [1, 1] + [0] * 7 + [2]
    assert r["ece"] == pytest.approx(0.25)
    assert r["bias"] == pytest.approx(0.25)
    assert r["brier"] == pytest.approx(r["centered_mse"] + r["bias"] ** 2)
    with pytest.raises(ValueError):
        a.calibration(np.array([np.nan]), np.array([1]))
