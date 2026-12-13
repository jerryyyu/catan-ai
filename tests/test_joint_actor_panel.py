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


def test_paired_deltas_preserve_game_clusters_and_opponent_cancellation():
    ids = np.array([0, 0, 1, 1, 1])
    vp = np.array([7, 3, 8, 4, 2])
    p = np.full(5, .5)
    base = np.column_stack((np.ones(5), np.ones(5), p))
    trial = base.copy()
    trial[ids == 0, :2] += [.5, -.5]
    refs = dict(parent=base, aux_control=base, cpu_shuffle=base, slow_encoder=base, slow_shuffle=trial)
    result = a.summarize(ids, vp, np.zeros(5), p, refs, 2)
    for ref in ("aux_control", "cpu_shuffle", "slow_encoder"):
        paired = result["all"]["models"]["slow_shuffle"]["paired_loss_delta"][ref]
        assert paired["actor"] == pytest.approx([.2, 0, .5])
        assert paired["opponent"] == pytest.approx([-.2, -.5, 0])
        assert paired["four_seat"] == pytest.approx([0, 0, 0])
        assert result["late"]["models"]["slow_shuffle"]["paired_loss_delta"][ref]["actor"][0] == .25


@pytest.mark.parametrize("arm", ["cpu_shuffle", "slow_shuffle", "uniform_placement", "slow_input"])
def test_new_pilot_receipts(arm):
    q = a.q
    audit = dict(arm=arm, weights=q.order.weights("aux_control"), steps=100000, config=q.d.CONFIG,
                 window=64, parent=q.d.PARENT, backend="cython", device="cpu", threads=1,
                 rows=12800000, prefix_sha256=q.order.PREFIX, order_sha256=q.order.PREFIX)
    if arm == "slow_input":
        head = "2d66ed925826f3d6b24908cf2495f41b1b33ebec"
        audit.update(declaration=7677630992, input_modules=["project", "kind"], input_lr=2e-6, other_lr=2e-5)
        invalid = dict(input_modules=["project"])
    elif arm == "uniform_placement":
        head = "b03f8cee4cd1577730abb8138f3acaf31958bd0b"
        audit.update(declaration=7677401724, placement_targets=262558, placement_batches=93012)
        invalid = dict(placement_batches=93011)
    else:
        head = "0b807cd1c06c9d2bf733c3ae07a69ca1ab0d8c19"
        if arm == "slow_shuffle":
            audit.update(q.order.RATE)
        audit.update(window=4096, order_sha256=q.MIXED, declaration=7676549864)
        invalid = dict(encoder_lr=2e-5)
    audit.update(revision=dict(head=head, dirty=False))
    q.validate(arm, dict(audit, elapsed=1, checkpoint="abc"), audit)
    for change in (invalid, dict(device="mps"), dict(declaration=0), dict(window=128),
                   dict(revision=dict(head=q.AUX_HEAD, dirty=False)), dict(order_sha256="bad")):
        bad = audit | change
        for external, embedded in [(audit, bad), (bad, audit), (bad, bad)]:
            with pytest.raises(ValueError, match="invalid training receipt"):
                q.validate(arm, external, embedded)
