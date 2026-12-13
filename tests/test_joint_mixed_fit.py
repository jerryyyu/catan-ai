from pathlib import Path
import sys
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
torch = pytest.importorskip("torch")
from scripts import joint_mixed_fit as fit  # noqa: E402


def test_training():
    g = torch.Generator().manual_seed(2)
    x = torch.randn(1031, 6, generator=g)
    y = torch.nn.functional.one_hot(torch.arange(len(x)) % 4, 4).float()
    q = 0.75 * y + 0.25 / 4
    layer = torch.nn.Linear(6, 4).requires_grad_(False)
    saved = layer.weight.clone()
    control, other = fit.train(layer, x, y, y)
    outcome, mixed = fit.train(layer, x, y, q)
    assert torch.equal(layer.weight, saved)
    assert torch.equal(control.weight, other.weight) and torch.equal(control.weight, outcome.weight)
    assert not torch.equal(outcome.weight, mixed.weight)
    assert not torch.equal(outcome.weight, saved)
    with pytest.raises(ValueError, match="lost outcome"):
        fit.train(layer, x, y, y.roll(1, 1))
    with pytest.raises(ValueError, match="invalid target"):
        fit.train(layer, x, y, q * 2)


def test_gate():
    stats = {
        k: dict(ci95=[0.0001, 0.001], delta=0.0005)
        for k in ("parent_brier", "outcome_brier", "t12s_brier", "parent_nll", "outcome_nll")
    }
    report = dict(panels=dict(all=dict(distilled_gain=stats)))
    assert all(fit.decision(report).values())
    stats["t12s_brier"]["ci95"][0] = 0.0
    assert fit.decision(report) == dict(advance=True, beats_t12s_actor_brier=False)
    for key, field, v in (
        ("parent_brier", "delta", 0.00049),
        ("outcome_brier", "ci95", [0.0, 1.0]),
        ("parent_nll", "delta", -0.001),
    ):
        old = stats[key][field]
        stats[key][field] = v
        assert not fit.decision(report)["advance"]
        stats[key][field] = old


@pytest.mark.skipif(not Path("runs/full-fixture").is_dir(), reason="local Full500 checkpoint")
def test_parent():
    model = fit.parent(Path("runs/full-fixture"))
    assert not model.training and all(not p.requires_grad for p in model.parameters())
    record = fit.t.pinned(Path("runs/mix0210.json"), "ca17824e61fe1f03d614eb595e9dab8ccec3cc9319c3b08156529707351f81d2")
    steps = fit.t.command(record, 11608192, 3, "HGHG")["ends"]
    graph, history = fit.student.inputs(steps)
    x = fit.student.frozen_features(model, graph, history)
    assert x.shape == (63, model.value.in_features)
    repeated = fit.student.frozen_features(model, graph.repeat(9, axis=0), history.repeat(9, axis=0))
    torch.testing.assert_close(x, repeated[::9], rtol=1e-5, atol=1e-5)
    bot = fit.ref.planner()
    rows, error = fit.ref.score(bot, steps)
    assert len(rows) == len(x) and error <= fit.ref.TOL
