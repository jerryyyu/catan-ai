from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')
from scripts import joint_order_panel as panel  # noqa: E402

order = panel.order
arm = order.UNIFORM


@pytest.mark.parametrize('count', [0, 1, 3, 9])
def test_uniform_gradients(count):
    rng = torch.Generator().manual_seed(99)
    out = {k: torch.randn(12, 4, generator=rng, requires_grad=True) for k in order.weights(arm)}
    targets = {k: torch.zeros(12, dtype=torch.long) for k in out}
    targets['belief'] = torch.ones(12, 4)
    targets['placement_value'][count:] = -100
    w = order.weights(arm)
    assert w == order.weights('aux_control')
    loss = order.weighted_loss(out, targets, w, uniform=True)
    parts = panel.d.joint_losses(out, targets)
    expected = sum(w[k]*parts[k] for k in ('policy', 'value', 'belief'))
    expected += .5 * torch.nn.functional.cross_entropy(
        out['placement_value'], targets['placement_value'], reduction='sum') * 93012 / 262558
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(torch.autograd.grad(loss, tuple(out.values())),
                               torch.autograd.grad(expected, tuple(out.values())))
    assert order.weighted_loss(out, targets, w).item() == sum(w[k]*v for k, v in parts.items()).item()


def test_sealed_coverage():
    with pytest.raises(ValueError, match='CPU control'):
        order.run(None, None, arm, 'mps')
    audit = dict(arm=arm, weights=order.weights(arm), steps=100000, config=panel.d.CONFIG,
                 window=64, revision=dict(head=panel.UNIFORM_HEAD, dirty=False), parent=panel.d.PARENT,
                 backend='cython', device='cpu', threads=1, rows=12800000,
                 prefix_sha256=order.PREFIX, order_sha256=order.PREFIX, declaration=7677401724,
                 placement_targets=262558, placement_batches=93012)
    panel.validate(arm, audit, audit)
    for delta in [dict(placement_targets=262559), dict(placement_batches=93011), dict(device='mps'),
                  dict(order_sha256=panel.MIXED), dict(revision=dict(head=panel.AUX_HEAD, dirty=False))]:
        with pytest.raises(ValueError, match='invalid training'):
            panel.validate(arm, dict(audit, **delta), dict(audit, **delta))


@pytest.mark.parametrize('ref', ['parent', 'aux_control'])
def test_both_retention_guards(ref):
    games = {i: {'parent': [10, 1, 12], 'aux_control': [10, 1, 13], arm: [10, 1, 11]} for i in range(12)}
    r = panel.compare(games, uniform=True)
    assert r['arms'][arm]['passed']
    metrics = {k: dict(policy=1., route_placement=1.) for k in games[0]}
    metrics[ref]['route_placement'] = .98
    panel.policy_check(r, metrics)
    assert not r['arms'][arm]['passed']
    with pytest.raises(ValueError, match='one panel'):
        panel.compare(games, rate=True, uniform=True)
