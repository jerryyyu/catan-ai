from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts import joint_order_panel as panel  # noqa: E402


def scores(n, losses):
    return {k: [n, n*.16, n*v] for k, v in zip(panel.NAMES, losses, strict=True)}


def test_paired_turn_weighting_and_reproduction():
    games = {i: scores(10, [1.2, 1.21, 1.19, 1.204]) for i in range(20)}
    games[20] = scores(200, [1.0, 1.01, .99, 1.004])
    result = panel.compare(games)
    assert result['nll']['parent'] == pytest.approx(1.1)
    assert result['arms']['shuffle']['lower'] == pytest.approx(.02)
    assert result['arms']['shuffle']['passed']
    assert not result['arms']['light']['passed']
    for row in games.values():
        row['control'] = row['parent']
    result = panel.compare(games)
    assert not result['reproduced']
    assert not result['arms']['shuffle']['passed']


def test_uncertain_gain_and_mismatched_games():
    games = {0: scores(10, [1, 1.01, .95, .9]), 1: scores(10, [1, 1.01, 1.03, .9])}
    r = panel.compare(games)['arms']['shuffle']
    assert r['gain'] > 0 and r['lower'] < 0 and not r['passed']
    games[0]['light'][0] = 9
    with pytest.raises(ValueError, match='invalid paired'):
        panel.compare(games)


def test_bind_order_and_weights():
    order = panel.order
    audit = dict(arm='shuffle', weights=order.weights('shuffle'), steps=100000, config=panel.d.CONFIG,
                 window=4096, revision=dict(head=panel.HEAD, dirty=False), parent=panel.d.PARENT,
                 backend='cython', device='mps', threads=1, rows=12800000,
                 prefix_sha256=order.PREFIX, order_sha256=panel.MIXED)
    panel.validate('shuffle', dict(audit, elapsed=33), audit)
    for bad in [dict(audit, order_sha256=order.PREFIX), dict(audit, weights=order.weights('light')),
                dict(audit, prefix_sha256=panel.MIXED), dict(audit, rows=12799999)]:
        with pytest.raises(ValueError, match='invalid training'):
            panel.validate('shuffle', bad, bad)


def test_placement_only_panel():
    games = {i: {'parent': [10, 1, 12], 'control': [10, 1, 13], 'placement': [10, 1, 11]}
             for i in range(12)}
    r = panel.compare(games, placement=True)
    assert list(r['arms']) == ['placement']
    assert r['arms']['placement']['passed']
    games[0]['placement'][2] = 100
    assert not panel.compare(games, placement=True)['arms']['placement']['passed']
    audit = dict(arm='placement', weights=panel.order.weights('placement'), steps=100000,
                 config=panel.d.CONFIG, window=64, revision=dict(head=panel.PLACEMENT_HEAD, dirty=False),
                 parent=panel.d.PARENT, backend='cython', device='mps', threads=1, rows=12800000,
                 prefix_sha256=panel.order.PREFIX, order_sha256=panel.order.PREFIX)
    panel.validate('placement', audit, audit)
    for bad in [dict(audit, revision=dict(head=panel.HEAD, dirty=False)),
                dict(audit, weights=panel.order.weights('light'))]:
        with pytest.raises(ValueError, match='invalid training'):
            panel.validate('placement', bad, bad)


def test_auxiliary_cpu_receipts_and_policy_guard():
    names = ('parent', *panel.order.AUX)
    games = {i: {k: [10, 1, 13 if k == 'aux_control' else 12] for k in names} for i in range(8)}
    result = panel.compare(games, auxiliary=True)
    assert panel.AUX_PLAN['one_sided_alpha'] == pytest.approx(.05/3)
    assert all(r['passed'] for r in result['arms'].values())
    metrics = {k: dict(policy=1., route_placement=1.) for k in names}
    metrics['no_placement']['route_placement'] = 1.02
    metrics['no_aux']['policy'] = 1.02
    panel.policy_check(result, metrics)
    assert [k for k, r in result['arms'].items() if r['passed']] == ['no_belief']
    audit = dict(arm='no_aux', weights=panel.order.weights('no_aux'), steps=100000,
                 config=panel.d.CONFIG, window=64, revision=dict(head=panel.AUX_HEAD, dirty=False),
                 parent=panel.d.PARENT, backend='cython', device='cpu', threads=1, rows=12800000,
                 prefix_sha256=panel.order.PREFIX, order_sha256=panel.order.PREFIX,
                 frozen=['placement_value', 'belief'], declaration=7673108786)
    panel.validate('no_aux', audit, audit)
    for bad in [dict(audit, frozen=[]), dict(audit, device='mps'), dict(audit, declaration=0)]:
        with pytest.raises(ValueError):
            panel.validate('no_aux', bad, bad)


def test_handoff_panel_uses_cpu_control_only():
    games = {i: {'parent': [10, 1, 12], 'aux_control': [10, 1, 13], 'handoff': [10, 1, 12]}
             for i in range(8)}
    result = panel.compare(games, handoff=True)
    assert result['arms']['handoff']['passed']
    panel.policy_check(result, {n: dict(policy=1.02 if n == 'handoff' else 1., route_placement=1.)
                                for n in games[0]})
    assert not result['arms']['handoff']['passed']
    with pytest.raises(ValueError):
        panel.compare(games, auxiliary=True, handoff=True)
    audit = dict(arm='handoff', weights=panel.order.weights('handoff'), steps=100000,
                 config=panel.d.CONFIG, window=64, revision=dict(head=panel.HANDOFF_HEAD, dirty=False),
                 parent=panel.d.PARENT, backend='cython', device='cpu', threads=1, rows=12800000,
                 prefix_sha256=panel.order.PREFIX, order_sha256=panel.order.PREFIX,
                 declaration=7673439491, value_scope='pre_end_turn', handoffs=20, masked_handoffs=5)
    panel.validate('handoff', audit, audit)
    for bad in [dict(audit, masked_handoffs=0), dict(audit, device='mps'), dict(audit, declaration=0)]:
        with pytest.raises(ValueError):
            panel.validate('handoff', bad, bad)


def test_rate_panel_parent_and_control_guards():
    games = {i: {'parent': [10, 1, 12], 'aux_control': [10, 1, 13], 'slow_encoder': [10, 1, 12]}
             for i in range(8)}
    for ref in ('parent', 'aux_control'):
        for key in ('route_placement', 'policy'):
            result = panel.compare(games, rate=True)
            assert result['arms']['slow_encoder']['passed']
            metrics = {k: dict(policy=1., route_placement=1.) for k in games[0]}
            metrics[ref][key] = .98
            panel.policy_check(result, metrics)
            v = result['arms']['slow_encoder']
            assert not v['passed']
            assert v['parent_ok'] == (ref != 'parent')
            assert v['policy_ok'] == (ref != 'aux_control')
    with pytest.raises(ValueError):
        panel.compare(games, handoff=True, rate=True)
    audit = dict(arm='slow_encoder', weights=panel.order.weights('aux_control'), steps=100000,
                 config=panel.d.CONFIG, window=64, revision=dict(head=panel.RATE_HEAD, dirty=False),
                 parent=panel.d.PARENT, backend='cython', device='cpu', threads=1, rows=12800000,
                 prefix_sha256=panel.order.PREFIX, order_sha256=panel.order.PREFIX, **panel.order.RATE)
    panel.validate('slow_encoder', audit, audit)
    for bad in [dict(audit, encoder_lr=2e-5), dict(audit, readout_lr=2e-6),
                dict(audit, encoder_modules=[]), dict(audit, device='mps')]:
        with pytest.raises(ValueError):
            panel.validate('slow_encoder', bad, bad)


def test_rate_road_loss_ignores_masked_and_non_setup():
    import torch
    graph = torch.zeros(3, panel.d.GLOBAL+1, 16)
    graph[:2, panel.d.GLOBAL, panel.d.SETUP[1]] = 1
    pred = {'policy': torch.zeros(3, 2)}
    targets = {'policy': torch.tensor([1, -100, 0])}
    loss, n = panel.road_loss(pred, targets, graph)
    assert n == 1 and loss.item() == pytest.approx(.69314718)
    graph.zero_()
    loss, n = panel.road_loss(pred, targets, graph)
    assert n == loss == 0


@pytest.mark.parametrize('arm', panel.order.CPU_SHUFFLE)
def test_cpu_mixing_identity(arm):
    audit = dict(arm=arm, weights=panel.order.weights('aux_control'), steps=100000,
                 config=panel.d.CONFIG, window=4096, revision=dict(head=panel.ORDER_RATE_HEAD, dirty=False),
                 parent=panel.d.PARENT, backend='cython', device='cpu', threads=1, rows=12800000,
                 prefix_sha256=panel.order.PREFIX, order_sha256=panel.order.MIXED)
    if arm == 'slow_shuffle':
        audit.update(panel.order.RATE)
    audit.update(declaration=panel.ORDER_RATE_PLAN['declaration'])
    panel.validate(arm, audit, audit)
    for bad in [dict(audit, device='mps'), dict(audit, order_sha256=panel.order.PREFIX),
                dict(audit, window=64), dict(audit, encoder_lr=2e-5), dict(audit, arm='shuffle')]:
        with pytest.raises(ValueError):
            panel.validate(arm, bad, bad)


def test_joint_order_rate_contrasts_guard_each_single_intervention():
    names = ('parent', 'aux_control', 'slow_encoder', 'cpu_shuffle', 'slow_shuffle')
    metrics = {n: dict(policy=1., route_placement=1., setup_road=1.) for n in names}

    def compare(losses):
        games = {i: {n: [10, 0, v] for n, v in zip(names, losses, strict=True)} for i in range(9)}
        return panel.order_rate_comparison(games, metrics)

    scores = [10, 14, 13, 12, 10]
    result = compare(scores)
    assert result['passed']
    assert result['contrasts']['interaction']['gain'] == pytest.approx(.1)
    for i in (2, 3):
        other = scores.copy()
        other[i] = 10
        assert not compare(other)['passed']
    assert not compare([9, 14, 13, 12, 10])['passed']
    for name in ('parent', 'aux_control'):
        for metric in metrics[name]:
            metrics[name][metric] = .95
            assert not compare(scores)['passed']
            metrics[name][metric] = 1.
    metrics['slow_shuffle']['setup_road'] = float('nan')
    with pytest.raises(ValueError, match='retention'):
        compare(scores)


def test_order_rate_weights_handoffs_and_resamples_whole_games():
    names = ('parent', *panel.ORDER_RATE_ARMS)
    metrics = {n: dict(policy=1., route_placement=1., setup_road=1.) for n in names}
    games = {0: {n: [1, 0, 1] for n in names}, 1: {n: [9, 0, 12] for n in names}}
    games[0]['slow_shuffle'][2] = 2
    games[1]['slow_shuffle'][2] = 9
    result = panel.order_rate_comparison(games, metrics)
    assert result['nll']['slow_shuffle'] == pytest.approx(1.1)
    assert result['contrasts']['vs_cpu_shuffle']['gain'] == pytest.approx(.2)
    assert result['contrasts']['vs_cpu_shuffle']['lower'] == pytest.approx(-1)
    assert not result['passed']
    games[0]['slow_shuffle'][0] = 2
    with pytest.raises(ValueError, match='paired'):
        panel.order_rate_comparison(games, metrics)
