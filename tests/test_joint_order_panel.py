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


@pytest.mark.parametrize('arm', ['slow_encoder', 'slow_input'])
def test_rate_panel_parent_and_control_guards(arm):
    mode = dict(rate=arm == 'slow_encoder', input_rate=arm == 'slow_input')
    games = {i: {'parent': [10, 1, 12], 'aux_control': [10, 1, 13], arm: [10, 1, 12]}
             for i in range(8)}
    for ref in ('parent', 'aux_control'):
        for key in ('route_placement', 'policy'):
            result = panel.compare(games, **mode)
            assert result['arms'][arm]['passed']
            metrics = {k: dict(policy=1., route_placement=1.) for k in games[0]}
            metrics[ref][key] = .98
            panel.policy_check(result, metrics)
            v = result['arms'][arm]
            assert not v['passed']
            assert v['parent_ok'] == (ref != 'parent')
            assert v['policy_ok'] == (ref != 'aux_control')
    with pytest.raises(ValueError):
        panel.compare(games, handoff=True, **mode)


def test_input_rate_receipt():
    assert panel.design(False, False, False, True)['declaration'] == 7677630992
    with pytest.raises(ValueError):
        panel.panel_arms(False, False, rate=True, input_rate=True)
    audit = dict(arm='slow_input', weights=panel.order.weights('aux_control'), steps=100000,
                 config=panel.d.CONFIG, window=64, revision=dict(head=panel.INPUT_HEAD, dirty=False),
                 parent=panel.d.PARENT, backend='cython', device='cpu', threads=1, rows=12800000,
                 prefix_sha256=panel.order.PREFIX, order_sha256=panel.order.PREFIX,
                 input_lr=2e-6, other_lr=2e-5, input_modules=['project', 'kind'], declaration=7677630992)
    panel.validate('slow_input', audit, audit)
    for change in [dict(input_lr=2e-5), dict(other_lr=2e-6), dict(input_modules=['project']),
                   dict(input_modules=list(panel.order.ENCODER)), dict(device='mps'),
                   dict(revision=dict(head=panel.RATE_HEAD, dirty=False)), dict(order_sha256=panel.MIXED)]:
        for receipt, embedded in [(audit, audit | change), (audit | change, audit)]:
            with pytest.raises(ValueError):
                panel.validate('slow_input', receipt, embedded)


def test_encoder_rate_receipt():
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


def test_policy_only_receipt_binds_current_head(monkeypatch):
    order = panel.order
    head = 'f'*40
    monkeypatch.setattr(panel.d, 'source_revision', lambda: dict(head=head, dirty=False))
    audit = dict(arm=order.POLICY_ONLY, weights=order.weights(order.POLICY_ONLY), steps=100000,
                 config=panel.d.CONFIG, window=4096, revision=dict(head=head, dirty=False),
                 parent=panel.d.PARENT, backend='cython', device='mps', threads=1, rows=12800000,
                 prefix_sha256=order.PREFIX, order_sha256=panel.MIXED, frozen=['value', 'placement_value', 'belief'])
    panel.validate(order.POLICY_ONLY, dict(audit, elapsed=1), audit)
    for bad in [dict(audit, revision=dict(head=panel.HEAD, dirty=False)), dict(audit, device='cpu'),
                dict(audit, order_sha256=order.PREFIX), dict(audit, frozen=['placement_value', 'belief']),
                dict(audit, weights=order.weights('shuffle')), dict(audit, window=64)]:
        with pytest.raises(ValueError, match='invalid training'):
            panel.validate(order.POLICY_ONLY, bad, bad)
    assert panel.panel_arms(False, False, policy=True) == ('control', 'shuffle', order.POLICY_ONLY)
    with pytest.raises(ValueError, match='choose one'):
        panel.panel_arms(False, True, policy=True)


def policy_game(route, settlement, size=10):
    # One row per key: mask, loss, hits. Columns follow POLICY_KEYS.
    row = []
    for k in panel.POLICY_KEYS:
        ce = route if k == 'route_policy' else settlement if k == 'route_placement' else .5
        row += [size, size*ce, size/2]
    return row


@pytest.mark.parametrize('route,settlement,passed', [
    (.43, .41, True), (.4401, .40, False), (.40, .40622*1.0101, False), (.44, .40622*1.0099, True),
])
def test_policy_bar(route, settlement, passed):
    names = ('parent', 'control', 'shuffle', panel.order.POLICY_ONLY)
    choice = {i: {'parent': policy_game(.45611, .40622), 'control': policy_game(.45, .41),
                  'shuffle': policy_game(.44, .405), names[3]: policy_game(route, settlement)} for i in range(8)}
    r = panel.policy_compare(choice, names)
    assert r['passed'] is passed and r['games'] == 8
    assert r['metrics'][names[3]]['route_policy']['ce'] == pytest.approx(route)
    assert r['metrics']['parent']['route_placement']['top1'] == pytest.approx(.5)
    assert r['route_gain'] == pytest.approx(.44 - route)
    choice[0]['shuffle'][0] = 9
    with pytest.raises(ValueError, match='invalid paired policy'):
        panel.policy_compare(choice, names)


def test_policy_rows_match_dense_metrics():
    from collections import Counter

    import torch
    from test_joint_dense import game

    d = panel.d
    torch.manual_seed(0)
    model = d.JointModel(d.board_layout(), width=64).eval()
    rows = [r for g in range(3) for r, _ in d.positions(d.unpack(game(g)), Counter(), False)]
    x, y, idx = d.selected_batch(rows, 'cpu')
    with torch.inference_mode():
        pred = d.forward(model, *x, idx)
        stats = d.metrics(pred, y, x[2], torch.zeros(len(rows), dtype=torch.bool))
        stats['setup_road'] = panel.road_loss(pred, y, x[0])
        matrix = panel.policy_rows(pred, y, x)
    totals = matrix.sum(0)
    for i, k in enumerate(panel.POLICY_KEYS):
        loss, n = stats[k]
        assert totals[3*i] == int(n)
        assert totals[3*i+1] == pytest.approx(float(loss), rel=1e-5)
    valid = (y['policy'] >= 0).numpy()
    top1 = (pred['policy'].argmax(-1) == y['policy']).numpy() & valid
    assert totals[2] == top1.sum()
    assert totals[0] > 0
