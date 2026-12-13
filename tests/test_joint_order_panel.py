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
