from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.joint_routing import PHASES, RoutedPolicy, routed_driver  # noqa: E402


@pytest.mark.parametrize('arm,phases', [
    ('robber', ['robber', 'steal']), ('road', ['setup_road']), ('pre_roll', ['roll']),
    ('responses', ['trade_response']), ('discard', ['discard']),
    ('placement', ['setup_settlement', 'setup_road']), ('plans', ['actions', 'free_roads'])
])
def test_isolation(arm, phases):
    prod, net = Mock(), Mock()
    prod.choose.return_value = {'type': 'roll'}
    policy = RoutedPolicy(arm, prod, net)
    for phase in set().union(*PHASES.values()) - {'actions'}:
        obs = SimpleNamespace(phase=phase)
        expected = net if phase in phases else prod
        assert policy.choose(obs, 1) is expected.choose.return_value
    assert policy.phases == set(phases)


def test_robber_after_production_knight():
    prod, net = Mock(), Mock()
    net.read_history.return_value = (10, ())
    prod.choose.return_value = dict(type='play_development', card='knight')
    policy = RoutedPolicy('robber', prod, net)
    policy.choose(SimpleNamespace(phase='roll'), 2)
    assert net.pending_knight == 10


@pytest.mark.parametrize('arm', ['production_trades', 'plans'])
def test_end_turn_keeps_production_offers(arm):
    prod, net = Mock(), Mock()
    end = dict(type='end_turn')
    net.pick.return_value.action = end
    offer = dict(type='offer_trade', recipient=2)
    prod._end_of_turn_offer.return_value = offer
    obs = SimpleNamespace(phase='actions')
    assert RoutedPolicy(arm, prod, net).choose(obs, 1) == offer
    net.pick.assert_called_once_with('actions', obs, 1, max_offers=0)
    prod._end_of_turn_offer.assert_called_once_with(obs, 1, end)


def test_unknown_arm_fails():
    with pytest.raises(ValueError, match='unknown integration arm'):
        routed_driver(None, 'red', 1, 'other:path')


def test_scale_admission(tmp_path, monkeypatch):
    pytest.importorskip('torch')
    import json
    from scripts import joint_fit
    from scripts.joint_routing import scale_identity, sha256
    cfg = json.loads(Path('experiments/joint-172-scale.json').read_bytes())
    inputs = {'a': 'hash'}
    roles = {'dev': [('a', 19)]}
    monkeypatch.setattr(joint_fit, 'inventory', lambda *args: ({}, inputs, roles))
    epochs = []
    for i in range(1, cfg['epochs'] + 1):
        path = tmp_path / f'epoch-{i}.pt'
        path.write_bytes(bytes([i]))
        epochs.append(dict(epoch=i, sha256=sha256(path), metrics={
            s: dict(n=10, relative_gain=.1) for s in ('milestone', 'greedy', 't13')}))
    done = dict(config=cfg, revision=dict(head='abc', dirty=False), inputs=inputs,
                roles=roles, epochs=epochs, passed=True, device='mps')
    seal = tmp_path / 'DONE.json'
    seal.write_text(json.dumps(done))
    args = (tmp_path, tmp_path, dict(fit_revision='abc'))
    assert scale_identity(*args)['checkpoint'] == sha256(path)
    path.write_bytes(b'bad')
    with pytest.raises(ValueError, match='changed training'):
        scale_identity(*args)
    seal.write_text(json.dumps(dict(done, roles={})))
    with pytest.raises(ValueError, match='incompatible'):
        scale_identity(*args)
