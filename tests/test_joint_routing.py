from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.joint_routing import PHASES, RoutedPolicy, routed_driver  # noqa: E402


@pytest.mark.parametrize('arm,phases', [
    ('road_robber', ['setup_road', 'robber', 'steal']), ('robber', ['robber', 'steal']), ('road', ['setup_road']), ('pre_roll', ['roll']),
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


def test_field_identity_and_power():
    import json
    from scripts.joint_field import SPEC, candidate_game_id
    from tools.openhex.arena import participant_seed, check_power, validate_config
    cfg = json.loads(SPEC.read_bytes())
    validate_config(cfg)
    assert check_power(cfg)['joint'] >= .8
    start, n = cfg['seeds']
    for seed in range(start, start+n):
        for rotation in range(4):
            value = participant_seed(seed, rotation, 0)
            assert candidate_game_id(value, 'red') == f'arena-{seed}-r{rotation}-red'
    with pytest.raises(ValueError):
        candidate_game_id(1, 'red')


def test_strict_health_rejects_opponent_defaults():
    from scripts.joint_field import healthy
    row = dict(winner_position=0, truncated=False, defaults=[0]*4, fallbacks=[0]*4,
               reply_fallbacks=[0]*4, bridge_errors=[0]*4, rejected=[0]*4)
    assert healthy(row)
    for key in ('defaults', 'fallbacks', 'reply_fallbacks', 'bridge_errors', 'rejected'):
        assert not healthy({**row, key: [0, 0, 1, 0]})


def test_field_driver_real_reference_and_checkpoint():
    import json
    pytest.importorskip('torch')
    from scripts.joint_field import SPEC
    from tools.openhex.arena import make_seat, participant_seed
    from tools.openhex.client import LocalTable
    cfg = json.loads(SPEC.read_bytes())
    if not Path('runs/external/openhex').exists() or not Path('runs/field-172.npz').exists():
        pytest.skip('local reference and admitted scale export required')
    table = LocalTable(9963100)
    color = table.colors[0]
    game_id = f'arena-9963100-r0-{color}'
    seed = participant_seed(9963100, 0, 0)
    seat = make_seat(cfg['matchups'][0]['candidate'], table, color, seed, game_id)
    assert seat.game_id == game_id
    seat.step()
    seat.step()
    timed = [d for d in seat.bridge.diagnostics if 'candidate_ms' in d]
    assert [d['phase'] for d in timed] == ['setup_settlement', 'setup_road']
    assert seat.bridge.policy_for(game_id).learned.stats['decisions'] == 1


def test_prior_frozen_picker_and_fresh_seeds():
    import json
    from scripts.joint_field import SPEC, PRIOR
    from tools.openhex.arena import check_power, validate_config
    cfg = json.loads(PRIOR.read_bytes())
    validate_config(cfg)
    assert check_power(cfg)['joint'] >= .8
    rank = json.loads(Path('experiments/joint-172-rank.json').read_bytes())
    assert cfg['picker'] == {k: rank[k] for k in ('prior_weight', 'max_penalty', 'width', 'depth')}
    field = json.loads(SPEC.read_bytes())
    assert cfg['seeds'][0] >= sum(field['seeds'])
    assert cfg['matchups'][1] == field['matchups'][1]
    assert cfg['matchups'][0]['opponents'] == field['matchups'][0]['opponents']


def test_prior_game_reaches_ranker(monkeypatch):
    import json
    pytest.importorskip('torch')
    from scripts import joint_rank
    from scripts.joint_field import PRIOR, healthy
    from tools.openhex.arena import play_game
    if not Path('runs/external/openhex').exists() or not Path('runs/field-172.npz').exists():
        pytest.skip('local reference and admitted scale export required')
    matchup = json.loads(PRIOR.read_bytes())['matchups'][0]
    calls = Mock(wraps=joint_rank.adjust)
    monkeypatch.setattr(joint_rank, 'adjust', calls)
    row, _ = play_game(9963100, 2, [matchup['candidate'], *matchup['opponents']])
    assert healthy(row)
    assert calls.call_count > 0
    assert any('candidate_ms' in d for d in row['diagnostics'][2])
