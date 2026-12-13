"""Contracts for the loss-attribution tool (scripts/loss_attribution_crl.py, tools/openhex/loss_attribution.py)."""

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from scripts import loss_attribution_crl as cli  # noqa: E402
from tools.openhex import loss_attribution as la  # noqa: E402
from tools.openhex.client import REFERENCE  # noqa: E402

CONFIG = ROOT / 'experiments/loss-attribution-crl.json'


def test_buckets_follow_the_decision_and_both_actions():
    road, end = {'type': 'buildRoad'}, {'type': 'endTurn'}
    assert la.bucket('setup_road', road, end) == 'setup'
    assert la.bucket('robber', {'type': 'moveRobber'}, {'type': 'moveRobber'}) == 'robber'
    assert la.bucket('steal', {'type': 'stealFromPlayer'}, None) == 'robber'
    assert la.bucket('discard', {'type': 'discardResources'}, None) == 'discard'
    assert la.bucket('trade_response', {'type': 'acceptTrade'}, {'type': 'rejectTrade'}) == 'trade'
    assert la.bucket('actions', road, end) == 'build_stop'
    assert la.bucket('actions', end, {'type': 'buyDevCard'}) == 'dev'
    assert la.bucket('actions', {'type': 'proposeTrade'}, road) == 'trade'
    assert la.bucket('roll', {'type': 'rollDice'}, {'type': 'rollDice'}) == 'roll'
    assert la.bucket('roll', {'type': 'playKnight'}, {'type': 'rollDice'}) == 'dev'
    assert la.bucket('free_roads', road, road) == 'dev'
    assert set(la.BUCKETS) >= {la.bucket(d, road, end) for d in ('setup_settlement', 'robber', 'actions', 'x')}


def _rec(i, bucket, agree=False, crl=True, error=None):
    rec = {'index': i, 'bucket': bucket, 'agree': agree, 'crl': {'type': 'endTurn'} if crl else None}
    if error:
        rec['error'] = error
    return rec


def test_fork_draw_is_seeded_stratified_and_capped():
    records = ([_rec(i, 'build_stop') for i in range(10)] + [_rec(10 + i, 'trade') for i in range(3)]
               + [_rec(20, 'dev', agree=True), _rec(21, 'dev', crl=False), _rec(22, 'dev', error='x'),
                  {'index': 23, 'decision': 'roll'}])
    a = la.select_forks(records, 5, 1, per_bucket=2, max_forks=8)
    assert a == la.select_forks(records, 5, 1, per_bucket=2, max_forks=8)
    assert sorted(r['bucket'] for r in a) == ['build_stop', 'build_stop', 'trade', 'trade']
    assert [r['index'] for r in a] == sorted(r['index'] for r in a)
    capped = la.select_forks(records, 5, 1, per_bucket=2, max_forks=3)
    assert len(capped) == 3 and {r['bucket'] for r in capped} == {'build_stop', 'trade'}


def _result(seed, rotation, won, tally, forks):
    return {'trunk': {'seed': seed, 'rotation': rotation, 'healthy': True, 'won': won, 'seconds': 4.0,
                      'decisions_ours': 90, 'truncated': False,
                      'records': [{'shadow_ms': 3.0}, {'crl': None, 'shadow_ms': None, 'unpaired': 'after a knight'}]},
            'tally': tally, 'forks': forks, 'fidelity': {'replay_a': {'trace_equal': True, 'healthy': True}}}


def _fork(bucket, a, b):
    return {'bucket': bucket, 'a_won': a, 'b_won': b, 'a_vp': 7, 'b_vp': 7 + (b - a), 'seconds': 5.0,
            'b_healthy': True, 'b_truncated': False, 'override_applied': {'prefix_ok': True, 'decision_ok': True}}


def test_estimates_weight_forks_by_disagreements_and_rank_contributions():
    results = [_result(1, 0, False, {'build_stop': [40, 4, 2], 'trade': [10, 1, 1]},
                       [_fork('build_stop', 0, 1), _fork('build_stop', 0, 0), _fork('trade', 0, 0)]),
               _result(2, 0, True, {'build_stop': [50, 2, 1], 'dev': [5, 1, 1]},
                       [_fork('build_stop', 1, 1), _fork('dev', 1, 0)])]
    out = cli.analyze({'results': results}, reps=50)
    rows = {r['bucket']: r for r in out['table']}
    # build_stop: trunk 1 has 4 disagreements x mean .5, trunk 2 has 2 x 0 -> contribution 2/2 games = 1.0
    assert rows['build_stop']['contribution_per_game'] == 1.0
    assert rows['build_stop']['mean_win_delta'] == pytest.approx(2 / 6, abs=1e-4)
    assert rows['build_stop']['disagreement_rate'] == pytest.approx(6 / 90, abs=1e-4)
    assert rows['dev']['contribution_per_game'] == -0.5
    assert out['table'][0]['bucket'] == 'build_stop' and out['table'][-1]['bucket'] == 'dev'
    assert out['fidelity']['passed'] and out['forks'] == 5
    assert out['sizing']['boards'] > 0 and out['sizing']['effect'] == .01


def test_fidelity_fails_closed_on_a_prefix_mismatch_or_replay_difference():
    bad = _fork('trade', 0, 1)
    bad['override_applied'] = {'prefix_ok': False, 'decision_ok': True}
    res = _result(1, 0, False, {'trade': [5, 1, 1]}, [bad])
    assert not cli.analyze({'results': [res]}, reps=5)['fidelity']['passed']
    res = _result(1, 0, False, {'trade': [5, 1, 1]}, [_fork('trade', 0, 1)])
    res['fidelity']['replay_a']['trace_equal'] = False
    assert not cli.analyze({'results': [res]}, reps=5)['fidelity']['passed']


class _Bridge:
    diagnostics, reply_fallbacks = [], 0

    def decide(self, state, me, board, **kw):
        return {'decision': kw['decision'], 'action': {'type': 'endTurn'}, 'engine_action': {'kind': 'end_turn'}}


class _Table:
    log = []


def test_probe_overrides_only_its_decision_after_checking_the_prefix(monkeypatch):
    monkeypatch.setattr(la, 'canonical', lambda a: json.dumps(a, sort_keys=True))
    prefix = la._sha([])
    probe = la.Probe(_Bridge(), _Table(), 'red', override={'index': 1, 'decision': 'actions',
                                                            'prefix_sha256': prefix, 'action': {'type': 'buyDevCard'}})
    first = probe.decide({}, 'red', None, decision='actions')
    second = probe.decide({}, 'red', None, decision='actions')
    third = probe.decide({}, 'red', None, decision='actions')
    assert first['action'] == third['action'] == {'type': 'endTurn'}
    assert second['action'] == {'type': 'buyDevCard'} and 'engine_action' not in second
    assert probe.override_applied == {'prefix_ok': True, 'decision_ok': True}
    same = la.Probe(_Bridge(), _Table(), 'red', override={'index': 0, 'decision': 'actions',
                                                           'prefix_sha256': 'x', 'action': {'type': 'endTurn'}})
    assert 'engine_action' in same.decide({}, 'red', None, decision='actions')   # branch A keeps the reply
    assert same.override_applied['prefix_ok'] is False


def test_config_is_predeclared_and_its_blocks_are_fresh():
    config = json.loads(CONFIG.read_text())
    cli.validate(config)
    assert config['status'] == 'predeclared' and config['candidate'] == 'ours:planner_hybrid_158k'
    assert config['opponents'] == [la.CATANRL_SPEC] * 3
    assert set(config['buckets']) == set(la.BUCKETS)
    assert {'alternative_effect', 'planning_sigma', 'power'} <= set(config['power'])
    tasks = cli.tasks_for(config, 'pilot')
    assert len(tasks) == 4 * config['split']['pilot'][1] and {t['rotation'] for t in tasks} == {0, 1, 2, 3}
    from scripts.check_seed_blocks import intervals
    pilot, full = config['split']['pilot'], config['split']['full']
    assert pilot[0] + pilot[1] <= full[0]
    for lo, hi, source in intervals(tree=ROOT):
        if source != CONFIG.name:
            assert hi < pilot[0] or lo > full[0] + full[1] - 1, source


def test_full_block_is_refused_while_predeclared(tmp_path):
    assert cli.main(['--config', str(CONFIG), '--block', 'full', '--out', str(tmp_path / 'x')]) == 2


@pytest.mark.skipif(not REFERENCE.exists(), reason='requires the pinned OpenHex engine')
def test_shadow_sees_only_our_seat_view():
    from tools.openhex.client import LocalTable
    table = LocalTable(16200000)
    me = table.colors[1]
    client = table.client(me)
    client.enable_events()
    sent = []

    class Worker:
        def call(self, request):
            sent.append(request)
            return {'actions': [], 'replay_mismatches': 0} if request['op'] == 'step' else None

    shadow = object.__new__(la.Shadow)
    shadow.client, shadow.color, shadow.key, shadow.worker, shadow.board = client, me, f'local-1-{me}', Worker(), None
    out = shadow.ask('setup_settlement', None)
    assert out['action'] is None and [r['op'] for r in sent] == ['step', 'close']
    state = sent[0]['state']
    view = table.view(me)['state']
    assert {k: v for k, v in state.items() if k != 'board'} == {k: v for k, v in view.items() if k != 'board'}
    for player in state['players']:
        if player.get('color') != me:
            assert not player.get('hand') and not player.get('devCards')
    assert sent[0]['events'] == client.get_events(-1) and sent[0]['color'] == me


class _Shadow:
    def __init__(self, answers):
        self.answers, self.asked, self.closed = list(answers), [], 0

    def ask(self, decision, offer, keep=False):
        self.asked.append((decision, keep))
        return {'action': self.answers.pop(0), 'ms': 1.0}

    def close(self):
        self.closed += 1


def test_steal_is_answered_by_the_shadow_that_chose_the_same_robber_hex(monkeypatch):
    monkeypatch.setattr(la, 'canonical', lambda a: json.dumps(a, sort_keys=True))
    hex_a, hex_b = {'type': 'moveRobber', 'hex': 1}, {'type': 'moveRobber', 'hex': 2}
    steal = {'type': 'stealFromPlayer', 'target': 'red'}
    probe = la.Probe(_Bridge(), _Table(), 'blue', shadow=_Shadow([hex_a, steal]))
    assert probe._ask('robber', None, hex_a) == {'action': hex_a, 'ms': 1.0} and probe.held is True
    assert probe._ask('steal', None, steal)['action'] == steal
    assert probe.shadow.asked == [('robber', True), ('steal', False)] and probe.held is None
    other = la.Probe(_Bridge(), _Table(), 'blue', shadow=_Shadow([hex_b]))
    other._ask('robber', None, hex_a)
    assert other._ask('steal', None, steal) == {'action': None, 'unpaired': 'after another hex'}
    assert other.shadow.closed == 1
    knight = la.Probe(_Bridge(), _Table(), 'blue', shadow=_Shadow([]))
    assert knight._ask('steal', None, steal)['unpaired'] == 'after a knight'
    assert la.select_forks([{'index': 0, 'bucket': 'robber', 'agree': None, 'crl': None}], 1, 0, 2, 8) == []
