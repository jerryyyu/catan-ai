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


def _result(seed, rotation, won, tally, forks, requested=None):
    """A trunk whose eligible records reproduce ``tally`` {bucket: [decisions, disagreements, forks]}; ``forks``
    are (bucket, a_won, b_won) and take the first disagreeing records of their bucket."""
    records, pool = [], {}
    for b, (dec, dis, _) in tally.items():
        for k in range(dec):
            rec = {'index': len(records), 'bucket': b, 'agree': k >= dis, 'crl': {'type': 'endTurn'},
                   'shadow_ms': 3.0}
            records.append(rec)
            if not rec['agree']:
                pool.setdefault(b, []).append(rec['index'])
    rows = [_fork(b, a, w, pool[b].pop(0)) for b, a, w in forks]
    out = {'trunk': {'seed': seed, 'rotation': rotation, 'healthy': True, 'won': won, 'seconds': 4.0,
                     'decisions_ours': 90, 'truncated': False, 'records': records},
           'forks': rows, 'fidelity': {'replay_a': {'trace_equal': True, 'healthy': True}}}
    if requested is not None:
        out['requested'] = requested
    return out


def _fork(bucket, a, b, index=0):
    return {'index': index, 'bucket': bucket, 'a_won': a, 'b_won': b, 'a_vp': 7, 'b_vp': 7 + (b - a),
            'seconds': 5.0, 'b_healthy': True, 'b_truncated': False,
            'override_applied': {'prefix_ok': True, 'decision_ok': True}}


def _pilot():
    return [_result(1, 0, False, {'build_stop': [40, 4, 2], 'trade': [10, 1, 1]},
                    [('build_stop', 0, 1), ('build_stop', 0, 0), ('trade', 0, 0)]),
            _result(2, 0, True, {'build_stop': [50, 2, 1], 'dev': [5, 1, 1]},
                    [('build_stop', 1, 1), ('dev', 1, 0)])]


def test_estimates_weight_forks_by_disagreements_and_rank_contributions():
    out = cli.analyze({'results': _pilot()}, reps=50)
    rows = {r['bucket']: r for r in out['table']}
    # build_stop: trunk 1 has 4 disagreements x mean .5, trunk 2 has 2 x 0 -> contribution 2/2 games = 1.0
    assert rows['build_stop']['contribution_per_game'] == 1.0
    assert rows['build_stop']['mean_win_delta'] == pytest.approx(2 / 6, abs=1e-4)
    assert rows['build_stop']['disagreement_rate'] == pytest.approx(6 / 90, abs=1e-4)
    assert rows['dev']['contribution_per_game'] == -0.5
    assert out['table'][0]['bucket'] == 'build_stop' and out['table'][-1]['bucket'] == 'dev'
    assert out['fidelity']['passed'] and out['forks'] == 5
    assert out['sizing']['boards'] > 0 and out['sizing']['effect'] == .01


def test_delta_sizing_plans_the_reported_ratio_of_sums():
    results = _pilot() + [_result(3, 0, False, {'build_stop': [30, 3, 2]}, [('build_stop', 0, 1), ('build_stop', 1, 1)])]
    out = cli.analyze({'results': results}, reps=20)
    rows = {r['bucket']: r for r in out['table']}
    plan = out['delta_sizing']['0.02']['buckets']['build_stop']
    assert plan['ratio'] == pytest.approx(rows['build_stop']['mean_win_delta'], abs=1e-4)
    # board totals Y = (2, 0, 1.5), X = (4, 2, 3): R = 3.5/9, sigma = sd(Y - R X) / mean(X)
    from statistics import stdev
    r = 3.5 / 9
    sigma = stdev([2 - 4 * r, 0 - 2 * r, 1.5 - 3 * r]) / 3
    assert plan['planning_sigma_per_board'] == pytest.approx(sigma, abs=1e-4)
    assert plan['boards'] == pytest.approx((2.8016 * sigma / .02) ** 2, rel=.01)


def test_fidelity_fails_on_shadow_errors_and_missing_answers_but_not_declared_gaps():
    for extra, ok, key in (({'crl': None, 'error': 'worker timed out', 'agree': None}, False, 'shadow_errors'),
                           ({'crl': None, 'agree': None}, False, 'shadow_missing'),
                           ({'crl': None, 'agree': None, 'unpaired': 'after a knight'}, True, 'shadow_unpaired_steals'),
                           ({'crl': None, 'agree': None, 'placeholder_winner': 'WHITE'}, True,
                            'shadow_placeholder_stand_asides')):
        res = _result(1, 0, False, {'trade': [5, 1, 1]}, [('trade', 0, 1)])
        res['trunk']['records'].append({'index': 99, 'bucket': 'trade', 'shadow_ms': None, **extra})
        fid = cli.analyze({'results': [res]}, reps=5)['fidelity']
        assert fid['passed'] is ok and fid[key] == 1, key
        assert fid['answers_eligible'] == 5


def test_tally_and_fork_pool_share_eligibility():
    mismatch = {'index': 7, 'bucket': 'trade', 'agree': False, 'crl': {'type': 'endTurn'}, 'error': 'replay mismatch'}
    ok = {'index': 8, 'bucket': 'trade', 'agree': False, 'crl': {'type': 'endTurn'}}
    assert la.answer_status(mismatch) == 'error' and la.answer_status(ok) == 'eligible'
    assert la.tally([mismatch, ok], [8]) == {'trade': [1, 1, 1]}
    assert [r['index'] for r in la.select_forks([mismatch, ok], 1, 0, 2, 8)] == [8]
    res = _result(1, 0, False, {'trade': [5, 1, 1]}, [('trade', 0, 1)])
    res['trunk']['records'].append(mismatch)
    out = cli.analyze({'results': [res]}, reps=5)
    assert {r['bucket']: r for r in out['table']}['trade']['decisions_per_game'] == 5
    assert out['fidelity']['shadow_errors'] == 1 and not out['fidelity']['passed']


def test_fidelity_fails_closed_on_a_prefix_mismatch_or_replay_difference():
    res = _result(1, 0, False, {'trade': [5, 1, 1]}, [('trade', 0, 1)])
    res['forks'][0]['override_applied'] = {'prefix_ok': False, 'decision_ok': True}
    assert not cli.analyze({'results': [res]}, reps=5)['fidelity']['passed']
    res = _result(1, 0, False, {'trade': [5, 1, 1]}, [('trade', 0, 1)])
    res['fidelity']['replay_a']['trace_equal'] = False
    assert not cli.analyze({'results': [res]}, reps=5)['fidelity']['passed']


def test_a_scheduled_replay_that_did_not_run_fails_fidelity():
    due = {'replay_a': True, 'replay_plain': True}
    res = _result(1, 2, False, {'trade': [5, 1, 1]}, [('trade', 0, 1)], requested=due)
    fid = cli.analyze({'results': [res]}, reps=5)['fidelity']
    assert fid['replays_missing'] == 1 and not fid['passed']           # replay_plain was due, absent
    res['fidelity']['replay_plain'] = {'trace_equal': True, 'healthy': True}
    fid = cli.analyze({'results': [res]}, reps=5)['fidelity']
    assert fid['passed'] and fid['replay_coverage']['replay_plain'] == [0, 0, 1, 0]


def test_thinned_replays_rotate_through_every_seat():
    config = json.loads(CONFIG.read_text())
    tasks = cli.tasks_for(config, 'full')
    boards = config['split']['full'][1]
    for key, every in (('replay_a', config['fidelity']['replay_a_every']),
                       ('replay_plain', config['fidelity']['replay_plain_every'])):
        picked = [t for t in tasks if t[key]]
        assert len(picked) == 4 * boards // every
        by_rotation = [sum(t['rotation'] == r for t in picked) for r in range(4)]
        assert by_rotation == [len(picked) // 4] * 4, (key, by_rotation)
    for every in (1, 2, 4, 8, 16):
        flags = [cli.replay_scheduled(every, i, r) for i in range(64) for r in range(4)]
        assert sum(flags) == 256 // every
        assert {r for i in range(64) for r in range(4) if cli.replay_scheduled(every, i, r)} == {0, 1, 2, 3}
    with pytest.raises(ValueError):
        cli.replay_scheduled(6, 0, 0)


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
    assert config['status'] == 'ready' and config['candidate'] == 'ours:planner_hybrid_158k'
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
    config = json.loads(CONFIG.read_text())
    copy = tmp_path / CONFIG.name
    copy.write_text(json.dumps({**config, 'status': 'predeclared'}))
    assert cli.main(['--config', str(copy), '--block', 'full', '--out', str(tmp_path / 'x')]) == 2
    assert not (tmp_path / 'x').exists()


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


def test_placeholder_fallback_moves_are_never_eligible_disagreements():
    fallback = {'index': 3, 'bucket': 'roll', 'decision': 'roll', 'agree': False, 'crl': {'type': 'endTurn'},
                'placeholder_winner': 'WHITE', 'placeholder_fallbacks': 1}
    agreeing = {**fallback, 'index': 4, 'agree': True}
    stand_aside = {'index': 5, 'bucket': 'trade', 'agree': None, 'crl': None, 'placeholder_winner': 'WHITE'}
    for rec in (fallback, agreeing, stand_aside):
        assert la.answer_status(rec) == 'placeholder'
    assert la.tally([fallback, agreeing, stand_aside]) == {}
    assert la.select_forks([fallback, agreeing], 1, 0, 2, 8) == []
    res = _result(1, 0, False, {'trade': [5, 1, 1]}, [('trade', 0, 1)])
    res['trunk']['records'] += [fallback, agreeing]
    fid = cli.analyze({'results': [res]}, reps=5)['fidelity']
    assert fid['passed'] and fid['shadow_placeholder_stand_asides'] == 2 and fid['answers_eligible'] == 5


def test_shadow_records_a_mandatory_move_as_a_placeholder_answer():
    class Worker:
        def call(self, request):
            if request['op'] == 'close':
                return None
            return {'actions': [{'type': 'rollDice'}], 'replay_mismatches': 0, 'placeholder_winner': 'WHITE',
                    'placeholder_fallbacks': 1}

    class Client:
        def get_state(self, key):
            return {'state': {'board': {}}, 'your_color': 'red'}

        def get_board(self, key):
            return {'board': {'tiles': [], 'ports': []}}

        def get_events(self, after):
            return []

    shadow = object.__new__(la.Shadow)
    shadow.client, shadow.color, shadow.key, shadow.worker, shadow.board = Client(), 'red', 'local-1-red', Worker(), None
    out = shadow.ask('roll', None)
    assert out['action'] == {'type': 'rollDice'} and out['placeholder_fallbacks'] == 1
    rec = {'agree': True, 'crl': out['action'], 'placeholder_winner': out['placeholder_winner'],
           'placeholder_fallbacks': out['placeholder_fallbacks']}
    assert la.answer_status(rec) == 'placeholder'
