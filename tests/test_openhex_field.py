"""OpenHex arena-field calibration: the declaration, the field analysis and selection, the runner, and the hybrid
opponent (tools/openhex/hybrid.py): its re-ranking rule, its hidden-information boundary and its plugin.

The runner test plays cheap seats (``ours:heuristic``, ``native:random``) and skips without the pinned reference
engine (``scripts/openhex_build.py``). Hybrid tests that featurize need NumPy, the reference engine and the local
T9 weights (``checkpoints/value_tiles_va_t9.npz``, never committed); they use a fixture clone checkpoint built
from T9's net, not the daddy-o weights. No test makes a network call.
"""
import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / 'scripts', ROOT / 'src'):
    sys.path.insert(0, str(p))

import openhex_field_calibration as cal  # noqa: E402
from tools.openhex import arena, clone, hybrid  # noqa: E402
from tools.openhex.client import REFERENCE  # noqa: E402

DECLARATION = ROOT / 'experiments' / 'openhex-arena-field-calibration.json'
HAVE_REFERENCE = (REFERENCE / 'openhex' / 'engine.py').exists()
try:
    import numpy  # noqa: F401
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False
HAVE_T9 = Path(f'{clone.T9_STEM}.npz').exists()
needs_reference = pytest.mark.skipif(not HAVE_REFERENCE, reason='runs/external/openhex absent')
needs_model = pytest.mark.skipif(not (HAVE_NUMPY and HAVE_T9 and HAVE_REFERENCE),
                                 reason='needs numpy, the reference engine and checkpoints/value_tiles_va_t9.npz')


def declaration():
    return json.loads(DECLARATION.read_text())


# ------------------------------------------------------------------------------------------------- declaration
def test_the_declaration_is_the_predeclared_calibration():
    decl = declaration()
    active = cal.validate_declaration(decl)
    assert [f['name'] for f in active] == ['F_clone', 'F_hybrid', 'F_mix']
    assert {f['name']: f['status'] for f in decl['fields']}['F_t9oh'] == 'deferred'
    assert decl['candidate'] == 'ours:planner_pv2_tiles_va_t9'
    first, count = decl['seeds']
    assert first > 9_800_000 and count >= 64 and decl['games_per_field'] == 4 * count
    rule = decl['pass_rule']
    assert (rule['win_share_wilson95_upper_lt'], rule['t9_settlements_built_mean_le'],
            rule['t9_production_rank_mean_ge']) == (0.25, 1.2, 3.0)
    assert decl['ladder_targets']['t9']['settlements_built'] == 0.75
    assert decl['ladder_targets']['winner']['offers_proposed'] == 30.5
    assert len(decl['distance']['vector']) == len(cal.T9_KEYS) + len(cal.WINNER_KEYS)
    assert {'alternative_effect', 'planning_sigma', 'power'} <= set(decl['power'])
    mix = {f['name']: f for f in decl['fields']}['F_mix']['opponents']
    assert mix[0].startswith('plugin:tools.openhex.hybrid') and 'clone' in mix[1] and mix[2] == decl['candidate']
    config = cal.arena_config(decl, 'd.json', 'ab')
    arena.validate_config(config)
    assert [m['name'] for m in config['matchups']] == ['F_clone', 'F_hybrid', 'F_mix']


@pytest.mark.parametrize('change', [
    lambda d: d.update(status='draft'),
    lambda d: d.update(kind='openhex-arena'),
    lambda d: d['ladder_targets']['t9'].pop('cities'),
    lambda d: d['ladder_targets']['winner'].update(cities=0),
    lambda d: d['pass_rule'].pop('t9_production_rank_mean_ge'),
    lambda d: d.update(games_per_field=100),
    lambda d: [f.update(status='deferred') for f in d['fields']],
    lambda d: d['fields'][0].update(opponents=['bogus:x'] * 3),
])
def test_declaration_refusals(change):
    decl = declaration()
    change(decl)
    with pytest.raises((cal.Refused, ValueError)):
        cal.validate_declaration(decl)


def test_an_uncommitted_declaration_is_refused(tmp_path):
    path = tmp_path / 'd.json'
    path.write_text('{}')
    with pytest.raises(cal.Refused):
        cal.committed(path)


# ------------------------------------------------------------------------------------------------- analysis
def _mech(cand, cand_pos, winner_vals, winner_pos):
    m = {k: [0, 0, 0, 0] for k in arena.MECHANISM_KEYS}
    for k, v in cand.items():
        m[k][cand_pos] = v
    for k, v in winner_vals.items():
        if winner_pos is not None and winner_pos != cand_pos:
            m[k][winner_pos] = v
    m['pieces_consistent'] = True
    return m


def synthetic_receipt(decl, name, *, wins, t9=None, winner=None, unhealthy=0, seconds=1.0):
    t9 = t9 or decl['ladder_targets']['t9']
    winner = winner or decl['ladder_targets']['winner']
    first, count = decl['seeds']
    rows, k = [], 0
    for s in range(first, first + count):
        for r in range(4):
            won = k < wins
            wp = r if won else (r + 1) % 4
            rows.append({'seed': s, 'rotation': r, 'candidate_position': r, 'candidate_won': won,
                         'winner_position': wp, 'truncated': False, 'crash': None, 'rejected': [0] * 4,
                         'bridge_errors': [0, 0, 0, 1] if k < unhealthy else [0] * 4, 'audit_failures': 0,
                         'fallbacks': [0] * 4, 'defaults': [0] * 4, 'turns': 80,
                         'mechanism': _mech(t9, r, winner, wp)})
            rows[-1]['healthy'] = arena.row_healthy(rows[-1])
            k += 1
    config = cal.arena_config(decl, 'd.json', 'x')
    receipt = {'kind': 'openhex-arena', 'config': config, 'seeds': decl['seeds'], 'shard': [0, 1],
               'matchup': {'name': name, 'candidate': decl['candidate'], 'opponents': ['native:random'] * 3},
               'per_game': rows, 'elapsed_s': seconds * len(rows), 'source': {'head': 'h', 'dirty': False},
               'engine_backend': 'cython', 'think_ms_ours': {}}
    receipt.update(arena.summarize(rows))
    return receipt


def test_field_verdicts_distance_and_selection():
    decl = declaration()
    n = decl['games_per_field']
    exact = cal.field_stats(synthetic_receipt(decl, 'a', wins=0), decl, 'a')
    assert exact['verdict'] == 'PASS' and exact['distance'] == 0.0 and exact['wins'] == 0
    assert exact['t9'] == decl['ladder_targets']['t9'] and exact['winner_when_t9_lost'] == decl['ladder_targets']['winner']
    # each leg fails on its own
    winning = cal.field_stats(synthetic_receipt(decl, 'b', wins=n // 4), decl, 'b')
    assert winning['verdict'] == 'FAIL' and not winning['legs']['win_share_wilson95_upper']['pass']
    builder = dict(decl['ladder_targets']['t9'], settlements_built=1.5)
    assert cal.field_stats(synthetic_receipt(decl, 'c', wins=0, t9=builder), decl, 'c')['verdict'] == 'FAIL'
    producer = dict(decl['ladder_targets']['t9'], production_rank=2.5)
    assert cal.field_stats(synthetic_receipt(decl, 'd', wins=0, t9=producer), decl, 'd')['verdict'] == 'FAIL'
    # the bars are inclusive where declared so
    edge = dict(decl['ladder_targets']['t9'], settlements_built=1.2, production_rank=3.0)
    assert cal.field_stats(synthetic_receipt(decl, 'e', wins=0, t9=edge), decl, 'e')['verdict'] == 'PASS'
    sick = cal.field_stats(synthetic_receipt(decl, 'f', wins=0, unhealthy=1), decl, 'f')
    assert sick['verdict'] == 'INVALID' and sick['health']['unhealthy'] == 1
    # distance: RMS relative error over the 15 measures
    off = dict(decl['ladder_targets']['t9'], cities=2 * decl['ladder_targets']['t9']['cities'])
    far = cal.field_stats(synthetic_receipt(decl, 'g', wins=0, t9=off), decl, 'g')
    assert far['distance'] == round((1 / 15) ** 0.5, 4)
    # selection: closest passing field; a tie within 0.05 goes to the cheaper one
    near = dict(decl['ladder_targets']['t9'], offers_proposed=decl['ladder_targets']['t9']['offers_proposed'] * 1.1)
    fields = {'exact_slow': cal.field_stats(synthetic_receipt(decl, 'x', wins=0, seconds=5), decl, 'x'),
              'near_fast': cal.field_stats(synthetic_receipt(decl, 'y', wins=0, t9=near, seconds=1), decl, 'y'),
              'far': far, 'winning': winning}
    assert cal.select(fields)['field'] == 'near_fast'
    fields['near_fast']['seconds_per_game'] = 9
    assert cal.select(fields)['field'] == 'exact_slow'
    assert cal.select({'w': winning, 's': sick})['field'] is None


def test_field_stats_refuses_a_partial_or_foreign_receipt():
    decl = declaration()
    receipt = synthetic_receipt(decl, 'a', wins=0)
    partial = copy.deepcopy(receipt)
    partial['per_game'].pop()
    with pytest.raises(cal.Refused):
        cal.field_stats(partial, decl, 'a')
    foreign = copy.deepcopy(receipt)
    foreign['matchup']['candidate'] = 'ours:heuristic'
    with pytest.raises(cal.Refused):
        cal.field_stats(foreign, decl, 'a')


@needs_reference
def test_runner_plays_the_fields_and_seals_one_receipt(tmp_path):
    decl = declaration()
    decl.update(candidate='ours:heuristic', seeds=[71, 1], games_per_field=4)
    decl['fields'] = [{'name': 'A', 'status': 'active', 'opponents': ['native:random'] * 3},
                      {'name': 'B', 'status': 'deferred', 'opponents': ['ours:random'] * 3},
                      {'name': 'C', 'status': 'active', 'opponents': ['ours:random', 'native:random', 'ours:random']}]
    path = tmp_path / 'decl.json'
    path.write_text(json.dumps(decl))
    out = tmp_path / 'out'
    assert cal.run(path, out, 2, check_committed=False) == 0
    result = json.loads((out / 'calibration.json').read_text())
    assert set(result['fields']) == {'A', 'C'} and result['deferred'][0]['name'] == 'B'
    for f in result['fields'].values():
        assert f['games'] == 4 and f['health']['unhealthy'] == 0 and f['verdict'] in ('PASS', 'FAIL')
        assert set(f['t9']) == set(cal.T9_KEYS) and f['distance'] is not None and f['pieces_consistent']
    assert result['all_healthy'] and result['declaration_sha256'] and result['runs']['A']['rc'] == 0
    with pytest.raises(FileExistsError):
        cal.run(path, out, 2, check_committed=False)
    # an interrupted launch is resumed from the sealed field receipts, never replayed
    (out / 'calibration.json').rename(out / 'first.json')
    assert cal.run(path, out, 2, check_committed=False) == 0
    again = json.loads((out / 'calibration.json').read_text())
    assert again['runs']['A']['reused'] and again['fields'] == result['fields']


# ------------------------------------------------------------------------------------------------- hybrid
class FakeModel:
    max_offers = 3
    name = 'fake'

    def __init__(self, scores):
        self._scores = scores

    def scores(self, cands):
        return list(self._scores)


class FakeT9:
    def __init__(self, by_row):
        self.by_row, self.calls = by_row, []

    def logits(self, rows):
        self.calls.append(list(rows))
        return [self.by_row[r[0]] for r in rows]


class FakeFeaturizer:
    def __init__(self, cands, t9):
        self.cands, self.t9 = cands, t9

    def build(self, decision, obs, seat, **kw):
        return list(self.cands)


def _after(i, win=False):
    f = [0.0] * clone.FW
    f[hybrid.WIN_FLAG] = float(win)
    return clone.Candidate({'type': 'a', 'i': i}, 'after', [i], f)


def test_hybrid_reranks_the_clone_top_k_by_t9_value():
    cands = [_after(i) for i in range(6)]
    scores = [5, 4, 3, 2, 1, 0]                   # clone order 0..5; top-4 = 0..3
    t9 = FakeT9({0: 0.1, 1: 0.3, 2: 0.9, 3: 0.2, 4: 5.0, 5: 9.0})
    policy = hybrid.HybridPolicy(FakeModel(scores), FakeFeaturizer(cands, t9), k=4)
    assert policy.pick('actions', None, 0).action['i'] == 2      # 4 and 5 are outside the top 4
    assert t9.calls == [[[0], [1], [2], [3]]] and policy.stats['overrides'] == 1
    # k = 1 is the clone itself
    assert hybrid.HybridPolicy(FakeModel(scores), FakeFeaturizer(cands, t9), k=1).pick('roll', None, 0).action['i'] == 0
    # ties go to the better clone score
    tie = FakeT9({i: 1.0 for i in range(6)})
    assert hybrid.HybridPolicy(FakeModel(scores), FakeFeaturizer(cands, tie)).pick('robber', None, 0).action['i'] == 0
    # an immediate win is played even outside the top k
    winning = cands[:5] + [_after(5, win=True)]
    assert hybrid.HybridPolicy(FakeModel(scores), FakeFeaturizer(winning, t9)).pick('actions', None, 0).action['i'] == 5


def test_hybrid_keeps_the_clone_heads_for_offers_and_other_decisions():
    t9 = FakeT9({0: 0.0, 1: 9.0})
    offer = clone.Candidate({'type': 'offer_trade'}, 'offer', None, [0.0] * clone.FW)
    cands = [_after(0), _after(1), offer]
    policy = hybrid.HybridPolicy(FakeModel([1, 0, 2]), FakeFeaturizer(cands, t9))
    assert policy.pick('actions', None, 0).head == 'offer' and not t9.calls
    steal = [clone.Candidate({'type': 'steal', 'v': v}, 'steal', None, [0.0] * clone.FW) for v in range(3)]
    policy = hybrid.HybridPolicy(FakeModel([0, 2, 1]), FakeFeaturizer(steal, t9))
    assert policy.pick('steal', None, 0).action['v'] == 1 and not t9.calls
    with pytest.raises(clone.CloneError):
        hybrid.HybridPolicy(FakeModel([]), FakeFeaturizer([], t9), k=0)


@pytest.fixture(scope='module')
def checkpoint(tmp_path_factory):
    """A clone checkpoint with T9's net and hand-set heads (offers, confirms and accepts all exercised)."""
    if not (HAVE_NUMPY and HAVE_T9 and HAVE_REFERENCE):
        pytest.skip('needs numpy, the T9 weights and the reference engine')
    import numpy as np
    with np.load(f'{clone.T9_STEM}.npz') as z:
        tiles = {k: z[k] for k in z.files}
    heads = {h: np.zeros(clone.FW) for h in clone.HEADS}
    heads['offer'][19] = 4.0
    heads['settle'][1] = 1.0
    heads['response'][0] = 1.0
    heads['after'][0] = 0.5        # a clone preference T9's value can overturn
    stem = tmp_path_factory.mktemp('hybrid') / 'clone'
    clone.write_checkpoint(stem, tiles, heads, {'clone': 'fixture', 'bots': [], 'max_offers_per_turn': 3,
                                                'temperature': 0})
    return stem


class RecordingClient:
    """A LocalClient wrapper recording the methods used and every state it served."""

    def __init__(self, inner, calls, served):
        self.inner, self.calls, self.served = inner, calls, served

    def get_state(self, game_id):
        self.calls.add('get_state')
        view = self.inner.get_state(game_id)
        self.served.append(copy.deepcopy(view))
        return view

    def __getattr__(self, name):
        self.calls.add(name)
        return getattr(self.inner, name)


@needs_model
def test_hybrid_reads_only_its_filtered_view_and_plays_a_healthy_game(checkpoint):
    from tools.openhex.client import LocalTable
    table = LocalTable(5, max_actions=1500)
    colors = table.colors
    calls, served = set(), []
    seat = hybrid.make(client=RecordingClient(table.client(colors[0]), calls, served), color=colors[0], seed=3,
                       arg=str(checkpoint))
    table.seats[colors[0]] = seat
    for k, c in enumerate(colors[1:]):
        table.seats[c] = arena.NativeRandomBot(table, c, 100 + k)
    table.play()
    assert calls <= {'get_state', 'get_board', 'submit_action', 'sleep', 'action_log'}
    assert served and all(v['your_color'] == colors[0] for v in served)
    for view in served:
        assert set(view['state']['devCardDeck']) == {'remaining'}
        for p in view['state']['players']:
            if p['color'] != colors[0]:
                assert p['hand'] == {} and p['devCards'] == {}
    assert seat.stats['rejected'] == 0 and seat.stats.get('errors', 0) == 0
    stats = next(iter(seat.bridge.policies.values())).stats
    assert stats['reranked'] > 0 and stats['overrides'] > 0


@needs_model
def test_hybrid_choices_never_depend_on_hidden_cards(checkpoint):
    """Scrambling every opponent's hand and development cards in the unfiltered state leaves each choice equal."""
    from dataclasses import replace
    from tools.openhex.client import LocalTable, hidden_info
    from tools.openhex.decide import openhex_allowed
    from tools.openhex.state import pending_decision, reconstruct
    table = LocalTable(17, max_actions=400)
    colors = table.colors
    for k, c in enumerate(colors):
        table.seats[c] = arena.NativeRandomBot(table, c, 200 + k)
    model = clone.load_model(checkpoint)
    policy = hybrid.HybridPolicy(model, clone.Featurizer())
    snapshots = []
    while table.state.winner is None and table.actions < 400 and len(snapshots) < 12:
        before = table.actions
        for c in table.actors():
            table.seats[c].step()
        if table.actions == before:
            break
        if table.actions % 23 == 0:
            snapshots.append(table._to_json(table.state))
    checked = changed = 0
    for raw in snapshots:
        me = raw['currentPlayer']
        scrambled = copy.deepcopy(raw)
        for p in scrambled['players']:
            if p['color'] != me:
                total = sum(p['hand'].values())
                p['hand'] = {'ore': total} if total else {}
                p['devCards'] = {'monopoly': sum((p.get('devCards') or {}).values())} if p.get('devCards') else {}
        changed += scrambled != raw
        board = table.static_board()['board']
        choices = []
        for state in (raw, scrambled):
            view = hidden_info().filter_state_for_player(copy.deepcopy(state), me)
            table._strip(view)
            table._rename(view)
            decision, offer = pending_decision(view, me)
            if decision not in hybrid.AFTER_DECISIONS:
                break
            game, obs, ctx = reconstruct(view, me, board, decision=decision, offer=offer)
            obs = replace(obs, actions=openhex_allowed(obs, ctx, game))
            policy.turn, policy.made = None, []
            choices.append(policy.choose(obs, ctx['seat']))
        if len(choices) == 2:
            assert choices[0] == choices[1]
            checked += 1
    assert checked >= 3 and changed >= 3


# ------------------------------------------------------------------------------------------------- v2
DECLARATION_V2 = ROOT / 'experiments' / 'openhex-arena-field-calibration-v2.json'


def test_v2_declaration_copies_the_v1_rule_and_cites_v1():
    v1, v2 = declaration(), json.loads(DECLARATION_V2.read_text())
    active = cal.validate_declaration(v2)
    assert [f['name'] for f in active] == ['F_t9oh', 'F_oh_mix', 'F_oh_hyb']
    oh, hyb = 'ours:planner_pv2_tiles_va_t9_oh', 'plugin:tools.openhex.hybrid:make'
    assert [f['opponents'] for f in active] == [[oh] * 3, [oh, oh, hyb], [oh, hyb, hyb]]
    for key in ('candidate', 'ladder_targets', 'measures', 'pass_rule', 'distance', 'ranking', 'consequence',
                'power', 'ladder_config', 'analysis', 'max_actions', 'games_per_field'):
        assert v2[key] == v1[key], key
    assert v2['previous']['receipt_sha256'].startswith('49631a77')
    assert v2['previous']['declaration_commit'].startswith('94f6988')
    first, count = v2['seeds']
    assert first > 9_900_000 and count >= 64 and v2['strict'] is True
    v1_last = v1['seeds'][0] + v1['seeds'][1] - 1
    assert first > v1_last


def _a_rows(identity, stats):
    return [{'policy_identity': [None, identity, None, None], 'policy_stats': [None, stats, None, None]}] * 3


def test_a_switch_audit_requires_the_pinned_clone_in_every_seat():
    good = {'switches': 'ETA', 'clone_status': 'loaded', 'clone_npz_sha256': 'pin'}
    audit = cal.a_switch_audit(_a_rows(good, {'accept_clone': 2, 'accept_fallback': 0}), 'f')
    assert audit == {'seats': 3, 'clone_loaded': 3, 'clone_npz_sha256': ['pin'], 'accept_clone': 6,
                     'accept_fallback': 0}
    with pytest.raises(cal.Refused):
        cal.a_switch_audit(_a_rows(dict(good, clone_status='missing'), {}), 'f')
    with pytest.raises(cal.Refused):
        cal.a_switch_audit(_a_rows(good, {'accept_clone': 1, 'accept_fallback': 1}), 'f')
    with pytest.raises(cal.Refused):
        cal.a_switch_audit(_a_rows(good, {}) + _a_rows({'error': 'A switch without the pinned clone'}, {}), 'f')
    # seats without an A switch, and v1 rows without policy records, are not audited
    assert cal.a_switch_audit(_a_rows({'switches': 'E', 'clone_status': 'off'}, {}), 'f')['seats'] == 0
    assert cal.a_switch_audit([{}], 'f')['seats'] == 0


@needs_reference
def test_game_rows_record_our_policy_identity_and_stats():
    row, _ = arena.play_game(81, 0, ['ours:heuristic', 'native:random', 'native:random', 'ours:random'])
    assert len(row['policy_identity']) == 4 and len(row['policy_stats']) == 4
    assert row['policy_identity'][1] is None and row['policy_stats'][1] is None   # native seat


HAVE_CLONE = Path(ROOT / 'runs' / 'openhex-clone-v1' / 'daddy-o' / 'clone.npz').exists()


@needs_model
@pytest.mark.skipif(not HAVE_CLONE, reason='needs the pinned daddy-o clone (local, never committed)')
def test_a_t9oh_seat_records_its_loaded_clone(monkeypatch):
    monkeypatch.setenv(arena.STRICT_ENV, '1')
    specs = ['ours:planner_pv2_tiles_va_t9_oh', 'native:random', 'native:random', 'native:random']
    row, _ = arena.play_game(83, 0, specs, max_actions=400)
    ident = row['policy_identity'][0]
    assert ident['switches'] == 'ETA' and ident['clone_status'] == 'loaded'
    assert ident['clone_npz_sha256'].startswith('2a11fead')
    audit = cal.a_switch_audit([row], 'smoke')
    assert audit['seats'] == 1 and audit['clone_loaded'] == 1 and audit['accept_fallback'] == 0
