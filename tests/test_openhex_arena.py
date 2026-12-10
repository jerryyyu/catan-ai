"""OpenHex arena: seat rotation, worker-count independence, paired analysis, the unhealthy-game refusal,
the plugin interface, receipt fields, and the hidden-information boundary for our seats.

Tests that play the pinned reference engine skip when ``runs/external/openhex`` is absent
(``scripts/openhex_build.py``). Games use cheap policies (``ours:heuristic``, ``ours:random``) and native
random bots; no test needs NumPy or the served weights, and none makes a network call.
"""
import copy
import hashlib
import json
import math
import random
import sys
import textwrap
from pathlib import Path
from statistics import NormalDist, mean, stdev

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from tools.openhex import arena  # noqa: E402
from tools.openhex.client import REFERENCE  # noqa: E402

HAVE_REFERENCE = (REFERENCE / 'openhex' / 'engine.py').exists()
needs_reference = pytest.mark.skipif(not HAVE_REFERENCE,
                                     reason='runs/external/openhex absent (scripts/openhex_build.py)')

PLUGINS = textwrap.dedent('''
    """Stub arena plugins (test only)."""
    from tools.openhex.arena import NativeRandomBot

    CALLS = []


    class Stub:
        def __init__(self, client, color, seed, arg):
            # A stub may delegate; a real plugin reads only its client (the filtered view).
            self.inner = NativeRandomBot(client.table, color, seed)
            self.arg, self.steps, self.stats = arg, 0, {'errors': 0}

        def step(self):
            self.steps += 1
            return self.inner.step()


    def make(*, client, color, seed, arg):
        CALLS.append((color, seed, arg))
        return Stub(client, color, seed, arg)


    class Clumsy(Stub):
        """Submits one out-of-turn move before playing normally: a rejected action."""
        def __init__(self, client, color, seed, arg):
            super().__init__(client, color, seed, arg)
            self.client, self.tried = client, False

        def step(self):
            if not self.tried:
                self.tried = True
                self.client.submit_action('g', {'type': 'buildCity', 'vertex': [[0, 0, 0], [1, -1, 0], [1, 0, -1]]})
            return super().step()


    def clumsy(*, client, color, seed, arg):
        return Clumsy(client, color, seed, arg)


    def no_step(*, client, color, seed, arg):
        return object()
''')


@pytest.fixture
def plugins(tmp_path, monkeypatch):
    (tmp_path / 'arena_stub_plugins.py').write_text(PLUGINS)
    monkeypatch.syspath_prepend(str(tmp_path))  # spawned workers inherit the parent's sys.path
    sys.modules.pop('arena_stub_plugins', None)
    yield 'arena_stub_plugins'
    sys.modules.pop('arena_stub_plugins', None)


SPECS = ['ours:heuristic', 'native:random', 'plugin:arena_stub_plugins:make:hello', 'ours:random']


def _without_timing(rows):
    return [{k: v for k, v in r.items() if k not in arena.TIMING_KEYS} for r in rows]


# ------------------------------------------------------------------------------- seat specs and rotation
def test_seat_rotation_covers_every_seat_once_per_seed():
    specs = ['C', 'A', 'B', 'D']
    seen = {spec: set() for spec in specs}
    for rotation in range(4):
        by_position = arena.seat_assignment(specs, rotation)
        assert by_position[rotation] == 'C'
        # opponents keep their fixed cyclic order after the candidate
        assert [by_position[(rotation + k) % 4] for k in range(4)] == specs
        for position, spec in enumerate(by_position):
            seen[spec].add(position)
    assert all(positions == {0, 1, 2, 3} for positions in seen.values())
    slots = {(r, s) for r in range(4) for s in range(4)}
    assert len({arena.participant_seed(9_500_000, r, s) for r, s in slots}) == 16


def test_seat_specs_parse_and_unknown_specs_are_refused():
    assert arena.parse_seat('ours:planner_pv2_tiles_va_t9') == {'kind': 'ours', 'policy': 'planner_pv2_tiles_va_t9'}
    assert arena.parse_seat('native:random') == {'kind': 'native', 'bot': 'random'}
    assert arena.parse_seat('plugin:pkg.mod:make') == {'kind': 'plugin', 'module': 'pkg.mod', 'factory': 'make',
                                                       'arg': None}
    assert arena.parse_seat('plugin:m:f:a:b')['arg'] == 'a:b'
    for bad in ('ours:', 'native:smart', 'plugin:m', 'jsettlers:x', 7):
        with pytest.raises(ValueError):
            arena.parse_seat(bad)


def test_config_validation():
    good = {'kind': 'openhex-arena', 'seeds': [1, 2],
            'matchups': [{'name': 'm', 'candidate': 'ours:heuristic', 'opponents': ['native:random'] * 3}]}
    arena.validate_config(good)
    for patch in ({'seeds': [1]}, {'kind': 'x'}, {'ladder_config': {'victory_points': 12}},
                  {'matchups': [{'name': 'm', 'candidate': 'ours:heuristic', 'opponents': ['native:random'] * 2}]},
                  {'analysis': {'variance_floor': 2}}):
        with pytest.raises(ValueError):
            arena.validate_config({**good, **patch})
    assert arena.shard_seeds([10, 5], (1, 2)) == [11, 13]
    for config in ('openhex-arena-smoke.json', 'openhex-arena-calibration.json'):
        data = json.loads((ROOT / 'experiments' / config).read_text())
        if config.endswith('smoke.json'):
            arena.validate_config(data)
        else:
            assert data['status'] != 'ready' and data['seeds'][0] > 9_100_000


# ------------------------------------------------------------------------------- synthetic receipts
def _row(seed, rotation, won, healthy=True):
    return {'seed': seed, 'rotation': rotation, 'candidate_won': won, 'healthy': healthy, 'truncated': False,
            'crash': None, 'winner_position': rotation if won else (rotation + 1) % 4, 'turns': 80,
            'rejected': [0, 0, 0, int(not healthy)], 'bridge_errors': [0] * 4, 'fallbacks': [0] * 4,
            'defaults': [0] * 4}


def _receipt(candidate, shares, opponents=('native:random',) * 3, unhealthy=0, analysis=None):
    rows = []
    for i, (seed, share) in enumerate(shares.items()):
        wins = round(4 * share)
        for r in range(4):
            rows.append(_row(seed, r, r < wins, healthy=not (i < unhealthy and r == 0)))
    first = min(shares)
    block = [first, max(shares) - first + 1]
    receipt = {'kind': 'openhex-arena', 'config': {'seeds': block,
                                                   'analysis': analysis or {'alpha': .05, 'variance_floor': .25}},
               'config_sha256': 'x', 'source': {'head': 'h' * 40, 'dirty': False}, 'engine_backend': 'cython',
               'seeds': block, 'shard': [0, 1],
               'matchup': {'name': candidate, 'candidate': candidate, 'opponents': list(opponents)},
               'openhex': {'commit': 'c'}, 'ladder_config': {'victory_points': 10}, 'max_actions': 5000,
               'per_game': rows}
    receipt.update(arena.summarize(rows))
    return receipt


def test_paired_analysis_on_synthetic_receipts():
    rng = random.Random(4)
    seeds = list(range(1000, 1200))
    cand = {s: rng.choice([0, .25, .25, .5, .5, .75]) for s in seeds}
    ctrl = {s: rng.choice([0, .25, .25, .5]) for s in seeds}
    out = arena.pair(_receipt('ours:new', cand), _receipt('ours:old', ctrl))
    diffs = [cand[s] - ctrl[s] for s in seeds]
    se = max(.25, stdev(diffs)) / math.sqrt(len(diffs))
    assert out['seeds'] == 200
    assert out['paired']['point'] == pytest.approx(mean(diffs), abs=1e-5)
    assert out['paired']['se_floored'] == pytest.approx(se, abs=1e-5)
    assert out['paired']['lcb'] == pytest.approx(mean(diffs) - NormalDist().inv_cdf(.95) * se, abs=1e-5)
    assert out['paired']['gate_eligible'] is True
    from catan_ai.inference import paired_normal_lcb
    assert out['paired']['lcb'] == pytest.approx(paired_normal_lcb(diffs), abs=1e-5)
    wins = sum(round(4 * v) for v in cand.values())
    assert out['candidate']['wins'] == wins and out['candidate']['wilson95'] == arena.wilson(wins, 800)
    assert out['candidate']['wilson95'][0] < out['candidate']['win_share'] < out['candidate']['wilson95'][1]
    # The variance floor binds when the paired differences barely vary.
    same = arena.pair(_receipt('a', {s: .5 for s in seeds}), _receipt('b', {s: .25 for s in seeds}))
    assert same['paired']['point'] == pytest.approx(.25) and same['paired']['sd'] == 0
    assert same['paired']['se_floored'] == pytest.approx(.25 / math.sqrt(200), abs=1e-5)
    # Few seeds: reported, never a gate.
    few = arena.pair(_receipt('a', {s: .5 for s in seeds[:8]}), _receipt('b', {s: .25 for s in seeds[:8]}))
    assert few['paired']['gate_eligible'] is False and few['paired']['note']


@pytest.mark.parametrize('change', ['opponents', 'seeds', 'rotation', 'analysis', 'floor'])
def test_pairing_refuses_mismatched_receipts(change):
    seeds = {s: .25 for s in range(1, 11)}
    cand, ctrl = _receipt('a', seeds), _receipt('b', seeds)
    if change == 'opponents':
        ctrl = _receipt('b', seeds, opponents=('native:random', 'native:random', 'ours:heuristic'))
    elif change == 'seeds':
        ctrl = _receipt('b', {s + 1: v for s, v in seeds.items()})
    elif change == 'rotation':
        ctrl['per_game'] = [r for r in ctrl['per_game'] if not (r['seed'] == 3 and r['rotation'] == 2)]
    elif change == 'analysis':
        ctrl['config']['analysis'] = {'alpha': .1, 'variance_floor': .25}
    else:
        cand['config']['analysis'] = ctrl['config']['analysis'] = {'alpha': .05, 'variance_floor': .1}
    with pytest.raises(arena.PairingRefused):
        arena.pair(cand, ctrl)


def test_a_receipt_above_one_percent_unhealthy_refuses_to_pair():
    seeds = {s: .25 for s in range(1, 51)}  # 200 games
    ok = arena.pair(_receipt('a', seeds, unhealthy=2), _receipt('b', seeds))  # 2/200 = 1%: allowed
    assert ok['candidate']['unhealthy'] == 2
    bad = _receipt('a', seeds, unhealthy=3)  # 3/200 > 1%
    assert bad['healthy'] is False and bad['unhealthy_fraction'] == .015
    with pytest.raises(arena.PairingRefused, match='unhealthy'):
        arena.pair(bad, _receipt('b', seeds))
    with pytest.raises(arena.PairingRefused, match='unhealthy'):
        arena.pair(_receipt('b', seeds), bad)


def test_cli_pair_refusal_exit_code(tmp_path):
    import openhex_arena
    seeds = {s: .25 for s in range(1, 51)}
    (tmp_path / 'a.json').write_text(json.dumps(_receipt('a', seeds, unhealthy=3)))
    (tmp_path / 'b.json').write_text(json.dumps(_receipt('b', seeds)))
    assert openhex_arena.main(['--pair', str(tmp_path / 'a.json'), str(tmp_path / 'b.json')]) == 2
    assert openhex_arena.main(['--pair', str(tmp_path / 'b.json'), str(tmp_path / 'b.json'),
                               '--out', str(tmp_path / 'p.json')]) == 0
    assert json.loads((tmp_path / 'p.json').read_text())['paired']['point'] == 0


def test_declaration_configs_are_refused_by_the_runner(tmp_path):
    import openhex_arena
    rc = openhex_arena.main(['--config', str(ROOT / 'experiments' / 'openhex-arena-calibration.json'),
                             '--out', str(tmp_path / 'x')])
    assert rc == 2 and not (tmp_path / 'x').exists()


# ------------------------------------------------------------------------------- games on the reference engine
@needs_reference
def test_results_do_not_depend_on_the_worker_count(plugins):
    tasks = [(s, r, SPECS, 5000) for s in (21, 22) for r in range(4)]
    one = arena.run_games(tasks, workers=1)
    three = arena.run_games(tasks, workers=3)
    assert _without_timing([r for r, _ in one]) == _without_timing([r for r, _ in three])
    assert [len(t) for _, t in one] == [len(t) for _, t in three]
    rows = [r for r, _ in one]
    assert [(r['seed'], r['rotation']) for r in rows] == [(s, r) for s, r, _, _ in tasks]
    assert all(r['healthy'] and r['winner_position'] is not None for r in rows)
    for r in rows:
        assert r['seats'] == arena.seat_assignment(SPECS, r['rotation'])
    # The same seed is the same board and turn order in every rotation.
    assert len({tuple(r['turn_order']) for r in rows if r['seed'] == 21}) == 1


@needs_reference
def test_plugin_interface_with_a_stub(plugins):
    import importlib
    module = importlib.import_module(plugins)
    row, think = arena.play_game(31, 2, SPECS)
    assert row['healthy'] and row['seats'][(2 + 2) % 4] == 'plugin:arena_stub_plugins:make:hello'
    assert len(module.CALLS) == 1
    color, seed, arg = module.CALLS[0]
    assert arg == 'hello' and seed == arena.participant_seed(31, 2, 2)
    assert row['turn_order'][(2 + 2) % 4] == color and think
    with pytest.raises(TypeError, match='without step'):
        arena.play_game(31, 0, ['ours:heuristic', 'native:random', 'native:random', 'plugin:arena_stub_plugins:no_step'])


@needs_reference
def test_a_rejected_action_marks_the_game_unhealthy(plugins):
    row, _ = arena.play_game(32, 0, ['ours:heuristic', 'plugin:arena_stub_plugins:clumsy', 'native:random',
                                     'native:random'])
    assert row['rejected'][1 % 4] >= 1 and row['healthy'] is False
    assert sum(row['rejected']) == row['rejected'][1]


@needs_reference
def test_receipt_carries_the_agents_md_fields_and_shards_merge(plugins, tmp_path):
    import openhex_arena
    config = {'kind': 'openhex-arena', 'name': 't', 'status': 'ready', 'seeds': [41, 2], 'max_actions': 5000,
              'matchups': [{'name': 'h', 'candidate': 'ours:heuristic', 'opponents': SPECS[1:]}],
              'analysis': {'alpha': .05, 'variance_floor': .25}}
    path = tmp_path / 'c.json'
    path.write_text(json.dumps(config))
    assert openhex_arena.main(['--config', str(path), '--out', str(tmp_path / 'full'), '--workers', '2',
                               '--quiet']) == 0
    receipt = json.loads((tmp_path / 'full' / 'h.json').read_text())
    import hashlib
    assert receipt['config'] == config and receipt['config_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert set(receipt['source']) == {'head', 'dirty'} and len(receipt['source']['head']) == 40
    assert receipt['openhex']['commit'] == '77febb9ff7c16335ec4e2d79009129a834ca400d'
    assert receipt['ladder_config'] == {'victory_points': 10, 'discard_limit': 7, 'num_players': 4,
                                        'robber_mode': 'normal', 'dice_mode': 'random', 'max_settlements': 5,
                                        'max_cities': 4, 'max_roads': 15}
    assert receipt['games'] == 8 and receipt['truncated'] == 0 and receipt['healthy'] is True
    assert receipt['elapsed_s'] > 0 and receipt['games_per_minute'] > 0
    assert len(receipt['candidate']['wilson95']) == 2
    assert set(receipt['think_ms_ours']) == {'n', 'p50', 'p95', 'max'} and receipt['think_ms_ours']['n'] > 0
    for row in receipt['per_game']:
        for key in ('seed', 'rotation', 'seats', 'winner_position', 'winner_spec', 'vp', 'turns', 'truncated',
                    'rejected', 'fallbacks', 'bridge_errors', 'healthy'):
            assert key in row
        assert len(row['vp']) == 4 and max(row['vp']) >= 10
    summary = json.loads((tmp_path / 'full' / 'summary.json').read_text())
    assert summary['matchups']['h']['games'] == 8
    # Two shards merge to the unsharded run.
    for k in (0, 1):
        assert openhex_arena.main(['--config', str(path), '--out', str(tmp_path / f's{k}'), '--shard', f'{k}/2',
                                   '--quiet']) == 0
    assert openhex_arena.main(['--merge', str(tmp_path / 'm'), str(tmp_path / 's0'), str(tmp_path / 's1')]) == 0
    merged = json.loads((tmp_path / 'm' / 'h.json').read_text())
    assert _without_timing(merged['per_game']) == _without_timing(receipt['per_game'])
    assert merged['candidate'] == receipt['candidate']


@needs_reference
def test_our_seats_only_see_the_filtered_view(monkeypatch):
    from tools.openhex import decide
    from tools.openhex.state import OPPONENT_KEYS, public_view, reconstruct
    seen = []
    original = decide.Bridge.decide

    def recording(self, state, me, board, **kw):
        if len(seen) < 80:
            seen.append((copy.deepcopy(state), me, copy.deepcopy(board), kw.get('decision'), kw.get('offer')))
        return original(self, state, me, board, **kw)
    monkeypatch.setattr(decide.Bridge, 'decide', recording)
    row, _ = arena.play_game(51, 1, ['ours:heuristic', 'native:random', 'ours:random', 'native:random'])
    assert row['healthy'] and len(seen) >= 40
    assert len({me for _, me, *_ in seen}) == 2  # both of our seats were recorded
    rng = random.Random(3)
    for state, me, board, decision, offer in seen:
        assert set(state['devCardDeck']) == {'remaining'}
        opponents = [p for p in state['players'] if p['color'] != me]
        assert len(opponents) == 3
        for p in opponents:
            assert p['hand'] == {} and p['devCards'] == {} and p['devCardsBoughtThisTurn'] == {}
            assert 'handSize' in p and 'devCardCount' in p
        for p in public_view(state, me)['players']:
            if p['color'] != me:
                assert set(p) <= OPPONENT_KEYS
        # Even an unfiltered leak would not reach the observation.
        _, base, _ = reconstruct(state, me, board, decision=decision, offer=offer)
        leaked = copy.deepcopy(state)
        for p in leaked['players']:
            if p['color'] != me:
                p['hand'] = {n: rng.randrange(5) for n in ('wood', 'brick', 'sheep', 'wheat', 'ore')}
        _, obs, _ = reconstruct(leaked, me, board, decision=decision, offer=offer)
        assert obs == base


@needs_reference
def test_extra_bridge_reply_keys_are_kept_per_seat(monkeypatch):
    from tools.openhex import decide
    original = decide.Bridge.decide

    def with_extra(self, state, me, board, **kw):
        reply = original(self, state, me, board, **kw)
        if reply['decision'] in ('setup_settlement', 'setup_road'):
            reply['opening'] = {'mode': 'stub', 'ranking': [1, 2], 'seconds': 0.0}
        if reply['decision'] == 'roll':
            reply['fallback'] = 'stub fallback'
        return reply
    monkeypatch.setattr(decide.Bridge, 'decide', with_extra)
    row, _ = arena.play_game(61, 3, ['ours:heuristic', 'native:random', 'native:random', 'ours:random'])
    ours = [3, (3 + 3) % 4]  # candidate at rotation 3, the slot-3 opponent at position 2
    for position in range(4):
        entries = row['diagnostics'][position]
        if position in ours:
            assert len(entries) == 4  # two setup settlements and two setup roads
            assert all(e['opening'] == {'mode': 'stub', 'ranking': [1, 2], 'seconds': 0.0} for e in entries)
            assert {e['decision'] for e in entries} == {'setup_settlement', 'setup_road'}
            assert all(set(e) == {'decision', 'opening'} for e in entries)  # standard keys are not copied
            assert row['reply_fallbacks'][position] > 0
            assert row['reply_fallbacks'][position] == row['fallbacks'][position]
        else:
            assert entries == [] and row['reply_fallbacks'][position] == 0
    assert json.loads(json.dumps(row)) == row


# ------------------------------------------------------------------------------- Codex HOLD on #101 regressions
def _declared(receipt, first, count):
    receipt['seeds'] = [first, count]
    receipt['config']['seeds'] = [first, count]
    return receipt


def test_pairing_refuses_a_partial_inventory_of_the_declared_seeds():
    complete = {s: .25 for s in range(1000, 1128)}  # 128 complete seed groups ...
    cand = _declared(_receipt('a', complete), 1000, 500)  # ... of 500 declared
    ctrl = _declared(_receipt('b', complete), 1000, 500)
    with pytest.raises(arena.PairingRefused, match='do not cover'):
        arena.pair(cand, ctrl)
    full = arena.pair(_receipt('a', complete), _receipt('b', complete))
    assert full['paired']['gate_eligible'] is True


@pytest.mark.parametrize('key, value', [('source', {'head': 'f' * 40, 'dirty': False}),
                                        ('source', {'head': 'h' * 40, 'dirty': True}),
                                        ('engine_backend', 'python'), ('openhex', {'commit': 'd'})])
def test_pairing_refuses_different_producers(key, value):
    seeds = {s: .25 for s in range(1000, 1128)}
    cand, ctrl = _receipt('a', seeds), _receipt('b', seeds)
    ctrl[key] = value
    with pytest.raises(arena.PairingRefused, match=key):
        arena.pair(cand, ctrl)


def test_a_dirty_tree_is_never_gate_eligible():
    seeds = {s: .25 for s in range(1000, 1128)}
    cand, ctrl = _receipt('a', seeds), _receipt('b', seeds)
    for r in (cand, ctrl):
        r['source'] = {'head': 'h' * 40, 'dirty': True}
    assert arena.pair(cand, ctrl)['paired']['gate_eligible'] is False


def test_pairing_and_merge_refuse_a_duplicate_rotation():
    seeds = {s: .25 for s in range(1000, 1128)}
    cand, ctrl = _receipt('a', seeds), _receipt('b', seeds)
    cand['per_game'].append({**cand['per_game'][5], 'candidate_won': True})
    with pytest.raises(arena.PairingRefused, match='duplicate'):
        arena.pair(cand, ctrl)
    # replacing a row by a duplicate (same count) is refused too
    ctrl['per_game'][7] = dict(ctrl['per_game'][6])
    with pytest.raises(arena.PairingRefused, match='duplicate'):
        arena.pair(_receipt('a', seeds), ctrl)
    shards = []
    for k in (0, 1):
        r = _receipt('a', seeds)
        r['shard'] = [k, 2]
        r['per_game'] = [row for row in r['per_game'] if (row['seed'] - 1000) % 2 == k]
        r.update(arena.summarize(r['per_game']))
        r['elapsed_s'], r['think_ms_ours'] = 1.0, {}
        shards.append(r)
    assert arena.merge(copy.deepcopy(shards))['games'] == 512
    shards[1]['per_game'].append(dict(shards[1]['per_game'][0]))
    with pytest.raises(arena.PairingRefused, match='duplicate'):
        arena.merge(shards)


def test_health_is_recomputed_from_the_raw_rows():
    seeds = {s: .25 for s in range(1000, 1050)}  # 200 games
    bad = _receipt('a', seeds)
    for row in bad['per_game'][:3]:
        row['crash'] = 'RuntimeError: x'  # unhealthy in the rows, the flag and totals left saying healthy
    with pytest.raises(arena.PairingRefused, match='unhealthy'):
        arena.pair(bad, _receipt('b', seeds))
    lying = _receipt('a', seeds, unhealthy=3)
    lying['unhealthy'] = 0
    with pytest.raises(arena.PairingRefused, match='disagrees'):
        arena.pair(lying, _receipt('b', seeds))


def test_cli_refuses_existing_outputs_for_run_merge_and_pair(tmp_path):
    import openhex_arena
    seeds = {s: .25 for s in range(1, 11)}
    (tmp_path / 'a.json').write_text(json.dumps(_receipt('a', seeds)))
    (tmp_path / 'b.json').write_text(json.dumps(_receipt('b', seeds)))
    done = tmp_path / 'p.json'
    done.write_text('completed')
    assert openhex_arena.main(['--pair', str(tmp_path / 'a.json'), str(tmp_path / 'b.json'), '--out', str(done)]) == 3
    assert done.read_text() == 'completed'
    # merge: an existing merged receipt is never replaced
    for k in (0, 1):
        d = tmp_path / f's{k}'
        d.mkdir()
        r = _receipt('a', seeds)
        r['shard'] = [k, 2]
        r['per_game'] = [row for row in r['per_game'] if (row['seed'] - 1) % 2 == k]
        r.update(arena.summarize(r['per_game']))
        r['elapsed_s'], r['think_ms_ours'] = 1.0, {}
        (d / 'h.json').write_text(json.dumps(r))
    (tmp_path / 'm').mkdir()
    (tmp_path / 'm' / 'h.json').write_text('completed')
    assert openhex_arena.main(['--merge', str(tmp_path / 'm'), str(tmp_path / 's0'), str(tmp_path / 's1')]) == 3
    assert (tmp_path / 'm' / 'h.json').read_text() == 'completed'
    assert openhex_arena.main(['--merge', str(tmp_path / 'm2'), str(tmp_path / 's0'), str(tmp_path / 's1')]) == 0
    # run: refused before any game is played
    config = {'kind': 'openhex-arena', 'status': 'ready', 'seeds': [1, 1],
              'matchups': [{'name': 'h', 'candidate': 'ours:heuristic', 'opponents': ['native:random'] * 3}]}
    (tmp_path / 'c.json').write_text(json.dumps(config))
    (tmp_path / 'run').mkdir()
    (tmp_path / 'run' / 'h.json').write_text('completed')
    calls = []
    original = openhex_arena.run_matchup
    openhex_arena.run_matchup = lambda *a, **k: calls.append(a) or original(*a, **k)
    try:
        assert openhex_arena.main(['--config', str(tmp_path / 'c.json'), '--out', str(tmp_path / 'run'),
                                   '--quiet']) == 3
    finally:
        openhex_arena.run_matchup = original
    assert calls == [] and (tmp_path / 'run' / 'h.json').read_text() == 'completed'
    assert not (tmp_path / 'run' / 'summary.json').exists()


# ------------------------------------------------------------------------------- mechanism statistics
def test_production_ranks_average_ties():
    assert arena._ranks([5, 9, 1, 3]) == [2.0, 1.0, 4.0, 3.0]
    assert arena._ranks([4, 4, 1, 7]) == [2.5, 2.5, 4.0, 1.0]
    assert arena._ranks([0, 0, 0, 0]) == [2.5] * 4


class _E:
    def __init__(self, type, player=None, **kw):
        self.type, self.player = type, player
        self.production = kw.get('production')
        self.partner = kw.get('partner')
        self.resources = kw.get('resources')


class _Board:
    def __init__(self, s, c, r):
        self.s, self.c, self.r = s, c, r

    def player_settlement_count(self, p):
        return self.s[p.value]

    def player_city_count(self, p):
        return self.c[p.value]

    def player_road_count(self, p):
        return self.r[p.value]


class _Color:
    def __init__(self, value):
        self.value = value


def test_mechanism_stats_from_synthetic_events():
    colors = ['red', 'blue', 'white', 'orange']
    state = type('S', (), {})()
    state.turn_order = [_Color(c) for c in colors]
    state.board = _Board({'red': 2, 'blue': 1, 'white': 2, 'orange': 3}, {'red': 1, 'blue': 2, 'white': 0, 'orange': 0},
                         {'red': 5, 'blue': 2, 'white': 2, 'orange': 9})
    c = {k: _Color(k) for k in colors}
    events = [_E('setupSettlementPlaced', c['red']), _E('setupResourcesGranted', c['red'], resources={'ore': 3})]
    events += [_E('diceRolled', c[k]) for k in colors * 2]
    events += [_E('resourcesProduced', production={c['red']: {'ore': 2, 'wood': 1}, c['blue']: {'wheat': 1}}),
               _E('resourcesProduced', production={c['orange']: {'sheep': 3}, c['red']: {'brick': 1}}),
               _E('tradeProposed', c['blue']), _E('tradeProposed', c['blue']), _E('tradeProposed', c['white']),
               _E('tradeExecuted', c['blue'], partner=c['orange']), _E('bankTradeExecuted', c['white']),
               _E('resourcesDiscarded', c['orange'], resources={'ore': 2, 'wood': 2}),
               _E('settlementBuilt', c['red']), _E('cityBuilt', c['red']),
               _E('settlementBuilt', c['blue']), _E('cityBuilt', c['blue']), _E('cityBuilt', c['blue']),
               _E('settlementBuilt', c['orange'])]
    m = arena.mechanism_stats(state, events, colors)
    assert m['settlements_built'] == [1, 1, 0, 1] and m['cities'] == [1, 2, 0, 0] and m['roads_built'] == [3, 0, 0, 7]
    assert m['resources_produced'] == [4, 1, 0, 3] and m['dice_rolls'] == 8 and m['rounds'] == 2
    assert m['production_per_round'] == [2.0, 0.5, 0.0, 1.5] and m['production_rank'] == [1.0, 3.0, 4.0, 2.0]
    assert m['offers_proposed'] == [0, 2, 1, 0] and m['offers_executed'] == [0, 1, 0, 0]
    assert m['trades_as_partner'] == [0, 0, 0, 1] and m['bank_trades'] == [0, 0, 1, 0]
    assert m['cards_discarded'] == [0, 0, 0, 4] and m['pieces_consistent'] is True
    rows = [{'mechanism': m, 'candidate_position': 1, 'candidate_won': False},
            {'mechanism': m, 'candidate_position': 0, 'candidate_won': True}, {'candidate_position': 0}]
    summary = arena.candidate_mechanism(rows)
    assert summary['games'] == 2 and summary['mean']['settlements_built'] == 1
    assert summary['mean']['cities'] == 1.5 and summary['mean_when_lost']['production_rank'] == 3.0
    assert summary['mean_when_won']['resources_produced'] == 4 and summary['pieces_consistent'] is True
    assert arena.candidate_mechanism([{'candidate_position': 0}]) is None


@needs_reference
def test_mechanism_stats_of_a_real_game_match_the_engine(plugins):
    from tools.openhex.client import LocalTable
    produced = []
    original = LocalTable.submit

    def watch(self, color, action):
        before = {p.color.value: sum(p.hand.values()) for p in self.state.players}
        result = original(self, color, action)
        if result['success'] and action.get('type') == 'rollDice':
            # a roll's only hand change is production (a 7 produces nothing)
            produced.append({c: sum(p.hand.values()) for c, p in ((p.color.value, p) for p in self.state.players)}
                            | {'_before': before})
        return result
    LocalTable.submit = watch
    try:
        row, _ = arena.play_game(61, 0, SPECS)
    finally:
        LocalTable.submit = original
    m = row['mechanism']
    assert row['healthy'] and m['pieces_consistent']
    by_color = {c: 0 for c in row['turn_order']}
    for after in produced:
        for c in by_color:
            by_color[c] += after[c] - after['_before'][c]
    assert m['resources_produced'] == [by_color[c] for c in row['turn_order']]
    assert m['dice_rolls'] == len(produced) and sum(m['resources_produced']) > 0
    # board points: final settlements (built + 2 setup - upgraded) + 2 per city
    for k in range(4):
        assert m['settlements_built'][k] + 2 + m['cities'][k] <= row['vp'][k]
    assert sum(m['production_rank']) == 10


# ------------------------------------------------------------------------------------------------- DEV admission
DEV = ROOT / 'experiments' / 'openhex-tuned-dev.json'


def _dev_config(tmp_path, monkeypatch, seeds=1500, specs=None, status='ready'):
    """A ready DEV config like openhex-tuned-dev, with its one artifact as fake files under ``tmp_path``."""
    monkeypatch.setattr(arena, 'ROOT', tmp_path)
    stem = tmp_path / 'runs' / 'clone'
    stem.parent.mkdir(parents=True, exist_ok=True)
    Path(f'{stem}.npz').write_bytes(b'weights')
    npz = hashlib.sha256(b'weights').hexdigest()
    meta = json.dumps({'npz_sha256': npz}).encode()
    Path(f'{stem}.meta.json').write_bytes(meta)
    config = json.loads(DEV.read_text())
    config.update(status=status, seeds=[9710000, seeds],
                  artifacts={'clone': {'stem': 'runs/clone', 'npz_sha256': npz,
                                       'meta_sha256': hashlib.sha256(meta).hexdigest()}})
    if specs is not None:
        config['matchups'] = [{'name': n, 'candidate': c, 'opponents': o} for n, c, o in specs]
        config['gates'] = [dict(config['gates'][0], candidate=specs[0][0], control=specs[1][0])]
        config['reported'] = []
    return config, stem


def test_dev_declaration_is_a_powered_predeclared_safety_screen():
    config, _ = arena.load_config(DEV)
    assert config['role'] == arena.DEV_ROLE and config['status'] != 'ready'
    assert [g['field'] for g in config['gates']] == ['F1'] and config['gates'][0]['min_point'] is None
    power = arena.check_power(config)
    assert power['joint'] >= config['power']['power'] and power['seeds'] == 1500
    smoke, _ = arena.load_config(ROOT / 'experiments' / 'openhex-tuned-smoke.json')
    assert 'gates' not in smoke and smoke.get('role') != arena.DEV_ROLE and smoke['seeds'][0] != config['seeds'][0]


@pytest.mark.parametrize('seeds', [1, 127, 600])
def test_admission_refuses_an_underpowered_seed_count(seeds):
    config, _ = arena.load_config(DEV)
    config['seeds'] = [9710000, seeds]
    with pytest.raises(arena.AdmissionRefused):
        arena.check_power(config)


def test_admission_checks_every_pinned_artifact(tmp_path, monkeypatch):
    config, stem = _dev_config(tmp_path, monkeypatch)
    assert arena.check_artifacts(config)['clone']['stem'] == 'runs/clone'
    Path(f'{stem}.npz').write_bytes(b'other weights')
    with pytest.raises(arena.AdmissionRefused, match='differs from the declared pins'):
        arena.check_artifacts(config)
    Path(f'{stem}.npz').unlink()
    with pytest.raises(arena.AdmissionRefused, match='missing'):
        arena.check_artifacts(config)


def test_admission_refuses_a_plugin_seat_outside_the_declared_artifacts(tmp_path, monkeypatch):
    monkeypatch.setenv(arena.STRICT_ENV, '0')   # teardown removes what admit() sets
    other = 'plugin:tools.openhex.clone:make:runs/elsewhere'
    config, _ = _dev_config(tmp_path, monkeypatch, specs=[
        ('a', 'ours:random', ['ours:random', other, other]), ('b', 'ours:heuristic', ['ours:random', other, other])])
    with pytest.raises(arena.AdmissionRefused, match='not a declared artifact stem'):
        arena.admit(config)
    assert arena.os.environ.get(arena.STRICT_ENV) == '1'   # set before any check: workers never fall back


def test_admission_record_for_plain_seats(tmp_path, monkeypatch):
    monkeypatch.setenv(arena.STRICT_ENV, '0')   # teardown removes what admit() sets
    config, _ = _dev_config(tmp_path, monkeypatch, specs=[
        ('a', 'ours:random', ['native:random'] * 3), ('b', 'ours:heuristic', ['native:random'] * 3)])
    record = arena.admit(config)
    assert set(record) == {'artifacts', 'policies', 'power'}
    assert record['policies']['native:random'] == {'native': 'random'}
    assert arena.admit({**config, 'role': 'smoke'}) is None


def test_cli_refuses_an_underpowered_ready_dev_config_before_any_game(tmp_path, monkeypatch):
    import openhex_arena as cli
    monkeypatch.setenv(arena.STRICT_ENV, '0')   # teardown removes what admit() sets
    config, _ = _dev_config(tmp_path, monkeypatch, seeds=4)
    path = tmp_path / 'dev.json'
    path.write_text(json.dumps(config))
    out = tmp_path / 'out'
    assert cli.main(['--config', str(path), '--out', str(out)]) == 2
    assert not out.exists()


def test_run_matchup_refuses_an_unadmitted_dev_config():
    config, _ = arena.load_config(DEV)
    with pytest.raises(arena.AdmissionRefused, match='only after admit'):
        arena.run_matchup(config, 'x', config['matchups'][0], admission=None)


def _dev_receipts(config, cand_shares, ctrl_shares, p95=40.0, rejected=0, seal=None):
    seal = seal or {'artifacts': {'clone': {'npz_sha256': 'n'}}, 'policies': {}, 'power': {}}
    out = {}
    for name, shares in (('f1-oh', cand_shares), ('f1-t9', ctrl_shares)):
        r = _receipt(name, shares, opponents=('ours:planner_pv2_tiles_va_t9',) * 3)
        r['config'] = config
        r['seeds'] = config['seeds']
        r['admission'] = seal
        r['think_ms_ours'] = {'n': 10, 'p50': 1.0, 'p95': p95, 'max': p95}
        out[name] = r
    out['f1-oh']['rejected_actions'] = rejected
    return out


def _gate_config(seeds):
    config, _ = arena.load_config(DEV)
    config = dict(config, seeds=[min(seeds), len(seeds)], reported=[])
    return config


def test_verdict_applies_every_gate_check_jointly():
    seeds = list(range(9710000, 9710600))   # identical shares: floored LCB -.0168 > -.02 at 600 seeds
    config = _gate_config(seeds)
    rng = random.Random(8)
    same = {s: rng.choice([0, .25, .5]) for s in seeds}
    ok = arena.verdict(config, _dev_receipts(config, same, same))
    assert ok['verdict'] == 'PASS' and all(ok['gates']['F1']['checks'].values())
    slow = arena.verdict(config, _dev_receipts(config, same, same, p95=2500.0))
    assert slow['verdict'] == 'FAIL' and not slow['gates']['F1']['checks']['p95_ms']
    rejected = arena.verdict(config, _dev_receipts(config, same, same, rejected=1))
    assert rejected['verdict'] == 'FAIL' and not rejected['gates']['F1']['checks']['rejected_actions']
    worse = {s: max(0.0, v - .25) for s, v in same.items()}
    assert arena.verdict(config, _dev_receipts(config, worse, same))['verdict'] == 'FAIL'


def test_dev_pairs_need_matching_sealed_admissions():
    seeds = list(range(9710000, 9710200))
    config = _gate_config(seeds)
    shares = {s: .25 for s in seeds}
    receipts = _dev_receipts(config, shares, shares)
    receipts['f1-t9'] = dict(receipts['f1-t9'], admission={'artifacts': {'clone': {'npz_sha256': 'other'}}})
    with pytest.raises(arena.PairingRefused, match='different pinned artifacts'):
        arena.verdict(config, receipts)
    receipts['f1-t9'].pop('admission')
    with pytest.raises(arena.PairingRefused, match='sealed admission'):
        arena.verdict(config, receipts)
    with pytest.raises(arena.PairingRefused, match='config differs'):
        arena.verdict(dict(config, name='other'), _dev_receipts(config, shares, shares))
