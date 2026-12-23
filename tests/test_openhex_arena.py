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
import os
import random
import sys
import textwrap
from pathlib import Path
from statistics import NormalDist, mean, stdev

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from scripts import arena_watch  # noqa: E402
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


# ------------------------------------------------------------------------------- progress and the stall alarm
def _fake_games(tmp_path, monkeypatch, body, ticks=5):
    """Spawned workers play ``body`` in place of a game: ``seed`` and ``rotation`` in, a result out."""
    (tmp_path / 'fake_games.py').write_text('import os, time\ndef task(args):\n    seed, rotation, *_ = args\n'
                                            + textwrap.indent(textwrap.dedent(body), '    '))
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop('fake_games', None)
    import fake_games
    monkeypatch.setattr(arena, '_task', fake_games.task)
    monkeypatch.setattr(arena_watch, 'PROGRESS_SECONDS', 0.4)
    monkeypatch.setattr(arena_watch, 'STALL_TICKS', ticks)
    return [(s, r, SPECS, 5000) for s in range(70, 80) for r in range(4)]


def test_one_stuck_game_stops_the_arm_while_others_still_finish(tmp_path, monkeypatch, capfd):
    tasks = _fake_games(tmp_path, monkeypatch, """
        (__import__('pathlib').Path(__file__).parent / f'pid-{os.getpid()}').touch()
        while (seed, rotation) == (70, 2):
            pass
        time.sleep(0.3)
        return 'a won', []
    """)
    with pytest.raises(arena_watch.ArenaStalled) as stalled:
        arena_watch.run_games(tasks, 2)
    assert 'ARENA STALLED: 1 of ' in str(stalled.value) and str(stalled.value).endswith('seed/rotation 70/2')
    lines = capfd.readouterr().err.splitlines()
    assert any('of 40 games finished' in line for line in lines) and not any('won' in line for line in lines)
    for pid in tmp_path.glob('pid-*'):                                 # the stuck worker is gone too
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid.name[4:]), 0)


def test_a_stall_leaves_other_processes_of_the_caller_alone(tmp_path, monkeypatch):
    import multiprocessing
    import time
    tasks = _fake_games(tmp_path, monkeypatch, 'time.sleep(60)')
    other = multiprocessing.get_context('spawn').Process(target=time.sleep, args=(1,))

    def stalled(*args):
        other.start()
        raise arena_watch.ArenaStalled('x')
    monkeypatch.setattr(arena_watch, '_watch', stalled)
    with pytest.raises(arena_watch.ArenaStalled):
        arena_watch.run_games(tasks, 2)
    other.join()
    assert other.exitcode == 0


def test_slow_games_are_not_a_stall_and_keep_their_order(tmp_path, monkeypatch, capfd):
    tasks = _fake_games(tmp_path, monkeypatch, 'time.sleep(0.5 if rotation else 0)\nreturn (seed, rotation), []\n')
    assert [row for row, _ in arena_watch.run_games(tasks, 4)] == [t[:2] for t in tasks]
    assert 'games finished' in capfd.readouterr().err and arena_watch.run_games([], 2) == []


def test_a_failed_game_raises_even_while_another_is_stuck(tmp_path, monkeypatch):
    tasks = _fake_games(tmp_path, monkeypatch, """
        while rotation == 0:
            time.sleep(1)
        raise ValueError('bad game')
    """, ticks=10**6)
    with pytest.raises(ValueError, match='bad game'):
        arena_watch.run_games(tasks, 2)


def test_a_stalled_run_exits_4_and_names_the_seeds(tmp_path, monkeypatch, capsys):
    import openhex_arena

    def stalled(*args):
        assert arena.run_games is arena_watch.run_games                # what run_matchup and the canary replay call
        raise arena_watch.ArenaStalled('ARENA STALLED: seed/rotation 7/1')
    plain = arena.run_games
    monkeypatch.setattr(openhex_arena, 'run', stalled)
    assert openhex_arena.main(['--config', 'c.json', '--out', str(tmp_path / 'x'), '--quiet']) == 4
    assert 'ARENA STALLED' in capsys.readouterr().err
    assert arena.run_games is plain


# ------------------------------------------------------------------------------- games on the reference engine
@needs_reference
def test_results_do_not_depend_on_the_worker_count(plugins):
    tasks = [(s, r, SPECS, 5000) for s in (21, 22) for r in range(4)]
    one = arena.run_games(tasks, workers=1)
    three = arena_watch.run_games(tasks, workers=3)                    # also: watching changes no result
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


# ------------------------------------------------------------------------------------------------- DEV admission
DEV = ROOT / 'experiments' / 'openhex-tuned-dev.json'


def _served_binding(monkeypatch):
    """The real served economic binding on the Python engine; on a Cython build without a local bind (CI's native
    job) the committed checkpoint stands in for it, so admission tests run on both engines."""
    from catan_ai.engine import BACKEND
    from catan_ai.parameter_planner import SERVED_CHECKPOINT
    monkeypatch.setenv(arena.ECONOMIC_ENV, '')   # registered, so teardown restores what admit() clears/selects
    monkeypatch.delenv(arena.ECONOMIC_ENV)
    if BACKEND == 'cython':
        binding = {'backend': 'cython-test', 'checkpoint': 'checkpoints/planner_parameter.json',
                   'model_hash': hashlib.sha256(SERVED_CHECKPOINT.read_bytes()).hexdigest()}
        monkeypatch.setattr(arena, 'served_economic_binding', lambda: binding)
        monkeypatch.setattr('catan_ai.local_checkpoint.CYTHON_PARAMETER_CHECKPOINT', Path('/nonexistent/cython.json'))
    return arena.served_economic_binding()


def _dev_config(tmp_path, monkeypatch, seeds=1500, specs=None, status='ready'):
    """A ready DEV config like openhex-tuned-dev, with its one artifact as fake files under ``tmp_path``."""
    _served_binding(monkeypatch)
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
    assert config['role'] == arena.DEV_ROLE and config['status'] in ('predeclared', 'ready')  # launch flips only status
    assert [g['field'] for g in config['gates']] == ['F1']
    gate = config['gates'][0]
    assert (gate['min_point'], gate['min_lcb'], gate['max_rejected']) == (.03, 0.0, 0) and gate['max_p95_ms'] == 2000
    assert {m['name'] for m in config['matchups']} == {'f1-oh', 'f1-oh-e', 'f1-oh-t', 'f1-oh-a', 'f1-t9'}
    assert all(m['opponents'] == ['ours:planner_pv2_tiles_va_t9'] * 3 for m in config['matchups'])
    assert {r['candidate'] for r in config['reported']} == {'f1-oh-e', 'f1-oh-t', 'f1-oh-a'}
    power = arena.check_power(config)
    assert power['joint'] >= config['power']['power'] and power['seeds'] == 200
    smoke, _ = arena.load_config(ROOT / 'experiments' / 'openhex-tuned-smoke.json')
    assert 'gates' not in smoke and smoke.get('role') != arena.DEV_ROLE and smoke['seeds'][0] != config['seeds'][0]


def test_a_predeclared_dev_copy_is_refused_before_any_game(tmp_path):
    from scripts import openhex_arena as cli
    data = json.loads(DEV.read_text())
    data['status'] = 'predeclared'
    copy = tmp_path / 'dev.json'
    copy.write_text(json.dumps(data))
    assert cli.run(copy, tmp_path / 'out', 1, (0, 1), None, True) == 2
    assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('seeds', [1, 127, 150])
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
    assert set(record) == {'artifacts', 'economic', 'policies', 'power'}
    assert record['policies']['native:random'] == {'native': 'random'}
    assert arena.admit({**config, 'role': 'smoke'}) is None


def test_admission_seals_a_placement_net_next_to_the_value_net(tmp_path, monkeypatch):
    """P1 seats carry two pinned nets (play value net, setup placement net); admission seals both."""
    from types import SimpleNamespace
    monkeypatch.setenv(arena.STRICT_ENV, '0')   # teardown removes what admit() sets
    config, _ = _dev_config(tmp_path, monkeypatch, specs=[
        ('a', 'ours:p1_like', ['native:random'] * 3), ('b', 'ours:t9_like', ['native:random'] * 3)])
    nets = {'p1_like': ('v' * 64, 's' * 64), 't9_like': ('v' * 64, None)}

    def fake(name, seed):
        value, setup = nets[name]
        policy = SimpleNamespace(net=SimpleNamespace(meta={'npz_sha256': value}), model_hash=None)
        if setup:
            policy.setup_net = SimpleNamespace(meta={'npz_sha256': setup})
        return policy
    monkeypatch.setattr('catan_ai.bots.make_policy', fake)
    record = arena.admit(config)
    assert record['policies']['ours:p1_like'] == {'policy': 'p1_like', 'value_npz_sha256': 'v' * 64,
                                                  'setup_npz_sha256': 's' * 64, 'model_hash': None}
    assert 'setup_npz_sha256' not in record['policies']['ours:t9_like']


def test_cli_refuses_an_underpowered_ready_dev_config_before_any_game(tmp_path, monkeypatch):
    from scripts import openhex_arena as cli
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


def _dev_receipt(config, name, shares, p95=40.0, seal=None):
    """A synthetic receipt of the declared matchup ``name``, sealed and seated as the arena writes it."""
    m = next(m for m in config['matchups'] if m['name'] == name)
    r = _receipt(m['candidate'], shares, opponents=m['opponents'])
    r['matchup'] = {'name': name, 'candidate': m['candidate'], 'opponents': list(m['opponents'])}
    for row in r['per_game']:
        row['seats'] = arena.seat_assignment([m['candidate'], *m['opponents']], row['rotation'])
    r['config'], r['seeds'] = config, config['seeds']
    r['admission'] = seal or {'artifacts': {'clone': {'npz_sha256': 'n'}}, 'policies': {}, 'power': {}}
    r['think_ms_ours'] = {'n': 10, 'p50': 1.0, 'p95': p95, 'max': p95}
    return r


def _dev_receipts(config, cand_shares, ctrl_shares, p95=40.0, rejected=0, seal=None):
    out = {'f1-oh': _dev_receipt(config, 'f1-oh', cand_shares, p95, seal),
           'f1-t9': _dev_receipt(config, 'f1-t9', ctrl_shares, p95, seal)}
    out['f1-oh']['rejected_actions'] = rejected
    return out


def _gate_config(seeds):
    config, _ = arena.load_config(DEV)
    config = dict(config, seeds=[min(seeds), len(seeds)], reported=[])
    return config


def test_verdict_applies_every_gate_check_jointly():
    seeds = list(range(9710000, 9710600))
    config = _gate_config(seeds)
    rng = random.Random(8)
    ctrl = {s: rng.choice([0, .25, .5]) for s in seeds}
    better = {s: v + (.25 if i % 4 == 0 else 0) for i, (s, v) in enumerate(ctrl.items())}   # +6.25 pp
    ok = arena.verdict(config, _dev_receipts(config, better, ctrl))
    assert ok['verdict'] == 'PASS' and all(ok['gates']['F1']['checks'].values())
    slow = arena.verdict(config, _dev_receipts(config, better, ctrl, p95=2500.0))
    assert slow['verdict'] == 'FAIL' and not slow['gates']['F1']['checks']['p95_ms']
    rejected = arena.verdict(config, _dev_receipts(config, better, ctrl, rejected=1))
    assert rejected['verdict'] == 'FAIL' and not rejected['gates']['F1']['checks']['rejected_actions']
    small = {s: v + (.25 if i % 10 == 0 else 0) for i, (s, v) in enumerate(ctrl.items())}    # +2.5 pp < +3 pp
    out = arena.verdict(config, _dev_receipts(config, small, ctrl))
    assert out['verdict'] == 'FAIL' and not out['gates']['F1']['checks']['point'] and out['gates']['F1']['checks']['lcb']
    assert arena.verdict(config, _dev_receipts(config, ctrl, ctrl))['verdict'] == 'FAIL'


def test_dev_pairs_need_matching_sealed_admissions():
    seeds = list(range(9710000, 9710200))
    config = _gate_config(seeds)
    shares = {s: .25 for s in seeds}
    receipts = _dev_receipts(config, shares, shares)
    receipts['f1-t9'] = dict(receipts['f1-t9'], admission={'artifacts': {'clone': {'npz_sha256': 'other'}}})
    with pytest.raises(arena.PairingRefused, match='different admissions'):
        arena.pair(receipts['f1-oh'], receipts['f1-t9'])
    with pytest.raises(arena.PairingRefused, match='share one sealed admission'):
        arena.verdict(config, receipts)
    receipts['f1-t9'].pop('admission')
    with pytest.raises(arena.PairingRefused, match='sealed admission'):
        arena.verdict(config, receipts)
    with pytest.raises(arena.PairingRefused, match='config differs'):
        arena.verdict(dict(config, name='other'), _dev_receipts(config, shares, shares))


# Regressions for Codex HOLD @768e972: a receipt of one arm must never be credited to another.
def _strong_pair(n=600):
    seeds = list(range(9710000, 9710000 + n))
    config = _gate_config(seeds)
    rng = random.Random(8)
    ctrl = {s: rng.choice([0, .25, .5]) for s in seeds}
    better = {s: v + (.25 if i % 4 == 0 else 0) for i, (s, v) in enumerate(ctrl.items())}
    return config, ctrl, better


def test_verdict_refuses_another_arm_filed_under_the_gated_key():
    config, ctrl, better = _strong_pair()
    receipts = {'f1-oh': _dev_receipt(config, 'f1-oh-e', better), 'f1-t9': _dev_receipt(config, 'f1-t9', ctrl)}
    with pytest.raises(arena.PairingRefused, match="filed as 'f1-oh'"):
        arena.verdict(config, receipts)


def test_verdict_refuses_another_arm_relabelled_as_the_gated_matchup():
    config, ctrl, better = _strong_pair()
    forged = _dev_receipt(config, 'f1-oh-e', better)
    forged['matchup'] = dict(forged['matchup'], name='f1-oh')   # the expansion-only arm's specs under 'f1-oh'
    with pytest.raises(arena.PairingRefused, match='differs from the declared'):
        arena.verdict(config, {'f1-oh': forged, 'f1-t9': _dev_receipt(config, 'f1-t9', ctrl)})
    forged['matchup'] = {'name': 'f1-oh', 'candidate': 'ours:planner_pv2_tiles_va_t9_oh',
                         'opponents': ['ours:planner_pv2_tiles_va_t9'] * 3}   # matchup rewritten, rows still oh_e
    with pytest.raises(arena.PairingRefused, match='not the declared matchup'):
        arena.verdict(config, {'f1-oh': forged, 'f1-t9': _dev_receipt(config, 'f1-t9', ctrl)})


def test_verdict_refuses_swapped_candidate_and_control():
    config, ctrl, better = _strong_pair()
    good = _dev_receipts(config, better, ctrl)
    assert arena.verdict(config, good)['verdict'] == 'PASS'
    with pytest.raises(arena.PairingRefused, match='filed as'):
        arena.verdict(config, {'f1-oh': good['f1-t9'], 'f1-t9': good['f1-oh']})
    with pytest.raises(arena.PairingRefused, match='same declared matchup'):
        arena.pair(good['f1-oh'], good['f1-oh'])


def test_dev_pair_refuses_a_matchup_or_seed_block_outside_the_declaration():
    config, ctrl, better = _strong_pair()
    good = _dev_receipts(config, better, ctrl)
    stray = copy.deepcopy(good['f1-oh'])
    stray['matchup']['name'] = 'f1-oh-x'
    with pytest.raises(arena.PairingRefused, match='not in the declaration'):
        arena.pair(stray, good['f1-t9'])
    shifted = copy.deepcopy(good['f1-oh'])
    shifted['config'] = dict(config, seeds=[9720000, 600])
    with pytest.raises(arena.PairingRefused, match='seed block'):
        arena.pair(shifted, good['f1-t9'])


def test_a_gate_cannot_pair_a_matchup_with_itself():
    config, _ = arena.load_config(DEV)
    config['gates'] = [dict(config['gates'][0], control='f1-oh')]
    with pytest.raises(ValueError, match='same matchup'):
        arena.validate_config(config)


# Regressions for Codex HOLD @014c718: one economic (fitted) checkpoint per DEV screen, sealed and compared.
def _alternative_economic_checkpoint(tmp_path):
    """A second checkpoint bound to the same source revision (it loads), with different weights."""
    from catan_ai.parameter_planner import SERVED_CHECKPOINT, load_parameters
    data = json.loads(SERVED_CHECKPOINT.read_text())
    data['weights'] = [w * (1 + 1e-6) for w in data['weights']]
    path = tmp_path / 'planner_parameter.alt.json'
    path.write_text(json.dumps(data, indent=1) + '\n')
    _, served, _ = load_parameters(SERVED_CHECKPOINT)
    _, alt, _ = load_parameters(path)
    assert alt != served
    return path


@pytest.mark.skipif(__import__('catan_ai.engine', fromlist=['BACKEND']).BACKEND != 'python',
                    reason='the committed economic checkpoint is bound to the pure-Python engine (Cython binds locally)')
def test_admission_refuses_a_second_source_bound_economic_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv(arena.STRICT_ENV, '0')
    config, _ = _dev_config(tmp_path, monkeypatch, specs=[
        ('a', 'ours:planner_parameter', ['native:random'] * 3), ('b', 'ours:heuristic', ['native:random'] * 3)])
    monkeypatch.setenv(arena.ECONOMIC_ENV, str(_alternative_economic_checkpoint(tmp_path)))
    with pytest.raises(arena.AdmissionRefused, match='not the served economic binding'):
        arena.admit(config)


@pytest.mark.skipif(__import__('catan_ai.engine', fromlist=['BACKEND']).BACKEND != 'python',
                    reason='the committed economic checkpoint is bound to the pure-Python engine (Cython binds locally)')
def test_admission_seals_each_seats_economic_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv(arena.STRICT_ENV, '0')
    config, _ = _dev_config(tmp_path, monkeypatch, specs=[
        ('a', 'ours:planner_parameter', ['native:random'] * 3), ('b', 'ours:heuristic', ['native:random'] * 3)])
    binding = arena.served_economic_binding()
    monkeypatch.setenv(arena.ECONOMIC_ENV, str(ROOT / binding['checkpoint']))   # the served binding itself is fine
    record = arena.admit(config)
    assert record['economic'] == binding
    assert record['policies']['ours:planner_parameter']['model_hash'] == binding['model_hash']
    assert record['policies']['ours:heuristic']['model_hash'] is None


def test_pairing_refuses_receipts_sealed_with_different_economic_checkpoints():
    config, ctrl, better = _strong_pair()
    seal = {'artifacts': {'clone': {'npz_sha256': 'n'}}, 'economic': {'model_hash': 'a' * 64},
            'policies': {'ours:planner_pv2_tiles_va_t9': {'model_hash': 'a' * 64}}, 'power': {}}
    other = copy.deepcopy(seal)
    other['policies']['ours:planner_pv2_tiles_va_t9']['model_hash'] = 'b' * 64
    cand = _dev_receipt(config, 'f1-oh', better, seal=seal)
    assert arena.verdict(config, {'f1-oh': cand, 'f1-t9': _dev_receipt(config, 'f1-t9', ctrl, seal=seal)})[
        'verdict'] == 'PASS'
    ctrl_other = _dev_receipt(config, 'f1-t9', ctrl, seal=other)
    with pytest.raises(arena.PairingRefused, match="different admissions.*policies"):
        arena.pair(cand, ctrl_other)
    with pytest.raises(arena.PairingRefused, match='share one sealed admission'):
        arena.verdict(config, {'f1-oh': cand, 'f1-t9': ctrl_other})


# Codex HOLD @f8a2e6c: admission must accept the Cython launcher's parity-bound economic checkpoint.
def _fresh_cython_bind():
    """True when this process runs the Cython engine with a local bind receipt for the committed checkpoint."""
    from catan_ai.engine import BACKEND
    from catan_ai.local_checkpoint import CYTHON_PARAMETER_CHECKPOINT
    from catan_ai.parameter_planner import SERVED_CHECKPOINT
    receipt = Path(CYTHON_PARAMETER_CHECKPOINT).with_suffix('.receipt.json')
    if BACKEND != 'cython' or not receipt.exists():
        return False
    committed = hashlib.sha256(SERVED_CHECKPOINT.read_bytes()).hexdigest()
    return json.loads(receipt.read_text()).get('python_checkpoint_sha256') == committed


needs_cython_bind = pytest.mark.skipif(not _fresh_cython_bind(), reason='needs CATAN_ENGINE=cython and a fresh local '
                                       'bind (scripts/cython_run.py or scripts/bind_cython_checkpoint.py)')


@needs_cython_bind
def test_cython_admission_accepts_the_parity_bound_economic_checkpoint(tmp_path, monkeypatch):
    from catan_ai.local_checkpoint import CYTHON_PARAMETER_CHECKPOINT
    from catan_ai.parameter_planner import SERVED_CHECKPOINT, load_parameters
    monkeypatch.setenv(arena.STRICT_ENV, '0')
    monkeypatch.setenv(arena.ECONOMIC_ENV, '')
    monkeypatch.delenv(arena.ECONOMIC_ENV)
    binding = arena.served_economic_binding()
    weights, local, _ = load_parameters(CYTHON_PARAMETER_CHECKPOINT)
    assert binding['backend'] == 'cython' and binding['model_hash'] == local
    assert binding['python_checkpoint_sha256'] == hashlib.sha256(SERVED_CHECKPOINT.read_bytes()).hexdigest()
    assert list(weights) == json.loads(SERVED_CHECKPOINT.read_text())['weights']
    with pytest.raises(ValueError, match='source mismatch'):
        load_parameters(SERVED_CHECKPOINT)   # the committed checkpoint is Python-bound: hashed, never loaded here
    monkeypatch.setattr(arena, 'ROOT', tmp_path)
    config = json.loads(DEV.read_text())
    config.update(status='ready', seeds=[9710000, 1500], artifacts={}, reported=[], matchups=[
        {'name': 'a', 'candidate': 'ours:planner_parameter', 'opponents': ['native:random'] * 3},
        {'name': 'b', 'candidate': 'ours:planner_offer_accept', 'opponents': ['native:random'] * 3}])
    config['gates'] = [dict(config['gates'][0], candidate='a', control='b')]
    record = arena.admit(config)
    assert record['economic'] == binding
    assert {record['policies'][s]['model_hash'] for s in ('ours:planner_parameter', 'ours:planner_offer_accept')} \
        == {local}


@needs_cython_bind
def test_cython_admission_refuses_a_stale_or_foreign_bind(tmp_path, monkeypatch):
    from catan_ai import local_checkpoint
    src = Path(local_checkpoint.CYTHON_PARAMETER_CHECKPOINT)
    copy_path = tmp_path / 'planner_parameter.cython.json'
    copy_path.write_bytes(src.read_bytes())
    receipt = json.loads(src.with_suffix('.receipt.json').read_text())
    receipt['checkpoint'] = str(copy_path)
    monkeypatch.setattr(local_checkpoint, 'CYTHON_PARAMETER_CHECKPOINT', copy_path)
    copy_path.with_suffix('.receipt.json').write_text(json.dumps(receipt))
    assert arena.served_economic_binding()['model_hash'] == receipt['checkpoint_sha256']
    copy_path.with_suffix('.receipt.json').write_text(json.dumps(dict(receipt, python_checkpoint_sha256='0' * 64)))
    with pytest.raises(arena.AdmissionRefused, match='not parity-bound'):
        arena.served_economic_binding()
    copy_path.with_suffix('.receipt.json').unlink()
    with pytest.raises(arena.AdmissionRefused, match='no Cython-bound'):
        arena.served_economic_binding()


# Gates outside the multiplicity family (scripts/openhex_arena; tools/openhex/arena.py is pinned) and the verdict
# CLI's slimmed receipts (combo-r20-gs).
def _outside_config(seeds, n):
    """openhex-tuned-dev's gate as a family of 3 (alpha .05/3) plus F1-ni outside it: LCB > -0.5 pp at alpha .05."""
    config = _gate_config(seeds)
    (g,) = config['gates']
    fam = dict(g, min_lcb=0.0, min_point=0.0, alternative=0.007, planning_sigma=.248)
    ni = dict(g, field='F1-ni', min_lcb=-0.005, min_point=None, alpha=0.05, alternative=0.0, planning_sigma=.248)
    return dict(config, seeds=[min(seeds), n], multiplicity=3, gates=[fam], gates_outside_family=[ni],
                analysis={'alpha': .05 / 3, 'variance_floor': .25})


def test_outside_family_gate_is_judged_at_its_own_alpha_and_never_enters_the_family_verdict():
    sys.path.insert(0, str(ROOT / 'scripts'))
    import openhex_arena
    seeds = list(range(9710000, 9710600))
    config = _outside_config(seeds, len(seeds))
    rng = random.Random(8)
    ctrl = {s: rng.choice([0, .25, .5]) for s in seeds}
    cand = {s: v + (.25 if i % 40 == 0 else 0) for i, (s, v) in enumerate(ctrl.items())}   # +0.625 pp
    receipts = _dev_receipts(config, cand, ctrl)
    family = arena.verdict(config, receipts)
    out = openhex_arena.outside_family_verdict(config, receipts)
    diffs = [cand[s] - ctrl[s] for s in seeds]
    point, se = mean(diffs), max(.25, stdev(diffs)) / math.sqrt(len(seeds))
    assert family['gates']['F1']['lcb'] == pytest.approx(point - NormalDist().inv_cdf(1 - .05 / 3) * se, abs=1e-5)
    assert out['F1-ni']['lcb'] == pytest.approx(point - NormalDist().inv_cdf(.95) * se, abs=1e-5)
    assert set(family['gates']) == {'F1'} and out['F1-ni']['alpha'] == .05
    assert out['F1-ni']['pass'] == (out['F1-ni']['lcb'] > -0.005) and out['F1-ni']['checks']['point']
    assert receipts['f1-oh']['config']['analysis']['alpha'] == .05 / 3   # the views never touch the receipts
    worse = {s: v - (.25 if i % 8 == 0 else 0) for i, (s, v) in enumerate(ctrl.items())}    # -3.1 pp
    bad = openhex_arena.outside_family_verdict(config, _dev_receipts(config, worse, ctrl))
    assert not bad['F1-ni']['pass'] and not bad['F1-ni']['checks']['lcb']
    slow = openhex_arena.outside_family_verdict(config, _dev_receipts(config, cand, ctrl, p95=2500.0, rejected=1))
    assert not slow['F1-ni']['checks']['p95_ms'] and not slow['F1-ni']['checks']['rejected_actions']
    with pytest.raises(arena.PairingRefused, match='missing'):
        openhex_arena.outside_family_verdict(config, {'f1-oh': receipts['f1-oh']})


def test_outside_family_gate_is_validated_and_powered_on_its_own():
    sys.path.insert(0, str(ROOT / 'scripts'))
    import openhex_arena
    from catan_ai.power import family_pass_probability
    seeds = list(range(9710000, 9710600))
    config = _outside_config(seeds, 16384)
    got = openhex_arena.check_outside_family_power(config)
    want = family_pass_probability(0.0, .248, 16384, {'minimum_paired_win_lift': -1.0, 'minimum_paired_lcb': -0.005},
                                   'paired_normal', 1, .25, 1)
    assert got == {'F1-ni': {'alpha': .05, 'pass_probability': round(want[0], 4), 'point_threshold': round(want[2], 5)}}
    with pytest.raises(arena.AdmissionRefused, match='underpowered.*F1-ni'):
        openhex_arena.check_outside_family_power(dict(config, seeds=[9710000, 15360]))
    assert openhex_arena.check_outside_family_power(_gate_config(seeds)) == {}
    for change, match in (({'alpha': 0.051}, 'alpha'), ({'alpha': True}, 'alpha'), ({'control': 'f1-oh'}, 'two'),
                          ({'candidate': 'nope'}, 'two'), ({'field': 'F1'}, 'duplicate')):
        broken = dict(config, gates_outside_family=[dict(config['gates_outside_family'][0], **change)])
        with pytest.raises(arena.AdmissionRefused, match=match):
            openhex_arena.outside_family_gates(broken)
    no_alpha = {k: v for k, v in config['gates_outside_family'][0].items() if k != 'alpha'}
    with pytest.raises(arena.AdmissionRefused, match='missing'):
        openhex_arena.outside_family_gates(dict(config, gates_outside_family=[no_alpha]))
    with pytest.raises(arena.AdmissionRefused, match='DEV'):
        openhex_arena.outside_family_gates(dict(config, role='calibration'))


def test_verdict_cli_drops_only_the_diagnostics_it_never_reads():
    sys.path.insert(0, str(ROOT / 'scripts'))
    import openhex_arena
    config, ctrl, better = _strong_pair()
    receipts = _dev_receipts(config, better, ctrl)
    for r in receipts.values():
        for row in r['per_game']:
            row['diagnostics'] = [[{'decision': 'x'}]] * 4
            row['plugin_diagnostics'] = {'0': {'runtime': {}}}
    full = arena.verdict(config, copy.deepcopy(receipts))
    slim = {n: openhex_arena._slim(r) for n, r in receipts.items()}
    assert not any(k in row for r in slim.values() for row in r['per_game'] for k in openhex_arena.VERDICT_UNUSED_ROW_KEYS)
    assert arena.verdict(config, slim) == full


def test_verdict_cli_refuses_a_summary_that_hides_per_game_rejections(tmp_path):
    """Codex HOLD on #636 @ff7c116: per_game rejected [1,0,0,0] and unhealthy 1 with the summary's rejected_actions
    left at 0 passed both the family and the outside-family gate; the CLI now cross-checks the totals first."""
    sys.path.insert(0, str(ROOT / 'scripts'))
    import openhex_arena
    seeds = list(range(9710000, 9710600))
    config = _outside_config(seeds, len(seeds))
    cfg_path = tmp_path / 'dev.json'
    cfg_path.write_text(json.dumps(config))
    config = arena.load_config(cfg_path)[0]
    receipts = _dev_receipts(config, {s: .5 for s in seeds}, {s: .25 for s in seeds})

    def run(name):
        out = tmp_path / name
        out.mkdir()
        for n, r in receipts.items():
            (out / f'{n}.json').write_text(json.dumps(r))
        return openhex_arena.main(['--verdict', str(cfg_path), str(out), '--out', str(out / 'verdict.json')])
    assert run('clean') == 0
    verdict_ok = json.loads((tmp_path / 'clean' / 'verdict.json').read_text())
    assert verdict_ok['verdict'] == 'PASS' and verdict_ok['gates_outside_family']['F1-ni']['pass']
    bad = receipts['f1-oh']
    bad['per_game'][0]['rejected'] = [1, 0, 0, 0]
    bad['unhealthy'] = 1
    assert bad['rejected_actions'] == 0
    assert run('hidden') == 2 and not (tmp_path / 'hidden' / 'verdict.json').exists()
    with pytest.raises(arena.PairingRefused, match='rejected_actions'):
        openhex_arena.check_totals(bad, 'f1-oh')
    bad['rejected_actions'] = 1
    assert openhex_arena.check_totals(bad, 'f1-oh') is bad
