"""Shared control bank (scripts/control_bank.py, scripts/openhex_arena.py ``control_bank``): an identity mismatch, a
missing seed, a tampered bank and a differing canary all refuse; a verdict against banked controls equals the verdict
against the same controls played fresh; and a banked control replays bit-identically from real arena games.

Synthetic receipts need no engine; the replay test plays the pinned reference engine with cheap seats
(``ours:heuristic``, ``ours:random``, native random bots) and skips when ``runs/external/openhex`` is absent.
"""
import copy
import hashlib
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from scripts import control_bank as cb  # noqa: E402
from scripts import openhex_arena  # noqa: E402
from tools.openhex import arena  # noqa: E402
from tools.openhex.client import REFERENCE  # noqa: E402

needs_reference = pytest.mark.skipif(not (REFERENCE / 'openhex' / 'engine.py').exists(),
                                     reason='runs/external/openhex absent (scripts/openhex_build.py)')

DEV = ROOT / 'experiments' / 'openhex-tuned-dev.json'
SEAL = {'artifacts': {'clone': {'stem': 'runs/clone', 'npz_sha256': 'n', 'meta_sha256': 'm'}},
        'economic': {'backend': 'cython', 'model_hash': 'e' * 64},
        'policies': {'ours:planner_pv2_tiles_va_t9': {'policy': 'planner_pv2_tiles_va_t9', 'model_hash': 'e' * 64}},
        'power': {'seeds': 600}}


def _rows(specs, shares, seed_salt=0):
    rows = []
    for seed, share in shares.items():
        wins = round(4 * share)
        for r in range(4):
            won = r < wins
            rows.append({'seed': seed, 'rotation': r, 'candidate_position': r, 'candidate_won': won, 'healthy': True,
                         'truncated': False, 'crash': None, 'winner_position': r if won else (r + 1) % 4,
                         'turns': 80 + (seed + seed_salt) % 7, 'actions': 500, 'vp': [10, 7, 6, 5],
                         'turn_order': ['blue', 'red', 'orange', 'white'], 'seats': arena.seat_assignment(specs, r),
                         'winner_spec': None, 'rejected': [0] * 4, 'bridge_errors': [0] * 4, 'fallbacks': [0] * 4,
                         'defaults': [0] * 4, 'audit_failures': 0, 'decisions_ours': 100, 'reply_fallbacks': [0] * 4,
                         'action_trace_sha256': hashlib.sha256(f'{seed}-{r}-{seed_salt}'.encode()).hexdigest(),
                         'seconds': 1.0, 'diagnostics': [[], [], [], []]})
    return rows


def _receipt(config, name, shares, seal=SEAL, p95=40.0, salt=0):
    """A synthetic sealed DEV receipt of the declared matchup ``name``, shaped as run_matchup writes it."""
    m = next(m for m in config['matchups'] if m['name'] == name)
    rows = _rows([m['candidate'], *m['opponents']], shares, salt)
    r = {'kind': 'openhex-arena', 'schema': arena.SCHEMA, 'config': config, 'config_sha256': 'c' * 64,
         'matchup': {'name': name, 'candidate': m['candidate'], 'opponents': list(m['opponents'])},
         'seeds': config['seeds'], 'shard': [0, 1], 'source': {'head': 'a' * 40, 'dirty': False},
         'engine_backend': 'cython', 'openhex': {'commit': 'o'}, 'state_copy': 'typed-v1', 'python_hash_seed': '0',
         'ladder_config': {'victory_points': 10}, 'max_actions': 5000, 'admission': copy.deepcopy(seal),
         'think_ms_ours': {'n': 10, 'p50': 1.0, 'p95': p95, 'max': p95}, 'per_game': rows}
    r.update(arena.summarize(rows))
    return r


def _config(first, count, name='screen'):
    config, _ = arena.load_config(DEV)
    return dict(config, name=name, seeds=[first, count], reported=[])


def _shares(seeds, rng):
    return {s: rng.choice([0, .25, .5]) for s in seeds}


@pytest.fixture
def world(tmp_path):
    """A sealed bank of the f1-t9 control over 900 seeds (from a past screen), and a 600-seed banked screen on its head."""
    rng = random.Random(11)
    past = _config(9710000, 900, name='past-screen')
    ctrl = _shares(range(9710000, 9710900), rng)
    source = _receipt(past, 'f1-t9', ctrl)
    raw = json.dumps(source).encode()
    bank = cb.build([('runs/past/f1-t9.json', source, hashlib.sha256(raw).hexdigest())], 'test-bank', max_screens=3)
    path = tmp_path / 'bank.json'
    path.write_text(json.dumps(bank))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    screen = _config(9710000, 600)
    screen['control_bank'] = {'path': str(path), 'sha256': sha, 'control': 'f1-t9', 'canary_seeds': 32,
                              'max_screens': 3, 'use': 1}
    return {'bank': bank, 'path': path, 'sha': sha, 'screen': screen, 'ctrl': ctrl, 'past': past}


def _canary(world, config_sha, admission=SEAL, tamper=False):
    block, bank = world['screen']['control_bank'], world['bank']
    control = next(m for m in world['screen']['matchups'] if m['name'] == 'f1-t9')
    first, count = world['screen']['seeds']
    seeds = cb.canary_seeds(config_sha, list(range(first, first + count)), block['canary_seeds'])
    rows = copy.deepcopy(cb.lookup(bank, seeds))
    if tamper:
        rows[5]['vp'] = [9, 10, 6, 5]
    return {'kind': cb.CANARY_KIND, 'config_sha256': config_sha, 'bank_sha256': block['sha256'],
            'matchup': {'name': 'f1-t9', 'candidate': control['candidate'], 'opponents': list(control['opponents'])},
            'seeds': seeds, 'source': {'head': 'a' * 40, 'dirty': False},
            'openhex': {'commit': 'o'}, 'engine_backend': 'cython', 'admission': copy.deepcopy(admission),
            'per_game': rows}


# ------------------------------------------------------------------------------------------------- refusals
def test_an_identity_mismatch_is_a_bank_miss(world):
    block, bank = cb.open_bank(world['screen'])
    control = next(m for m in world['screen']['matchups'] if m['name'] == 'f1-t9')
    cand = _receipt(world['screen'], 'f1-oh', _shares(range(9710000, 9710600), random.Random(2)))
    assert cb.banked_receipt(bank, block, cand, control)['games'] == 2400
    changes = {
        'economic': lambda r: r['admission']['economic'].update(model_hash='f' * 64),
        'seats': lambda r: r['admission']['policies']['ours:planner_pv2_tiles_va_t9'].update(value_npz_sha256='v'),
        'artifacts[runs/clone]': lambda r: r['admission']['artifacts']['clone'].update(npz_sha256='other'),
        'tiles': lambda r: r['admission'].update(tiles={'tiles_dtype': 'float32', 'tiles_accel': True,
                                                        'tiles_binary_sha256': 'b', 'identities': {}}),
        'engine_backend': lambda r: r.update(engine_backend='python'),
        'max_actions': lambda r: r.update(max_actions=4000),
        'openhex': lambda r: r.update(openhex={'commit': 'other'}),
    }
    for field, change in changes.items():
        other = copy.deepcopy(cand)
        change(other)
        with pytest.raises(cb.BankRefused, match=rf'bank miss.*{field.split("[")[0]}'):
            cb.banked_receipt(bank, block, other, control)
    # A screen may declare more artifacts (its candidate's), never fewer or different banked ones.
    more = copy.deepcopy(cand)
    more['admission']['artifacts']['cand'] = {'stem': 'runs/cand', 'npz_sha256': 'x', 'meta_sha256': 'y'}
    assert cb.banked_receipt(bank, block, more, control)['games'] == 2400
    # Other control seats than the bank's refuse when the bank is opened, before any game.
    swapped = copy.deepcopy(world['screen'])
    swapped['matchups'] = [dict(m, opponents=['native:random'] * 3) if m['name'] == 'f1-t9' else m
                           for m in swapped['matchups']]
    with pytest.raises(cb.BankRefused, match='bank miss'):
        cb.open_bank(swapped)


def test_missing_seeds_refuse(world):
    with pytest.raises(cb.BankRefused, match='lacks 1 of 2 seeds'):
        cb.lookup(world['bank'], [9710899, 9710900])
    beyond = dict(world['screen'], seeds=[9710000, 1000])   # 100 seeds past the bank
    with pytest.raises(cb.BankRefused, match='lacks 100 of 1000 seeds'):
        cb.open_bank(beyond)
    inside = dict(world['screen'], seeds=[9710100, 600])    # held, but not the bank's head: a chosen sub-block
    with pytest.raises(cb.BankRefused, match='starts at the bank'):
        cb.open_bank(inside)


def test_a_tampered_bank_refuses(world):
    path, sha = world['path'], world['sha']
    assert cb.load(path, sha)['name'] == 'test-bank'
    bank = json.loads(path.read_text())
    bank['rows'][0]['candidate_won'] = not bank['rows'][0]['candidate_won']
    path.write_text(json.dumps(bank))
    with pytest.raises(cb.BankRefused, match='not the pinned'):
        cb.load(path, sha)
    # Re-pinning the edited file does not help: the content no longer matches its seal.
    with pytest.raises(cb.BankRefused, match='does not match its seal'):
        cb.load(path, hashlib.sha256(path.read_bytes()).hexdigest())
    unsealed = dict(json.loads(path.read_text()), status='RUNNING')
    path.write_text(json.dumps(unsealed))
    with pytest.raises(cb.BankRefused, match='not a sealed'):
        cb.load(path, hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(cb.BankRefused, match='missing'):
        cb.load(path.with_name('absent.json'), sha)


def test_build_refuses_differing_identities_and_nondeterministic_duplicates():
    rng = random.Random(3)
    past = _config(9710000, 200)
    a = _receipt(past, 'f1-t9', _shares(range(9710000, 9710200), rng))
    other_seal = copy.deepcopy(SEAL)
    other_seal['economic']['model_hash'] = 'f' * 64
    b = _receipt(past, 'f1-t9', _shares(range(9710000, 9710200), rng), seal=other_seal)
    with pytest.raises(cb.BankRefused, match='identity differs'):
        cb.build([('a', a, 'x'), ('b', b, 'y')], 'bad')
    same_games = _receipt(past, 'f1-t9', {s: .25 for s in range(9710000, 9710200)})
    changed = _receipt(past, 'f1-t9', {s: .25 for s in range(9710000, 9710200)}, salt=1)   # other trace hashes
    with pytest.raises(cb.BankRefused, match='not deterministic'):
        cb.build([('a', same_games, 'x'), ('b', changed, 'y')], 'bad')
    assert cb.build([('a', same_games, 'x'), ('b', copy.deepcopy(same_games), 'y')], 'ok')['games'] == 800
    dirty = copy.deepcopy(a)
    dirty['source']['dirty'] = True
    with pytest.raises(cb.BankRefused, match='dirty'):
        cb.build([('d', dirty, 'x')], 'bad')


def test_the_plan_is_validated(world):
    base = world['screen']
    for change, match in ((dict(canary_seeds=8), 'canary_seeds'), (dict(use=4), 'outside 1..max_screens'),
                          (dict(control='f1-oh'), 'never the candidate'), (dict(control='nope'), 'not a declared')):
        with pytest.raises(cb.BankRefused, match=match):
            cb.plan(dict(base, control_bank=dict(base['control_bank'], **change)))
    with pytest.raises(cb.BankRefused, match='max_screens 2'):
        cb.open_bank(dict(base, control_bank=dict(base['control_bank'], max_screens=2, use=1)))
    with pytest.raises(cb.BankRefused, match='DEV declarations only'):
        cb.plan(dict(base, role='report'))


# ------------------------------------------------------------------------------------------------- banked == fresh
def test_banked_verdict_equals_the_fresh_verdict(world, tmp_path):
    screen = world['screen']
    seeds = range(9710000, 9710600)
    ctrl = {s: world['ctrl'][s] for s in seeds}
    cand = {s: min(1.0, v + (.25 if i % 4 == 0 else 0)) for i, (s, v) in enumerate(ctrl.items())}
    # The control shares are the bank's source screen's; the candidate adds +6.25 pp.
    fresh_config = {k: v for k, v in screen.items() if k != 'control_bank'}
    fresh = arena.verdict(fresh_config, {'f1-oh': _receipt(fresh_config, 'f1-oh', cand),
                                         'f1-t9': _receipt(fresh_config, 'f1-t9', ctrl)})
    config_path = tmp_path / 'screen.json'
    config_path.write_text(json.dumps(screen))
    config, sha = arena.load_config(config_path)
    out = tmp_path / 'receipts'
    out.mkdir()
    (out / 'f1-oh.json').write_text(json.dumps(_receipt(config, 'f1-oh', cand)))
    (out / 'f1-t9.canary.json').write_text(json.dumps(_canary(world, sha)))
    assert openhex_arena.main(['--verdict', str(config_path), str(out), '--out', str(tmp_path / 'v.json')]) == 0
    banked = json.loads((tmp_path / 'v.json').read_text())
    assert banked['verdict'] == fresh['verdict'] == 'PASS'
    assert banked['gates'] == fresh['gates']
    assert banked['control_bank']['canary']['identical'] and banked['control_bank']['canary']['games'] == 128
    # The same receipts with a canary that differs from the bank, or without a canary, refuse.
    (out / 'f1-t9.canary.json').unlink()
    assert openhex_arena.main(['--verdict', str(config_path), str(out)]) == 2
    (out / 'f1-t9.canary.json').write_text(json.dumps(_canary(world, sha, tamper=True)))
    assert openhex_arena.main(['--verdict', str(config_path), str(out)]) == 2
    # A played control next to a bank is ambiguous and refuses.
    (out / 'f1-t9.canary.json').write_text(json.dumps(_canary(world, sha)))
    (out / 'f1-t9.json').write_text(json.dumps(_receipt(config, 'f1-t9', ctrl)))
    assert openhex_arena.main(['--verdict', str(config_path), str(out)]) == 2


def test_the_runner_refuses_a_bank_miss_before_any_game(world, tmp_path, monkeypatch):
    screen = dict(world['screen'], control_bank=dict(world['screen']['control_bank'], sha256='0' * 64))
    path = tmp_path / 'screen.json'
    path.write_text(json.dumps(screen))
    monkeypatch.setattr(openhex_arena, 'admit_with_tiles', lambda c: pytest.fail('admitted past a bad bank pin'))
    monkeypatch.setattr(openhex_arena, 'run_matchup', lambda *a, **k: pytest.fail('played past a bad bank pin'))
    assert openhex_arena.main(['--config', str(path), '--out', str(tmp_path / 'o'), '--quiet']) == 2
    good = tmp_path / 'good.json'
    good.write_text(json.dumps(world['screen']))
    assert openhex_arena.main(['--config', str(good), '--out', str(tmp_path / 'o'), '--matchup', 'f1-t9',
                               '--quiet']) == 2


@needs_reference
def test_a_banked_control_replays_bit_identically_and_pairs_like_a_fresh_one(tmp_path):
    """Real games: bank a control receipt, replay its seeds fresh, and pair a candidate against both."""
    opponents = ['native:random', 'ours:random', 'native:random']
    config = {'kind': 'openhex-arena', 'name': 'bank-replay', 'status': 'ready', 'seeds': [41, 3], 'max_actions': 5000,
              'matchups': [{'name': 'cand', 'candidate': 'ours:random', 'opponents': opponents},
                           {'name': 'ctl', 'candidate': 'ours:heuristic', 'opponents': opponents}],
              'analysis': {'alpha': .05, 'variance_floor': .25}}
    ctl, cand_m = config['matchups'][1], config['matchups'][0]
    source = arena.run_matchup(config, 's', ctl, workers=2)
    source['source'] = {**source['source'], 'dirty': False}   # the builder banks only clean-tree receipts
    bank = cb.build([('ctl.json', source, 'x')], 'replay-bank', max_screens=1)
    rows = [row for row, _ in arena.run_games([(s, r, [ctl['candidate'], *opponents], 5000)
                                               for s in (41, 42, 43) for r in range(4)], workers=1)]
    replayed = cb.compare_rows(cb.lookup(bank, [41, 42, 43]), rows)
    assert replayed == {'identical': True, 'games': 12, 'differing': [], 'differing_games': 0, 'duplicated_games': 0,
                        'missing_games': 0}
    fresh_ctl = arena.run_matchup(config, 's', ctl, workers=1)
    cand = arena.run_matchup(config, 's', cand_m, workers=1)
    banked_ctl = cb.banked_receipt(bank, {'sha256': 'x', 'path': 'p'}, cand, ctl)
    assert [cb.outcome(r) for r in banked_ctl['per_game']] == [cb.outcome(r) for r in fresh_ctl['per_game']]
    assert arena.pair(cand, banked_ctl)['paired'] == arena.pair(cand, fresh_ctl)['paired']
    other = dict(ctl, opponents=['native:random'] * 3)
    with pytest.raises(cb.BankRefused, match='bank miss'):
        cb.banked_receipt(bank, {'sha256': 'x', 'path': 'p'}, cand, other)


def test_the_pilot_is_predeclared_and_refused_until_ready(tmp_path, capsys):
    pilot = json.loads((ROOT / 'experiments' / 'control-bank-pilot-r16.json').read_text())
    assert pilot['status'] == 'predeclared' and pilot['seeds'] == [17900000, 256]
    assert pilot['seed_reuse'] == {'kind': 'control-bank-replay', 'source': 'experiments/r17-heldout.json',
                                   'bank_sha256': pilot['control_bank']['sha256']}
    assert set(pilot['bar']) == {'PASS', 'FAIL', 'MISS'} and len(pilot['control_bank']['sha256']) == 64
    assert cb.main(['replay', str(ROOT / 'experiments' / 'control-bank-pilot-r16.json'),
                    '--out', str(tmp_path / 'replay.json')]) == 2
    assert 'not a ready' in capsys.readouterr().err and not (tmp_path / 'replay.json').exists()


def test_a_canary_must_replay_every_rotation_exactly_once(world, tmp_path):
    """Codex HOLD #493 @02bf4453: rotation 0 repeated four times per seed must not pass for rotations 1-3."""
    config_path = tmp_path / 'screen.json'
    config_path.write_text(json.dumps(world['screen']))
    config, sha = arena.load_config(config_path)
    block, bank = cb.open_bank(config)
    template = _receipt(config, 'f1-oh', _shares(range(9710000, 9710600), random.Random(4)))
    good = _canary(world, sha)
    assert cb.check_canary(bank, block, good, sha, template)['identical']
    rot0 = [r for r in good['per_game'] if r['rotation'] == 0]
    dup = dict(good, per_game=[copy.deepcopy(r) for r in rot0 for _ in range(4)])   # 128 rows, 32 seeds, only r0
    assert len(dup['per_game']) == 128 and {r['seed'] for r in dup['per_game']} == set(good['seeds'])
    with pytest.raises(cb.BankRefused, match='exactly one game of each'):
        cb.check_canary(bank, block, dup, sha, template)
    replay = cb.compare_rows(cb.lookup(bank, good['seeds']), dup['per_game'])   # the pilot's comparison too
    assert not replay['identical'] and replay['duplicated_games'] == 32 and replay['missing_games'] == 96
    short = cb.compare_rows(cb.lookup(bank, good['seeds']), good['per_game'][:-1])
    assert not short['identical'] and short['missing_games'] == 1
    other = copy.deepcopy(good)
    other['matchup'] = dict(other['matchup'], name='f1-oh')
    with pytest.raises(cb.BankRefused, match='not the declared control'):
        cb.check_canary(bank, block, other, sha, template)
    reseated = copy.deepcopy(good)
    reseated['matchup']['opponents'] = ['native:random'] * 3
    with pytest.raises(cb.BankRefused, match='not the declared control'):
        cb.check_canary(bank, block, reseated, sha, template)


def _git(repo, *args):
    import subprocess
    subprocess.run(['git', '-C', str(repo), *args], check=True, capture_output=True)


def _remote_fixture(tmp_path, sha, declarations):
    """A Git repo whose remote refs each carry one experiments/screen.json (Codex HOLD #493 @af5b78e8 fixture)."""
    repo = tmp_path / 'repo'
    repo.mkdir(parents=True)
    _git(repo, 'init', '-q')
    _git(repo, 'config', 'user.email', 'test@example.invalid')
    _git(repo, 'config', 'user.name', 'test')
    (repo / 'experiments').mkdir()
    for i, decl in enumerate(declarations):
        (repo / 'experiments' / 'screen.json').write_text(json.dumps(decl))
        _git(repo, 'add', 'experiments/screen.json')
        _git(repo, 'commit', '-q', '--allow-empty', '-m', f'decl {i}')
        _git(repo, 'update-ref', f'refs/remotes/origin/b{i}', 'HEAD')
    return repo


def _bank_user(sha, use, tag):
    return {'kind': 'openhex-arena', 'name': f'screen-{tag}', 'control_bank': {'sha256': sha, 'use': use}}


def test_uses_counts_distinct_declarations_and_refuses_a_shared_index(world, tmp_path, monkeypatch):
    """Four distinct declarations at one path pinning a 3-use bank with uses 1, 2, 3, 3 must fail."""
    sha = world['sha']
    repo = _remote_fixture(tmp_path, sha, [_bank_user(sha, u, t) for u, t in ((1, 'a'), (2, 'b'), (3, 'c'), (3, 'd'))])
    monkeypatch.chdir(repo)
    report = cb.uses(sha, 3)
    assert report['distinct'] == 4 and report['over_limit'] and report['shared_use_indices'] == ['3']
    assert not report['ok']
    assert cb.main(['uses', str(world['path'])]) == 1
    # Identical copies of one declaration on several refs count once.
    same = _bank_user(sha, 1, 'a')
    repo2 = _remote_fixture(tmp_path / 'two', sha, [same, same, _bank_user(sha, 2, 'b')])
    monkeypatch.chdir(repo2)
    ok = cb.uses(sha, 3)
    assert ok['ok'] and ok['distinct'] == 2
    assert cb.main(['uses', str(world['path'])]) == 0


def test_uses_fails_closed_on_a_failed_git_read(world, tmp_path, monkeypatch):
    sha = world['sha']
    repo = _remote_fixture(tmp_path, sha, [_bank_user(sha, 1, 'a')])
    monkeypatch.chdir(repo)
    monkeypatch.setenv('GIT_DIR', str(tmp_path / 'nonexistent'))
    assert cb.main(['uses', str(world['path'])]) == 2
    monkeypatch.delenv('GIT_DIR')
    empty = tmp_path / 'empty'
    empty.mkdir()
    _git(empty, 'init', '-q')
    monkeypatch.chdir(empty)
    assert cb.main(['uses', str(world['path'])]) == 2   # no remote refs at all: never an empty count


def test_uses_tree_mode_needs_a_readable_experiments_directory(world, tmp_path):
    """Codex HOLD #493 @e860f568: a mistyped --tree root must not clear an unscanned bank."""
    with pytest.raises(RuntimeError, match='not a readable experiments directory'):
        cb.uses(world['sha'], 3, str(tmp_path / 'nonexistent' / 'checkout'))
    assert cb.main(['uses', str(world['path']), '--tree', str(tmp_path / 'nonexistent')]) == 2
    root = tmp_path / 'checkout'
    root.mkdir()
    assert cb.main(['uses', str(world['path']), '--tree', str(root)]) == 2      # root exists, experiments/ does not
    (root / 'experiments').mkdir()
    empty = cb.uses(world['sha'], 3, str(root))                                  # an existing empty dir: zero uses
    assert empty['ok'] and empty['distinct'] == 0
    assert cb.main(['uses', str(world['path']), '--tree', str(root)]) == 0


def test_uses_reports_a_non_integer_use_instead_of_raising(world, tmp_path):
    root = tmp_path / 'checkout'
    (root / 'experiments').mkdir(parents=True)
    sha = world['sha']
    for name, use in (('a.json', [1, 2]), ('b.json', {'n': 1}), ('c.json', True), ('d.json', 1)):
        (root / 'experiments' / name).write_text(json.dumps(_bank_user(sha, use, name)))
    report = cb.uses(sha, 3, str(root))
    assert report['distinct'] == 4 and not report['ok'] and report['over_limit']
    assert sorted(report['invalid_use_indices']) == sorted(['[1, 2]', '{"n": 1}', 'true'])
    assert report['shared_use_indices'] == []
    assert cb.main(['uses', str(world['path']), '--tree', str(root)]) == 1


def test_uses_tree_mode_refuses_an_unreadable_experiments_directory(world, tmp_path):
    """Codex HOLD #493 @50274ff1: chmod 000 experiments/ must refuse, not count zero uses."""
    import os
    root = tmp_path / 'checkout'
    folder = root / 'experiments'
    folder.mkdir(parents=True)
    (folder / 'a.json').write_text(json.dumps(_bank_user(world['sha'], 1, 'a')))
    os.chmod(folder, 0)
    try:
        if os.access(folder, os.R_OK):
            pytest.skip('running with permissions that ignore chmod 000')
        with pytest.raises(OSError):
            cb.uses(world['sha'], 3, str(root))
        assert cb.main(['uses', str(world['path']), '--tree', str(root)]) == 2
    finally:
        os.chmod(folder, 0o755)
    assert cb.uses(world['sha'], 3, str(root))['distinct'] == 1


def _pilot_decl(seeds, marker, bank_sha=None):
    """A replay-only pilot declaration (the only kind a seed_reuse marker is honoured on)."""
    return {'kind': 'openhex-control-bank-pilot', 'seeds': seeds, 'seed_reuse': marker,
            'control_bank': {'sha256': marker.get('bank_sha256') if bank_sha is None else bank_sha}}


def _seed_tree(tmp_path, configs):
    root = tmp_path / 'tree'
    (root / 'experiments').mkdir(parents=True)
    for name, config in configs.items():
        (root / 'experiments' / name).write_text(json.dumps(config))
    return str(root)


def test_seed_freshness_exempts_only_a_replay_of_its_named_source(tmp_path):
    from scripts.check_seed_blocks import overlaps
    marker = {'kind': 'control-bank-replay', 'source': 'experiments/src.json', 'bank_sha256': 'a' * 64}
    src = {'seeds': [2000000, 100]}
    replay = _pilot_decl([2000000, 10], marker)
    tree = _seed_tree(tmp_path / 'ok', {'src.json': src, 'replay.json': replay})
    assert overlaps(2000000, 2000099, tree=tree, own=('src.json',))[1] == []
    assert overlaps(2000000, 2000009, tree=tree, own=('replay.json',))[1] == []
    cases = {
        'unmarked': {'seeds': [2000000, 10]},
        'mislabelled source': _pilot_decl([2000000, 10], dict(marker, source='experiments/other.json')),
        'other kind': _pilot_decl([2000000, 10], dict(marker, kind='fresh')),
        'no bank sha': _pilot_decl([2000000, 10], dict(marker, bank_sha256='x')),
        'another bank': _pilot_decl([2000000, 10], marker, bank_sha='b' * 64),
        'ordinary arena declaration': {'kind': 'openhex-arena', 'role': 'dev', 'seeds': [2000000, 10],
                                       'matchups': [], 'seed_reuse': marker},
        'beyond the source': _pilot_decl([2000090, 20], marker),
    }
    for label, bad in cases.items():
        tree = _seed_tree(tmp_path / label.replace(' ', '-'), {'src.json': src, 'replay.json': bad})
        assert [f for *_, f in overlaps(2000000, 2000099, tree=tree, own=('src.json',))[1]] == ['replay.json'], label
        assert [f for *_, f in overlaps(2000000, 2000009, tree=tree, own=('replay.json',))[1]] == ['src.json'], label
    # A marked replay still conflicts with every declaration other than its source.
    tree = _seed_tree(tmp_path / 'third', {'src.json': src, 'replay.json': replay, 'third.json': {'seeds': [2000005, 3]}})
    assert [f for *_, f in overlaps(2000000, 2000009, tree=tree, own=('replay.json',))[1]] == ['third.json']


def test_the_pilot_is_exempt_only_against_r17_heldout():
    from scripts.check_seed_blocks import overlaps
    hits = overlaps(17900000, 17900000 + 4 * 2880 - 1, tree=str(ROOT), own=('r17-heldout.json',))[1]
    assert all(f != 'control-bank-pilot-r16.json' for *_, f in hits)
    pilot_hits = overlaps(17900000, 17900255, tree=str(ROOT), own=('control-bank-pilot-r16.json',))[1]
    assert all(f != 'r17-heldout.json' for *_, f in pilot_hits) and pilot_hits == []


def test_replay_permission_is_per_declaration_not_per_name_across_tips(tmp_path, monkeypatch):
    """Codex HOLD on #493 @2c069754: a marked pilot.json on one tip must not exempt an unmarked pilot.json elsewhere."""
    import subprocess
    from scripts.check_seed_blocks import overlaps
    repo = tmp_path / 'repo'
    repo.mkdir()
    for args in (['init', '-q'], ['config', 'user.email', 't@example.invalid'], ['config', 'user.name', 't']):
        subprocess.run(['git', '-C', str(repo), *args], check=True, capture_output=True)
    (repo / 'experiments').mkdir()
    marker = {'kind': 'control-bank-replay', 'source': 'experiments/src.json', 'bank_sha256': 'a' * 64}
    tips = [{'src.json': {'seeds': [2000000, 100]}, 'pilot.json': _pilot_decl([2000000, 10], marker)},
            {'src.json': {'seeds': [2000000, 100]}, 'pilot.json': {'seeds': [2000050, 10]}}]
    for i, files in enumerate(tips):
        for name, config in files.items():
            (repo / 'experiments' / name).write_text(json.dumps(config))
        subprocess.run(['git', '-C', str(repo), 'add', 'experiments'], check=True, capture_output=True)
        subprocess.run(['git', '-C', str(repo), 'commit', '-q', '--allow-empty', '-m', f'tip {i}'], check=True,
                       capture_output=True)
        subprocess.run(['git', '-C', str(repo), 'update-ref', f'refs/remotes/origin/t{i}', 'HEAD'], check=True,
                       capture_output=True)
    monkeypatch.chdir(repo)
    hits = overlaps(2000000, 2000099, own=('src.json',))[1]
    assert hits == [(2000050, 2000059, 'pilot.json')]          # the unmarked variant keeps its conflict
    assert (2000000, 2000009, 'pilot.json') not in hits           # the marked replay alone stays exempt
    # From the pilot's side, the source conflicts because one pilot.json variant is not a contained marked replay.
    assert [f for *_, f in overlaps(2000000, 2000099, own=('pilot.json',))[1]] == ['src.json']


def test_a_nested_source_path_is_never_a_replay_marker(tmp_path):
    from scripts.check_seed_blocks import overlaps, replay_source
    nested = {'kind': 'control-bank-replay', 'source': 'experiments/sub/src.json', 'bank_sha256': 'a' * 64}
    assert replay_source(_pilot_decl([2000000, 10], nested)) is None
    assert replay_source(_pilot_decl([2000000, 10], dict(nested, source='other/src.json'))) is None
    assert replay_source(_pilot_decl([2000000, 10], dict(nested, source='experiments/src.json'))) == 'src.json'
    tree = _seed_tree(tmp_path, {'src.json': {'seeds': [2000000, 100]},
                                 'replay.json': _pilot_decl([2000000, 10], nested)})
    assert [f for *_, f in overlaps(2000000, 2000099, tree=tree, own=('src.json',))[1]] == ['replay.json']


def test_a_copied_marker_on_an_ordinary_declaration_still_conflicts(tmp_path):
    """Codex HOLD on #573 @8962e6be: copying the pilot's seed_reuse onto a strength declaration hides nothing."""
    from scripts.check_seed_blocks import overlaps, replay_source
    r17 = json.loads((ROOT / 'experiments' / 'r17-heldout.json').read_text())
    pilot = json.loads((ROOT / 'experiments' / 'control-bank-pilot-r16.json').read_text())
    copy_ = dict(r17, name='new', seeds=[17900000, 256], seed_reuse=pilot['seed_reuse'])
    assert copy_['kind'] == 'openhex-arena' and replay_source(copy_) is None
    tree = _seed_tree(tmp_path / 'copy', {'r17-heldout.json': r17, 'new.json': copy_})
    assert [f for *_, f in overlaps(17900000, 17900255, tree=tree, own=('new.json',))[1]] == ['r17-heldout.json']
    assert 'new.json' in [f for *_, f in overlaps(17900000, 17902879, tree=tree, own=('r17-heldout.json',))[1]]
    # The same marker with the pilot's kind but no control_bank, or another bank, is not honoured either.
    for bad in ({k: v for k, v in pilot.items() if k != 'control_bank'},
                dict(pilot, control_bank=dict(pilot['control_bank'], sha256='b' * 64)),
                dict(pilot, role='dev'), dict(pilot, matchups=[])):
        assert replay_source(bad) is None
    assert replay_source(pilot) == 'r17-heldout.json'


def test_a_malformed_pilot_seed_block_refuses_cleanly(world, tmp_path, capsys):
    marker = {'kind': 'control-bank-replay', 'source': 'experiments/src.json', 'bank_sha256': world['sha']}
    for seeds in ([9710000], [9710000, 0], ['a', 3], [9710000, 10 ** 6], None):
        pilot = dict(_pilot_decl(seeds, marker), status='ready',
                     control_bank={'path': str(world['path']), 'sha256': world['sha']})
        path = tmp_path / 'pilot.json'
        path.write_text(json.dumps(pilot))
        assert cb.main(['replay', str(path), '--out', str(tmp_path / 'out.json')]) == 2, seeds
        assert 'pilot seeds must be [first, count]' in capsys.readouterr().err
