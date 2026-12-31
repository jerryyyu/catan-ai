"""Shared control bank (scripts/control_bank.py, scripts/openhex_arena.py ``control_bank``): an identity mismatch, a
missing seed, a tampered bank and a differing canary all refuse; a verdict against banked controls equals the verdict
against the same controls played fresh; and a banked control replays bit-identically from real arena games.

Synthetic receipts need no engine; the replay test plays the pinned reference engine with cheap seats
(``ours:heuristic``, ``ours:random``, native random bots) and skips when ``runs/external/openhex`` is absent.
"""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]



# ------------------------------------------------------------------------------------------------- banked == fresh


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
