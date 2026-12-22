"""Stage 1's choice between P and W goes through the arena's own receipt checks (scripts/joint_pv_declare.py)."""
import copy
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src'), str(ROOT / 'scripts')]

import joint_pv_declare as declare  # noqa: E402
from scripts import openhex_arena as cli  # noqa: E402
from tools.openhex import arena  # noqa: E402

RUNTIME = {**{k: 'x' for k in cli.GOODSETTLER_ACCEL_IDENTITY}, 'accelerate': True}


@pytest.fixture
def stage(tmp_path, monkeypatch):
    """The real declaration at 128 seeds with synthetic healthy receipts: ``write(wins, edit)`` -> choose()."""
    monkeypatch.setattr(declare, 'pin', lambda stem: {'stem': stem, 'npz_sha256': '0' * 64, 'meta_sha256': '0' * 64})
    monkeypatch.setitem(declare.BLOCKS, 'jpv2-alone-gs', [28200000, 1024])
    config = declare.declarations()[0]
    path = tmp_path / 'declaration.json'
    path.write_text(json.dumps(config))

    def write(wins, edit=lambda receipts: None):
        receipts = {}
        for m in config['matchups']:
            rows, first = [], config['seeds'][0]
            for i in range(4 * config['seeds'][1]):
                rotation, won = i % 4, i < wins[m['name']]
                seats = arena.seat_assignment([m['candidate'], *m['opponents']], rotation)
                rows.append({'seed': first + i // 4, 'rotation': rotation, 'seats': seats, 'candidate_won': won,
                             'winner_position': rotation if won else (rotation + 1) % 4, 'truncated': False, 'turns': 60,
                             'rejected': [0] * 4, 'bridge_errors': [0] * 4, 'fallbacks': [0] * 4, 'defaults': [0] * 4,
                             'audit_failures': 0, 'crash': None, 'healthy': True, 'plugin_diagnostics': {
                                 str(p): {'runtime': RUNTIME} for p, s in enumerate(seats) if s == declare.GS}})
            receipts[m['name']] = {
                'kind': 'openhex-arena', 'config': config, 'matchup': dict(m), 'seeds': config['seeds'], 'shard': [0, 1],
                'config_sha256': 'c', 'source': {'head': 'h', 'dirty': False}, 'per_game': rows,
                'think_ms_ours': {'p95': 5.}, 'admission': {'policies': {declare.GS: {'goodsettler_accel': RUNTIME}}},
                **arena.summarize(rows)}
        edit(receipts)
        for name, r in receipts.items():
            (tmp_path / f'{name}.json').write_text(json.dumps(r))
        return declare.choose(tmp_path, path)
    return write


WINS = {'gs-loop1': 440, 'gs-p': 500, 'gs-w': 520}


def test_more_wins_goes_on_and_a_tie_goes_to_p(stage):
    assert stage(WINS) == ('W', {'P': 500, 'W': 520})
    assert stage({**WINS, 'gs-w': 499})[0] == 'P' and stage({**WINS, 'gs-w': 500})[0] == 'P'


def other_block(receipts):
    """Codex's case: W played on a disjoint seed block."""
    r = receipts['gs-w']
    r['seeds'] = [28300000, r['seeds'][1]]
    r['config'] = {**r['config'], 'seeds': r['seeds']}
    for row in r['per_game']:
        row['seed'] += 100000


def other_seat(receipts):
    receipts['gs-w'] = {**copy.deepcopy(receipts['gs-p']), 'matchup': {**receipts['gs-p']['matchup'], 'name': 'gs-w'}}


@pytest.mark.parametrize('edit', [
    other_block, other_seat,
    lambda r: r['gs-loop1'].update(admission={'policies': {**r['gs-loop1']['admission']['policies'], 'other': 1}}),
    lambda r: r['gs-p']['per_game'].pop(),
    lambda r: r['gs-loop1']['per_game'][0].update(crash='x'),
    lambda r: r['gs-w']['candidate'].update(wins=900),
    lambda r: r['gs-p']['per_game'][3]['plugin_diagnostics'].clear(),
], ids=['seed block', 'seat', 'admission', 'missing game', 'crash in the control', 'totals', 'GoodSettler runtime'])
def test_a_receipt_outside_the_declaration_is_refused(stage, edit):
    with pytest.raises(arena.PairingRefused):
        stage(WINS, edit)


def test_all_three_receipts_are_needed(stage, tmp_path):
    def drop(receipts):
        receipts.pop('gs-loop1')
    with pytest.raises(FileNotFoundError):
        stage(WINS, drop)


@pytest.mark.parametrize('only_p, names', [
    (False, ['jpv2-alone-gs', 'jpv2-search-p-gs', 'jpv2-search-w-gs']), (True, ['jpv2-alone-p-gs', 'jpv2-search-p-gs'])])
def test_declarations_are_powered_and_share_no_seed(monkeypatch, only_p, names):
    monkeypatch.setattr(declare, 'pin', lambda stem: {'stem': stem, 'npz_sha256': '0' * 64, 'meta_sha256': '0' * 64})
    configs = declare.declarations(only_p)
    assert [c['name'] for c in configs] == names
    blocks = []
    for c in configs:
        arena.validate_config(c)
        assert arena.check_power(c)['joint'] >= .8
        assert all(g['alternative'] > max(g['min_point'] or 0, g['min_lcb']) for g in c['gates'])
        first, count = c['seeds']
        q = c['tiles_qualification']
        assert q['seed'] == first + 4 * count
        assert cli._near_tie_policy(q, q['games']) == ((1e-6, 1) if 'search' in c['name'] else (0., 0))
        blocks.append((first, q['seed'] + q['games']))
        stems = {a['stem'] for a in c['artifacts'].values()}
        assert all(m['candidate'].rsplit(':', 1)[1] in stems and m['opponents'] == [declare.GS] * 3 for m in c['matchups'])
    assert all(a[1] <= b[0] for a, b in zip(sorted(blocks), sorted(blocks)[1:]))
    control = configs[-1]['matchups'][1]['candidate']
    assert cli._closer_arm(control) == 'C' and control.endswith(':checkpoints/value-c02v')   # Release 22
    assert cli._joint(configs[-1]['matchups'][0]['candidate']) == 'search-served'


def test_the_near_tie_probe_replays_the_joint_seat_itself(monkeypatch):
    from scripts import joint_pv_seats, tiles_near_tie
    calls = []
    monkeypatch.setattr(joint_pv_seats, 'make_planner', lambda kind, stem, rng, dtype: calls.append((kind, stem, dtype)))
    monkeypatch.setattr(tiles_near_tie, 'near_tie', lambda stem, seed, tol, make: make(stem, None, 'float32'))
    cli.near_tie('plugin:scripts.joint_pv_seats:make_search_served_seat:checkpoints/joint-v2p', 1, 1e-6)
    assert calls == [('search-served', 'checkpoints/joint-v2p', 'float32')]


def test_the_size_screen_changes_only_the_network(monkeypatch):
    monkeypatch.setattr(declare, 'pin', lambda stem: {'stem': stem, 'npz_sha256': '0' * 64, 'meta_sha256': '0' * 64})
    config = declare.size()
    arena.validate_config(config)
    assert arena.check_power(config)['joint'] >= .8 and 'near_tie' not in config['tiles_qualification']
    control, candidate = (m['candidate'] for m in config['matchups'])
    assert control.replace('joint-v2w', 'joint-v3w') == candidate and cli._joint(candidate) == 'policy'
    end = config['tiles_qualification']['seed'] + 8
    assert all(end <= first or config['seeds'][0] >= first + 4 * n + 8 for name, (first, n) in declare.BLOCKS.items()
               if name != 'jpv3-size-gs')


def test_the_two_policies_differ_only_in_size_and_its_learning_rate():
    w, big = (json.loads((ROOT / f'checkpoints/joint-{n}.meta.json').read_text()) for n in ('v2w', 'v3w'))
    assert (w['arch'], big['arch']) == ('H2', 'W256') and w['served_sha256'] == big['served_sha256']
    a, b = w['training'], big['training']
    assert a['data_sha256'] == b['data_sha256'] and a['weights'] == b['weights'] and a['steps'] == b['steps']
    skip = {'arch', 'lr_head', 'run', 'data', 'weights'}
    assert {k: v for k, v in a['args'].items() if k not in skip} == {k: v for k, v in b['args'].items() if k not in skip}
