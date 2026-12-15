"""GoodSettler arena value rows: producer gates, lineups, row path, and the T17 declarations."""
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from scripts import arena_value_rows as avr
from tools.openhex.client import REFERENCE

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'experiments'
needs_openhex = pytest.mark.skipif(not (REFERENCE / 'openhex/engine.py').exists(), reason='requires pinned OpenHex')
FIDELITY = 'https://github.com/jerryyyu/catan-ai/pull/452#issuecomment-7708059020'


def _load(name):
    return json.loads((EXP / name).read_text())


def random_seat(*, client, color, seed, arg):
    """Test plugin: the arena's uniform random bot behind a plugin spec (the producer seats plugins only)."""
    from tools.openhex.arena import NativeRandomBot
    return NativeRandomBot(client.table, color, seed)


# ------------------------------------------------------------------------------------------------- lineups
def test_lineups_hold_the_declared_shares_and_mixes():
    cfg = avr.load_config(EXP / 'value-data-gs.json')
    lo, n = cfg['split']['train']
    seen = [avr.lineup(cfg, lo + i, i) for i in range(2000)]
    assert Counter(name for name, _, _ in seen) == {'r15-mix': 1200, 'gs4': 500, 'r15-gs3': 300}
    for name, labels, rotation in seen:
        assert rotation in range(4) and len(labels) == 4
        if name == 'r15-mix':
            assert labels[0] == 'r15' and 1 <= labels.count('gs') <= 3 and set(labels[1:]) <= {'gs', 'catanrl'}
        elif name == 'gs4':
            assert labels == ['gs'] * 4
        else:
            assert labels == ['r15', 'gs', 'gs', 'gs']
    assert {labels[1:].count('gs') for name, labels, _ in seen if name == 'r15-mix'} == {1, 2, 3}
    assert avr.lineup(cfg, lo + 7, 7) == seen[7]            # seed-determined


# The 24 games of the existing measurement report runs/gs-measure-r15/measurement.json (sha256 ed416caa...), in play
# order with their lineups and candidate rotations, copied from its per-game rows. That report stands unchanged.
MEASURED = [(17200000, 'r15-mix'), (17200012, 'gs4'), (17200017, 'r15-gs3'), (17200001, 'r15-mix'), (17200013, 'gs4'),
            (17200018, 'r15-gs3'), (17200002, 'r15-mix'), (17200014, 'gs4'), (17200019, 'r15-gs3'),
            (17200003, 'r15-mix'), (17200015, 'gs4'), (17200037, 'r15-gs3'), (17200004, 'r15-mix'), (17200016, 'gs4'),
            (17200038, 'r15-gs3'), (17200005, 'r15-mix'), (17200032, 'gs4'), (17200039, 'r15-gs3'),
            (17200006, 'r15-mix'), (17200033, 'gs4'), (17200057, 'r15-gs3'), (17200007, 'r15-mix'), (17200034, 'gs4'),
            (17200058, 'r15-gs3')]


def test_measurement_plays_exactly_the_declared_seed_set():
    """Codex HOLD on #456 @c373d38: an arbitrary --measure N reached the tiles-qualification and strength blocks."""
    cfg = avr.load_config(EXP / 'value-data-gs.json')
    m = cfg['measurement']
    assert m['games'] == 24 and m['seed_set'] == [s for s, _ in MEASURED]
    seeds = avr.measure_seeds(cfg, 24)
    assert seeds == [s for s, _ in MEASURED]
    assert [avr.lineup(cfg, s, s - m['seed'])[0] for s in seeds] == [name for _, name in MEASURED]
    assert max(seeds) == 17200058 < cfg['tiles_qualification']['seed'] < _load('goodsettler-strength-v1.json')['seeds'][0]
    for games in (181, 4503, 0, -1, 3, 23, 25, True, None, 24.0):   # 181 and 4503 are Codex's repros
        with pytest.raises(avr.GateRefused, match='measure'):
            avr.measure_indices(cfg, games)
        with pytest.raises(avr.GateRefused):
            avr.measure_seeds(cfg, games)
    for mutate in ({'games': 0}, {'games': -24}, {'games': True}, {'games': None}):
        bad = copy.deepcopy(cfg)
        bad['measurement'].update(mutate)
        with pytest.raises(avr.GateRefused, match='positive'):
            avr.measure_indices(bad, mutate['games'])


@pytest.mark.parametrize('seed_set', [None, [s for s, _ in MEASURED][:-1], [s for s, _ in MEASURED][::-1],
                                      [s for s, _ in MEASURED][:-1] + [17200100]])
def test_load_config_refuses_a_seed_set_other_than_the_measured_one(tmp_path, seed_set):
    cfg = _load('value-data-gs.json')
    cfg['measurement']['seed_set'] = seed_set
    (tmp_path / 'c.json').write_text(json.dumps(cfg))
    with pytest.raises(avr.GateRefused, match='seed_set'):
        avr.load_config(tmp_path / 'c.json')


@pytest.mark.parametrize('games', [181, 4503, 0])
def test_a_refused_measurement_starts_no_worker(tmp_path, monkeypatch, games):
    def never(*args, **kwargs):
        raise AssertionError('reached the gate, the engine or the worker pool')
    monkeypatch.setattr(avr.concurrent.futures, 'ProcessPoolExecutor', never)
    monkeypatch.setattr(avr, 'check_gate', never)
    monkeypatch.setattr(avr, 'bind_r15_tiles', never)
    monkeypatch.setattr(avr, 'play', never)
    cfg = avr.load_config(EXP / 'value-data-gs.json')
    with pytest.raises(avr.GateRefused, match='measure'):
        avr.run(cfg, tmp_path / 'out', 1, measure=games)
    assert avr.main(['--config', str(EXP / 'value-data-gs.json'), '--out', str(tmp_path / 'out'),
                     '--measure', str(games)]) == 2
    assert not (tmp_path / 'out').exists()


def test_declaration_rows_match_the_catanrl_and_native_convention():
    cfg, crl, t14b = _load('value-data-gs.json'), _load('value-data-catanrl-tiles.json'), _load('value-data-t14b.json')
    assert (cfg['point'], cfg['stride'], cfg['world_policy']) == (crl['point'], crl['stride'], crl['world_policy'])
    assert (cfg['point'], cfg['stride']) == (t14b['point'], t14b['stride'])
    assert cfg['seats'] == {'r15': 'plugin:scripts.value_swap_seat:make_r15_seat:checkpoints/value-t15c',
                            'gs': 'plugin:tools.openhex.goodsettler:make:uniform',
                            'catanrl': 'plugin:tools.openhex.catanrl:make:openhex-v2-tight-batch'}
    assert cfg['split']['test'][1] >= 5000 and sum(n for _, n in cfg['split'].values()) == 100_000
    assert cfg['status'] == 'ready' and cfg['gating']['goodsettler_strength']['status'] == 'passed'
    assert cfg['gating']['goodsettler_fidelity']['requirement'] == FIDELITY


# ------------------------------------------------------------------------------------------------- gate
def _receipt(wins, strength_raw):
    """A full synthetic strength receipt: every declared seed x rotation, declared lineup, ``wins`` candidate wins."""
    from tools.openhex.arena import seat_assignment, summarize
    strength = json.loads(strength_raw)
    (m,) = strength['matchups']
    specs = [m['candidate'], *m['opponents']]
    lo, n = strength['seeds']
    rows = []
    for i, (seed, rotation) in enumerate((s, r) for s in range(lo, lo + n) for r in range(4)):
        winner = rotation if i < wins else (rotation + 1) % 4
        rows.append({'seed': seed, 'rotation': rotation, 'seats': seat_assignment(specs, rotation),
                     'winner_position': winner, 'candidate_won': winner == rotation, 'healthy': True,
                     'truncated': False, 'crash': None, 'rejected': [0] * 4, 'bridge_errors': [0] * 4,
                     'fallbacks': [0] * 4, 'defaults': [0] * 4, 'audit_failures': 0, 'turns': 60})
    return {'kind': 'openhex-arena', 'config': strength, 'config_sha256': hashlib.sha256(strength_raw).hexdigest(),
            'matchup': {k: m[k] for k in ('name', 'candidate', 'opponents')}, 'seeds': strength['seeds'],
            'shard': [0, 1], 'source': {'head': 'a' * 40, 'dirty': False},
            'openhex': {'commit': '77febb9ff7c16335ec4e2d79009129a834ca400d'}, 'per_game': rows, **summarize(rows)}


def _gate_tree(tmp_path, wins, mutate=None):
    """A root with the strength declaration, a receipt and a value-data-gs declaration whose gate names it."""
    (tmp_path / 'experiments').mkdir()
    strength = (EXP / 'goodsettler-strength-v1.json').read_bytes()
    (tmp_path / 'experiments' / 'goodsettler-strength-v1.json').write_bytes(strength)
    receipt = _receipt(wins, strength)
    if mutate:
        mutate(receipt)
    raw = json.dumps(receipt).encode()
    (tmp_path / 'receipt.json').write_bytes(raw)
    cfg = copy.deepcopy(avr.load_config(EXP / 'value-data-gs.json'))
    cfg['status'] = 'ready'
    cfg['gating']['goodsettler_strength'].update(status='passed', receipt={'path': 'receipt.json',
                                                                           'sha256': hashlib.sha256(raw).hexdigest()})
    return cfg


def test_producer_refuses_as_declared(tmp_path):
    cfg = avr.load_config(EXP / 'value-data-gs.json')
    gate = cfg['gating']['goodsettler_strength']
    assert cfg['status'] == 'ready' and gate['status'] == 'passed'
    assert gate['receipt']['path'] == 'runs/goodsettler-strength-v1/goodsettler-vs-three-catanrl.json'
    assert gate['receipt']['sha256'] == '6f9f80f83d56cd55855f227666c8b5faa92a964161c1991afcb9ecb545201afe'
    with pytest.raises(avr.GateRefused, match='status'):
        avr.check_gate({**cfg, 'status': 'predeclared'}, root=tmp_path)
    with pytest.raises(avr.GateRefused, match='strength check'):
        avr.check_gate({**cfg, 'gating': {**cfg['gating'], 'goodsettler_strength': {**gate, 'status': 'pending'}}},
                       need_ready=False, root=tmp_path)
    with pytest.raises(avr.GateRefused, match='no receipt on disk'):   # the receipt stays local under runs/
        avr.check_gate(cfg, root=tmp_path)


def test_strength_gate_passes_only_on_the_declared_bar(tmp_path):
    passed = avr.check_gate(_gate_tree(tmp_path, 1300), root=tmp_path)   # 0.317, Wilson lower ~0.303
    assert passed['games'] == 4096 and passed['wins'] == 1300
    assert passed['win_share'] >= 0.30 and passed['wilson95_lower'] > 0.25


def _codex_repro(r):
    """Codex pre-review of 5b98cef: no per-game rows, a dirty tree, summary counts claiming 4,096 games."""
    r.update(per_game=[], source={'head': 'a' * 40, 'dirty': True}, games=4096)


def _drop_seed(r):
    r['per_game'] = [g for g in r['per_game'] if g['seed'] != r['seeds'][0] + 5]


def _wrong_lineup(r):
    r['per_game'][7]['seats'][(r['per_game'][7]['rotation'] + 1) % 4] = 'plugin:tools.openhex.goodsettler:make:uniform'


def _summary_only_wins(r):
    r['candidate'] = {**r['candidate'], 'wins': 1400}


def _resummarize(r):
    from tools.openhex.arena import row_healthy, summarize
    r.update(summarize([{**g, 'healthy': row_healthy(g)} for g in r['per_game']]))


def _truncate(r):   # one truncation, summary consistent with the rows: refused by the declared acceptance
    r['per_game'][3].update(truncated=True, winner_position=None, candidate_won=False)
    _resummarize(r)


def _crash_many(r):
    for g in r['per_game'][:50]:
        g['crash'] = 'RuntimeError: x'
    _resummarize(r)


def _dirty_only(r):
    r['source'] = {'head': 'a' * 40, 'dirty': True}


def _other_engine(r):
    r['openhex'] = {'commit': '0' * 40}


def _partial_shard(r):
    r['shard'] = [0, 2]


@pytest.mark.parametrize('wins,mutate,match', [
    (1228, None, 'misses the bar'),                        # 0.2998 < 0.30
    (1300, _codex_repro, 'clean'),
    (1300, lambda r: r.update(per_game=[]), 'inventory'),
    (1300, _drop_seed, 'inventory'),
    (1300, _wrong_lineup, 'lineup'),
    (1300, _summary_only_wins, 'inventory'),               # summary disagrees with its rows
    (1300, _truncate, 'acceptance'),
    (1300, _crash_many, 'acceptance'),
    (1300, _dirty_only, 'clean'),
    (1300, _other_engine, 'OpenHex'),
    (1300, _partial_shard, 'partial shard'),
    (1300, lambda r: r.update(config_sha256='0' * 64), 'declared strength config'),
])
def test_strength_gate_refuses(tmp_path, wins, mutate, match):
    with pytest.raises(avr.GateRefused, match=match):
        avr.check_gate(_gate_tree(tmp_path, wins, mutate), root=tmp_path)


def test_strength_gate_counts_wins_from_rows(tmp_path):
    def inflate(r):   # rows say 1,228 wins; a consistent-looking summary cannot raise it
        r['candidate'] = {**r['candidate'], 'wins': 1300, 'win_share': 0.3174}
    with pytest.raises(avr.GateRefused):
        avr.check_gate(_gate_tree(tmp_path, 1228, inflate), root=tmp_path)


def test_strength_gate_refuses_a_changed_receipt(tmp_path):
    cfg = _gate_tree(tmp_path, 1300)
    (tmp_path / 'receipt.json').write_text('{}')
    with pytest.raises(avr.GateRefused, match='sha256'):
        avr.check_gate(cfg, root=tmp_path)


def test_strength_declaration_is_the_data_gate():
    s, gate = _load('goodsettler-strength-v1.json'), _load('value-data-gs.json')['gating']['goodsettler_strength']
    from tools.openhex.arena import validate_config
    validate_config(s)
    assert s['status'] == 'ready' and s['role'] == 'external-descriptive' and 'gates' not in s
    (m,) = s['matchups']
    assert m['name'] == gate['matchup'] and m['candidate'] == 'plugin:tools.openhex.goodsettler:make:uniform'
    assert m['opponents'] == ['plugin:tools.openhex.catanrl:make:openhex-v2-tight-batch'] * 3
    assert s['seeds'][1] == 1024
    assert (s['bar']['min_win_share'], s['bar']['wilson95_lower_gt']) == (0.30, 0.25)
    assert gate['bar'] == {'min_win_share': 0.30, 'wilson95_lower_gt': 0.25} and gate['declaration'] == 'goodsettler-strength-v1.json'


# ------------------------------------------------------------------------------------------------- row path
@needs_openhex
def test_one_arena_game_becomes_native_rows():
    import numpy as np
    from scripts.openhex_replay_rows import write_shard
    cfg = avr.load_config(EXP / 'value-data-gs.json')
    spec = 'plugin:test_arena_value_rows:random_seat'
    cfg = {**cfg, 'seats': {label: spec for label in avr.LABELS}}
    result = avr.play((17200050, 0, cfg))
    assert result['skip'] is None and result['game']['healthy']
    rows = result['rows']
    assert rows and len(rows) == result['game']['rows']
    labels = result['game']['seats']
    for _turn, seat, bot, x, won in rows:
        assert bot == f'{labels[seat]}-{seat}' and won in (0, 1) and x.dtype == np.float16
    assert {won for _, seat, _, _, won in rows if seat == result['game']['winner_position']} <= {1}
    assert sum(won for *_, won in rows) == sum(1 for r in rows if r[1] == result['game']['winner_position'])
    import tempfile
    with tempfile.TemporaryDirectory() as out:
        sidecar = write_shard(np, Path(out), 'train', 0, (17200050, 17200050), [result], avr.bot_ids(), compressed=True)
        with np.load(Path(out) / 'train-0000.npz') as z:
            assert sidecar['rows'] == len(rows) == len(z['y'])
            assert set(z['bot'].tolist()) <= set(avr.BOT_CODES.values())


# ------------------------------------------------------------------------------------------------- T17
def test_t17_is_t16_plus_the_gs_root():
    import scripts.value_arms as va
    t16, t17 = _load('value-t16.json'), _load('value-t17.json')
    common, spec = va.arm_spec(t17, 't17')
    c_common, c_spec = va.arm_spec(t16, 't16')
    assert common == c_common and t17['common'] == t16['common'] and 'init_from' not in spec
    assert spec['data'] == c_spec['data'] + ['gs'] and t17['selection'] == t16['selection']
    assert {k: t17['roots'][k] for k in t16['roots']} == t16['roots']
    gs = t17['roots']['gs']
    assert {k: gs[k] for k in ('shards', 'declaration')} == {'shards': 'value-data-gs', 'declaration': 'value-data-gs.json'}
    assert set(gs['pin']) == {'arrays_sha256', 'done_sha256'} and gs['rows'] == {'train': 2112605, 'test': 111442}
    assert t17['reference'] == t16['reference'] and va.storage_of(t17) == 'compact-u8f16'
    gate, g = t17['gate'], t16['gate']
    assert gate['tests'] == g['tests'] and gate['all_arms'] == g['all_arms']
    assert gate['control']['arm'] == 't16' and gate['control']['declaration'] == 'value-t16.json'
    assert gate['control']['tests'] == g['control']['tests'] and gate['reported_tests'] == ['catanrl', 'gs']
    assert gate['capacity_arms'] == {**g['capacity_arms'], 'arms': ['t17']}
    assert t17['status'] == 'ready' and t17['out_dir'] != t16['out_dir']
    assert len(gate['control']['pt_sha256']) == 64 and 't16-gate.json' in gate['control']['receipts']


def test_t17_pins_refuse_a_different_gs_done_or_t16_checkpoint(tmp_path):
    pytest.importorskip('numpy')
    import scripts.value_arms as va
    import scripts.value_arms_gate as gate_mod
    t17 = _load('value-t17.json')
    gs = t17['roots']['gs']
    (tmp_path / gs['shards']).mkdir()
    done = tmp_path / gs['shards'] / 'DONE.json'
    done.write_text(json.dumps({'config': _load(gs['declaration']), 'arrays_sha256': gs['pin']['arrays_sha256']}))
    with pytest.raises(ValueError, match='pinned DONE.json digest'):
        va.check_roots(t17, tmp_path, ['gs'])
    cfg = {'roots': {'gs': {**gs, 'pin': {**gs['pin'], 'done_sha256': va.sha256(done)}}}}
    assert va.check_roots(cfg, tmp_path, ['gs'])['gs'][0] == tmp_path / gs['shards']
    pt = tmp_path / _load('value-t16.json')['out_dir'] / 't16.pt'
    pt.parent.mkdir()
    pt.write_bytes(b'not t16')
    with pytest.raises(ValueError, match='pinned control checkpoint'):
        gate_mod.load_control(None, t17['gate'], tmp_path)


def test_t17_swap_screen_gates_crl_and_reports_prod_and_gs():
    from tools.openhex.arena import check_power, validate_config
    cfg, comp = _load('value-swap-t17-r15-dev.json'), _load('value-swap-t17-r15-gs.json')
    validate_config(cfg)
    validate_config(comp)
    assert cfg['status'] == comp['status'] == 'predeclared'
    cand = 'plugin:scripts.value_swap_seat:make_r15_seat:checkpoints/value-t17'
    ctl = 'plugin:scripts.value_swap_seat:make_r15_seat:checkpoints/value-t15c'
    gs = 'plugin:tools.openhex.goodsettler:make:uniform'
    m = {x['name']: x for x in cfg['matchups']}
    assert m['crl-arm']['candidate'] == m['prod-arm']['candidate'] == cand
    assert m['crl-ctl']['candidate'] == m['prod-ctl']['candidate'] == ctl
    assert m['prod-arm']['opponents'] == m['prod-ctl']['opponents'] == [ctl] * 3
    assert m['crl-arm']['opponents'] == m['crl-ctl']['opponents']
    assert cfg['artifacts']['value_t15c'] == _load('r15-heldout.json')['artifacts']['value']
    (gate,) = cfg['gates']
    assert (gate['field'], gate['min_point'], gate['min_lcb']) == ('F-crl', 0.015, 0.0)
    assert [r['field'] for r in cfg['reported']] == ['F-prod'] and 'F-gs' in cfg['fields']
    power = check_power(cfg)
    assert power['joint'] >= cfg['power']['power'] and power['joint'] == cfg['power']['pass_probability_at_alternative']
    lo, n = cfg['seeds']
    assert cfg['tiles_qualification']['seed'] == lo + 4 * n and cfg['tiles_dtype'] == 'float32'
    c = {x['name']: x for x in comp['matchups']}
    assert comp['role'] == 'external-descriptive' and 'gates' not in comp and comp['companion_of'] == 'value-swap-t17-r15-dev.json'
    assert (c['gs-arm']['candidate'], c['gs-ctl']['candidate']) == (cand, ctl)
    assert c['gs-arm']['opponents'] == c['gs-ctl']['opponents'] == [gs] * 3
    assert FIDELITY in cfg['fields']['F-gs'] and FIDELITY in comp['decision']


def test_gs_blocks_are_free_in_this_tree():
    from scripts.check_seed_blocks import overlaps
    own = ('value-data-gs.json', 'goodsettler-strength-v1.json', 'value-swap-t17-r15-dev.json', 'value-swap-t17-r15-gs.json')
    for name in own[2:] + own[1:2]:
        lo, n = _load(name)['seeds']
        assert not overlaps(lo, lo + 4 * n + 8 - 1, tree=str(ROOT), own=own)[1]
    for lo, n in _load('value-data-gs.json')['split'].values():
        assert not overlaps(lo, lo + n - 1, tree=str(ROOT), own=own)[1]
    for seed in _load('value-data-gs.json')['measurement']['seed_set']:
        assert not overlaps(seed, seed, tree=str(ROOT), own=own)[1]


def test_seed_check_reserves_the_sparse_measurement_set():
    from scripts.check_seed_blocks import declared, overlaps
    seen = overlaps(0, 0, tree=str(ROOT))[0]
    mine = {(a, z) for a, z, f in seen if f == 'value-data-gs.json'}
    for seed, _ in MEASURED:                              # every measured seed, including 17200032-58 beyond seed+games
        assert (seed, seed) in mine
        assert any(f == 'value-data-gs.json' for *_, f in overlaps(seed, seed, tree=str(ROOT))[1])
    assert (17200000, 17200023) in mine                   # the [seed, seed + games - 1] interval is still reserved
    assert declared({'seed_set': [17200057, 5, True, 'x', 17200058]}, [], 'c') == [(17200057, 17200057, 'c'),
                                                                                (17200058, 17200058, 'c')]
    assert declared({'seed': 17200000, 'games': 24}, [], 'c') == [(17200000, 17200023, 'c')]   # unchanged forms
