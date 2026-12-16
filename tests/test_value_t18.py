"""T18 (experiments/value-t18.json): t17w's warm start from t15c plus the OpenHex replay value rows, gated with a
forgetting check vs t15c and OpenHex subsets reported."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT))
EXP = ROOT / 'experiments'
NATIVE = ['original', 'onpolicy', 't13', 't10', 't14b']
DONE_SHA = 'ef373055a3c404b3d8195b1883d15469e1f4aa4cb83c8a52d34a400776130a6e'


def _load(name):
    return json.loads((EXP / name).read_text())


def _sha(name):
    return hashlib.sha256((EXP / name).read_bytes()).hexdigest()


def test_t18_is_t17w_plus_the_weighted_replay_root():
    import value_arms as va
    t17w, t18 = _load('value-t17w.json'), _load('value-t18.json')
    common, spec = va.arm_spec(t18, 't18')
    w_common, w_spec = va.arm_spec(t17w, 't17w')
    assert list(t18['arms']) == ['t18'] and spec['data'] == w_spec['data'] + ['openhex']
    assert {k: v for k, v in t18['roots'].items() if k != 'openhex'} == t17w['roots']
    assert common == w_common and spec['common'] == w_spec['common'] == {'learning_rate': 0.0003, 'epochs': 1}
    assert spec['weight'] == {'openhex': 4.0} and t18['bot_weight']['used'] is False
    assert t18['selection'] == t17w['selection'] and 'openhex' not in t18['selection']
    assert t18['reference'] == t17w['reference'] and va.storage_of(t18) == 'compact-u8f16'
    assert t18['out_dir'] == 'value-t18-v1' and t18['out_dir'] != t17w['out_dir']


def test_t18_init_is_the_pinned_served_t15c():
    import value_arms as va
    from value_swap_seat import PINS
    t18 = _load('value-t18.json')
    _, spec = va.arm_spec(t18, 't18')
    arm, npz, _, pt = PINS['checkpoints/value-t15c']
    assert spec['init_from'] == 'init' and va.init_sha256(t18, spec) == pt and arm == 't15c'
    init = t18['init']
    assert (init['arm'], init['declaration'], init['pt']) == ('t15c', 'value-t15c.json', 'value-t15c-v1/t15c.pt')
    assert init['pt_sha256'] == pt and init['npz_sha256'] == npz
    assert {k: v for k, v in init.items() if k not in ('choice', 'check')} == {
        k: v for k, v in _load('value-t17w.json')['init'].items() if k not in ('choice', 'check')}


def test_replay_root_is_pinned_to_its_sealed_done_and_reviewed_declaration():
    root = _load('value-t18.json')['roots']['openhex']
    assert (root['shards'], root['declaration'], root['declaration_root']) == (
        'openhex-replay-full-value', 'openhex-replay-data.json', 'full')
    assert root['pin']['done_sha256'] == DONE_SHA == _load('value-t18.json')['launch']['done_sha256']
    assert root['pin']['openhex_commit'] == _load('openhex-replay-data.json')['openhex_commit']
    assert root['validation_games'] == 0 and root['rows'] == {'train': 124959, 'test': 23679}
    # byte-identical to #468's reviewed head 7c224ef (Codex PASS a6a993e, status ready)
    assert _sha('openhex-replay-data.json') == '2ab57a1a1c24206ae8d76ea00687267582a3cf60a37ba2a1596519d47a2a9b64'


def _sealed(tmp_path, decl, **over):
    """A replay-root DONE.json shaped like openhex_replay_native_rows writes it (extra manifest/replay digests)."""
    import value_arms as va
    made = va.declared_root(decl, 'full')
    made['roots'][0].update(manifest_sha256='m' * 64, replays_sha256='r' * 64)
    made.update(over)
    root = tmp_path / 'openhex-replay-full-value'
    root.mkdir(exist_ok=True)
    (root / 'DONE.json').write_text(json.dumps({'config': made, 'arrays_sha256': 'a' * 64,
                                                'openhex': {'commit': decl['openhex_commit']}}))
    return root


def test_declaration_root_admits_only_the_pinned_sealed_root(tmp_path):
    import value_arms as va
    decl, t18 = _load('openhex-replay-data.json'), _load('value-t18.json')
    root = _sealed(tmp_path, decl)
    pin = {'arrays_sha256': 'a' * 64, 'done_sha256': va.sha256(root / 'DONE.json'),
           'openhex_commit': decl['openhex_commit']}
    cfg = {**t18, 'roots': {'openhex': {**t18['roots']['openhex'], 'pin': pin}}}
    got = va.check_roots(cfg, tmp_path, ['openhex'])
    assert got['openhex'] == (root, decl['roots']['full']['split'])
    with pytest.raises(ValueError, match='pinned DONE.json digest'):
        va.check_roots({**cfg, 'roots': {'openhex': {**cfg['roots']['openhex'], 'pin': {**pin, 'done_sha256': DONE_SHA}}}},
                       tmp_path, ['openhex'])
    with pytest.raises(ValueError, match='needs a pin with done_sha256'):
        va.check_roots({**cfg, 'roots': {'openhex': {**cfg['roots']['openhex'], 'pin': {'arrays_sha256': 'a' * 64}}}},
                       tmp_path, ['openhex'])
    pilot = decl['roots']['pilot']['split']
    _sealed(tmp_path, decl, split=pilot)  # another root's split: not the declared full root
    with pytest.raises(ValueError, match='differs on'):
        va.check_roots(cfg, tmp_path, ['openhex'])


def test_replay_split_is_by_game():
    import value_arms as va
    decl = _load('openhex-replay-data.json')
    full = decl['roots']['full']
    (tlo, tn), (vlo, vn) = full['split']['train'], full['split']['test']
    assert tlo + tn == vlo and (tn, vn) == (1916, 364) and tn + vn == full['games']
    train, test = set(full['game_ids']['train']), set(full['game_ids']['test'])
    assert len(train) == tn and len(test) == vn and not train & test
    cut = decl['test_first_byte_below']
    assert all(hashlib.sha256(g.encode()).digest()[0] < cut for g in test)
    assert all(hashlib.sha256(g.encode()).digest()[0] >= cut for g in train)
    assert va.declared_root(decl, 'full')['split'] == full['split']
    sub = _load('value-t18.json')['gate']['subsets']
    import value_arms_gate as g
    consulted, probe, gs = (g.id_list(sub['id_lists'][k]) for k in ('consulted', 'probe', 'gs_fidelity'))
    assert consulted <= test and len(test - consulted) == 73 and len(test - consulted - gs) == 47
    assert len(test - consulted - gs - probe) == 40
    # every GoodSettler fidelity game (#452) is in this root: 211 train, 30 test (pilot: 36 train, 4 test)
    assert len(gs) == 241 and len(gs & train) == 211 and len(gs & test) == 30 and len(gs & test - consulted) == 26
    pilot = decl['roots']['pilot']['game_ids']
    assert (len(gs & set(pilot['train'])), len(gs & set(pilot['test']))) == (36, 4)
    assert not consulted & train and len(probe & test) == 8 and len(probe & train) == 32  # probe games train; never claimed


def test_id_list_refuses_a_changed_list(tmp_path):
    import value_arms_gate as g
    spec = _load('value-t18.json')['gate']['subsets']['id_lists']['consulted']
    assert len(g.id_list(spec)) == 291
    with pytest.raises(ValueError, match='pinned count or sha256'):
        g.id_list({**spec, 'sha256': '0' * 64})
    with pytest.raises(ValueError, match='pinned count or sha256'):
        g.id_list({**spec, 'count': 290})


def test_subset_masks_follow_the_sidecar_game_ids(tmp_path):
    import value_arms_gate as g
    sub = _load('value-t18.json')['gate']['subsets']
    consulted = sorted(g.id_list(sub['id_lists']['consulted']))
    gs = sorted(g.id_list(sub['id_lists']['gs_fidelity']) - set(consulted))
    probe = sorted(g.id_list(sub['id_lists']['probe']) - set(gs) - set(consulted))
    ids = {100: consulted[0], 101: probe[0], 102: 'ffffffffffffffff', 103: consulted[1], 104: gs[0]}
    (tmp_path / 'test-0000.json').write_text(json.dumps({'game_ids': {str(k): v for k, v in ids.items()}}))
    games = np.array([100, 100, 101, 102, 102, 102, 104])
    masks = g.subset_masks(sub, 'openhex', tmp_path, games)
    assert {k: (m.tolist(), n) for k, (_, m, n) in masks.items()} == {
        'all': ([True] * 7, 5),
        'unconsulted': ([False, False, True, True, True, True, False], 2),
        'unconsulted_no_probe': ([False, False, False, True, True, True, False], 1)}
    assert 'reused DEV' in masks['all'][0]
    assert g.subset_masks(sub, 'gs', tmp_path, games) == {}
    with pytest.raises(ValueError, match='do not name'):
        g.subset_masks(sub, 'openhex', tmp_path, np.array([100, 999]))


def test_t18_gate_is_t17ws_plus_forgetting_vs_t15c():
    import value_arms_gate as g
    t17w, t18 = _load('value-t17w.json'), _load('value-t18.json')
    gate, w = t18['gate'], t17w['gate']
    for key in ('tests', 'all_arms'):
        assert gate[key] == w[key]
    assert gate['capacity_arms'] == {**w['capacity_arms'], 'arms': ['t18']}
    assert {k: v for k, v in gate['control'].items() if k != 'note'} == {k: v for k, v in w['control'].items() if k != 'note'}
    f = gate['forgetting']
    assert (f['arm'], f['declaration'], f['pt_sha256']) == ('t15c', 'value-t15c.json', t18['init']['pt_sha256'])
    assert f['tests'] == dict.fromkeys(NATIVE, -0.005)
    assert gate['reported_tests'] == ['catanrl', 'gs', 'openhex'] and 'openhex' not in gate['tests']
    assert gate['compare']['arm'] == 't17w' and 'openhex' in gate['compare']['tests']
    ok = {'lcb_1pct': 0.001}
    parts = {r: ok for r in NATIVE} | {'control': {r: ok for r in NATIVE}}
    xe = {'eligible_for_next_gate': True, 'pick_minus_served': 0.0}
    checks, passed = g.verdict('t18', gate, {**parts, 'forgetting': {r: ok for r in NATIVE}}, xe, xe, [])
    assert passed is True and all(f'forgetting_{r}_auc' in checks for r in NATIVE)
    forgot = {r: ok for r in NATIVE} | {'t10': {'lcb_1pct': -0.006}}
    checks, passed = g.verdict('t18', gate, {**parts, 'forgetting': forgot}, xe, xe, [])
    assert passed is False and checks['forgetting_t10_auc'] is False
    _, passed = g.verdict('t18', gate, parts, xe, xe, [])
    assert passed is None  # a missing forgetting part never passes


def test_t18_leaves_reviewed_declarations_unchanged_and_declares_no_screen():
    assert _sha('value-t17w.json') == 'f3d8a4e0880f3735dcc38805b03b75c69d13084072fc87bdba8b480fb4f354e1'
    assert _sha('value-t17.json') == 'c4c261808e12d47d13c9b0b5ceeaa32bff3f12d94c5f3862ec4612fdd8bff78f'
    t18 = _load('value-t18.json')
    assert not list(EXP.glob('value-swap-t18*.json')) and 'sketch' in t18['screen_sketch']['status']
    assert 'not now' in t18['launch']['copy_root']
