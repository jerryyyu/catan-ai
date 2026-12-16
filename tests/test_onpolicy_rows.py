"""value-data-vpto-500k (scripts/onpolicy_rows.py) and its consumer value-t19: declaration, lineups, resume, gate."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT))
EXP = ROOT / 'experiments'
DECL = EXP / 'value-data-vpto-500k.json'


def _ready(tmp_path, **changes):
    cfg = {**json.loads(DECL.read_text()), 'status': 'ready', **changes}
    path = tmp_path / 'decl.json'
    path.write_text(json.dumps(cfg))
    return path


def test_production_refuses_until_selected_and_ready(tmp_path):
    import onpolicy_rows as op
    with pytest.raises(op.Refused, match='selected_seat is null'):
        op.load_config(DECL)
    raw = json.loads(DECL.read_text())
    with pytest.raises(op.Refused, match='not ready'):
        op.load_config(_ready(tmp_path, status='predeclared', selected_seat=raw['seat_options']['vp']))
    with pytest.raises(op.Refused, match='not one of'):
        op.load_config(_ready(tmp_path, selected_seat='plugin:scripts.value_swap_seat:make_r15_seat:x'))
    for key in ('vpto', 'vp'):
        cfg = op.load_config(_ready(tmp_path, selected_seat=raw['seat_options'][key]))
        assert cfg['seats']['ours'] == raw['seat_options'][key]


def test_seat_options_are_the_two_r16_stack_factories_on_t15c():
    from value_swap_seat import FACTORY_BASES, PINS
    raw = json.loads(DECL.read_text())
    assert raw['seat_options'] == {
        'vpto': 'plugin:scripts.value_swap_seat:make_r16_vp_to_seat:checkpoints/value-t15c',
        'vp': 'plugin:scripts.value_swap_seat:make_r16_vplace_seat:checkpoints/value-t15c'}
    assert {'make_r16_vp_to_seat', 'make_r16_vplace_seat'} <= set(FACTORY_BASES)
    assert 'checkpoints/value-t15c' in PINS
    assert raw['seats']['gs'] == 'plugin:tools.openhex.goodsettler:make:uniform'
    assert raw['seats']['catanrl'] == 'plugin:tools.openhex.catanrl:make:openhex-v2-tight-batch'


def test_lineups_hold_50_25_25_in_every_block_and_shard():
    import onpolicy_rows as op
    cfg = op.load_config(DECL, smoke_seat='vpto')
    names = [op.lineup(cfg, 21500000 + i, i)[0] for i in range(8)]
    assert names == ['self', 'self', 'gs3', 'crl3'] * 2
    full = json.loads(DECL.read_text())
    assert full['shard_games'] % full['lineup_cycle'] == 0
    for i in range(400):
        name, labels, rotation = op.lineup(cfg, 21000000 + i, i)
        assert labels == cfg['lineups'][name]['seats'] and labels[0] == 'ours' and 0 <= rotation < 4
        assert rotation == op.lineup(cfg, 21000000 + i, i)[2]   # a function of the seed only


def test_split_shards_and_seed_blocks():
    import onpolicy_rows as op
    from check_seed_blocks import declared, intervals
    raw = json.loads(DECL.read_text())
    assert raw['split'] == {'train': [21000000, 475000], 'test': [21475000, 25000]}
    cfg = {**raw, 'seats': {'ours': 'x', **raw['seats']}}
    plan = op.shards_of(cfg)
    assert len(plan) == 100 and plan[0] == ('train', 0, 21000000, 0) and plan[-1] == ('test', 4, 21495000, 20000)
    mine = declared(raw, [], 'mine')
    assert mine and all(lo >= 21000000 and hi <= 21500107 for lo, hi, _ in mine)
    others = [(lo, hi, src) for lo, hi, src in intervals(ROOT) if 'value-data-vpto-500k' not in str(src)]
    assert not [(lo, hi, s) for lo, hi, s in others for a, b, _ in mine if lo <= b and hi >= a]


def _fake_shard(out, stem_name):
    import onpolicy_rows as op
    stem = out / stem_name
    for kind, path in op.shard_paths(stem).items():
        path.write_bytes(kind.encode())
    op.ok_path(stem).parent.mkdir(exist_ok=True)
    op.ok_path(stem).write_text(json.dumps({'sha256': {k: hashlib.sha256(k.encode()).hexdigest()
                                                       for k in op.SHARD_FILES}}))
    return stem


def test_resume_counts_only_hash_matched_shards_and_clears_partials(tmp_path):
    import onpolicy_rows as op
    stem = _fake_shard(tmp_path, 'train-0000')
    assert op.complete(stem) is not None
    op.shard_paths(stem)['replays.jsonl.gz'].write_bytes(b'tampered')
    assert op.complete(stem) is None
    partial = tmp_path / 'train-0001'
    op.shard_paths(partial)['npz'].write_bytes(b'half')
    assert op.complete(partial) is None
    assert op.clear_partial(partial) == ['train-0001.npz'] and not list(tmp_path.glob('train-0001*'))
    # ok markers live outside the names the shard inventory globs (train_value_v2.iter_shards)
    assert not [p for p in tmp_path.glob('train-*.json')]


def test_t19_is_t17w_plus_the_vpto_root_warm_from_t15c():
    import value_arms as va
    t17w, t19 = (json.loads((EXP / n).read_text()) for n in ('value-t17w.json', 'value-t19.json'))
    common, spec = va.arm_spec(t19, 't19')
    _, sw = va.arm_spec(t17w, 't17w')
    assert spec['data'] == sw['data'] + ['vpto'] and spec['sample'] == {'vpto': 9000000}
    assert {k: v for k, v in t19['roots'].items() if k != 'vpto'} == t17w['roots']
    assert t19['roots']['vpto']['declaration'] == 'value-data-vpto-500k.json'
    for key in ('init', 'reference', 'selection', 'common', 'storage'):
        assert t19[key] == t17w[key]
    assert spec['init_from'] == 'init' and va.init_sha256(t19, spec) == t17w['init']['pt_sha256']
    assert common == {**t17w['common'], 'learning_rate': 0.0003, 'epochs': 1}
    gate = t19['gate']
    for key in ('tests', 'all_arms', 'control'):
        assert gate[key] == t17w['gate'][key]
    assert gate['capacity_arms']['arms'] == ['t19'] and gate['forgetting']['arm'] == 't15c'
    assert gate['forgetting']['pt_sha256'] == t17w['init']['pt_sha256']
    assert set(gate['forgetting']['tests']) == set(gate['control']['tests'])
    decl = json.loads(DECL.read_text())
    from train_value_v2 import DATA_KEYS
    assert all(k in decl or k == 'roots' for k in DATA_KEYS)
