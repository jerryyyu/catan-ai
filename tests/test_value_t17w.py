"""T17w (experiments/value-t17w.json): the served t15c warm-started over the full t17 mix, gated as t17 vs t16."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT))
EXP = ROOT / 'experiments'
NATIVE = ['original', 'onpolicy', 't13', 't10', 't14b']


def _load(name):
    return json.loads((EXP / name).read_text())


def test_t17w_is_the_t17_mix_warm_from_the_pinned_served_t15c():
    import value_arms as va
    from value_swap_seat import PINS
    t17, t17w = _load('value-t17.json'), _load('value-t17w.json')
    common, spec = va.arm_spec(t17w, 't17w')
    _, s17 = va.arm_spec(t17, 't17')
    assert list(t17w['arms']) == ['t17w'] and spec['data'] == s17['data'] and 'gs' in spec['data']
    assert t17w['roots'] == t17['roots'] and t17w['selection'] == t17['selection']
    assert t17w['common'] == t17['common'] and t17w['reference'] == t17['reference']
    assert va.storage_of(t17w) == va.storage_of(t17) == 'compact-u8f16'
    assert spec['init_from'] == 'init' and spec['common'] == {'learning_rate': 0.0003, 'epochs': 1}
    assert common == {**t17['common'], 'learning_rate': 0.0003, 'epochs': 1}
    assert common['schedule'] == 'cosine' and common['warmup_fraction'] == 0.03
    init = t17w['init']
    arm, npz, _, pt = PINS['checkpoints/value-t15c']
    assert (init['arm'], init['declaration'], init['pt']) == ('t15c', 'value-t15c.json', 'value-t15c-v1/t15c.pt')
    assert init['pt_sha256'] == pt and init['npz_sha256'] == npz and arm == 't15c'
    assert va.init_sha256(t17w, spec) == pt and va.init_sha256(t17, s17) is None
    assert t17w['out_dir'] not in (t17['out_dir'], 'value-t16-v1') and 'stage B' in t17w['head_polish']['note']


def test_t17w_gate_is_t17s_plus_a_descriptive_t17_comparison():
    t17, t17w = _load('value-t17.json'), _load('value-t17w.json')
    gate, g = t17w['gate'], t17['gate']
    for key in ('tests', 'all_arms', 'reported_tests'):
        assert gate[key] == g[key]
    assert gate['capacity_arms'] == {**g['capacity_arms'], 'arms': ['t17w']}
    assert {k: v for k, v in gate['control'].items() if k != 'note'} == {k: v for k, v in g['control'].items() if k != 'note'}
    assert gate['control']['arm'] == 't16' and gate['control']['tests'] == dict.fromkeys(NATIVE, -0.005)
    cmp_ = gate['compare']
    assert (cmp_['arm'], cmp_['declaration'], cmp_['receipt']) == ('t17', 'value-t17.json', 't17-gate.json')
    assert cmp_['tests'] == NATIVE + ['catanrl', 'gs'] and 'pending' in cmp_['note']


def test_t17w_does_not_change_t17s_reviewed_declaration():
    import hashlib
    blob = (EXP / 'value-t17.json').read_bytes()
    assert hashlib.sha256(blob).hexdigest() == 'c4c261808e12d47d13c9b0b5ceeaa32bff3f12d94c5f3862ec4612fdd8bff78f'


def test_init_from_init_needs_a_pin_and_refuses_another_checkpoint(tmp_path):
    import value_arms as va
    t17w = _load('value-t17w.json')
    no_pin = {**t17w, 'init': {k: v for k, v in t17w['init'].items() if k != 'pt_sha256'}}
    with pytest.raises(ValueError, match='pinned init block'):
        va.arm_spec(no_pin, 't17w')
    bad = {**t17w, 'arms': {'t17w': {**t17w['arms']['t17w'], 'init_from': 'served'}}}
    with pytest.raises(ValueError, match='reference or init'):
        va.arm_spec(bad, 't17w')
    pt = tmp_path / t17w['init']['pt']
    pt.parent.mkdir()
    pt.write_bytes(b'not t15c')
    with pytest.raises(ValueError, match='pinned init checkpoint'):
        va.load_init(None, t17w, tmp_path)


def test_init_from_init_loads_the_declared_arm_and_refuses_a_wrong_one(tmp_path):
    torch = pytest.importorskip('torch')
    import arch_bakeoff as ab
    import value_arms as va
    t17w = _load('value-t17w.json')
    net = ab.make_net(torch, 'tiles', ab.layout())
    pt = tmp_path / 't15c.pt'

    def save(**over):
        torch.save({'state': net.state_dict(), 'mean': torch.zeros(ab.WIDTH), 'sd': torch.ones(ab.WIDTH), 'size': None,
                    'value_arm': 't15c', 'config': _load('value-t15c.json'), 'smoke': False, **over}, pt)
        return {**t17w, 'init': {**t17w['init'], 'pt': str(pt), 'pt_sha256': va.sha256(pt)}}

    cfg = save()
    _, spec = va.arm_spec(cfg, 't17w')
    got, init, size = va.init_net(torch, cfg, spec, '/', ab.layout())
    assert size is None and all(torch.equal(got.state_dict()[k], v) for k, v in net.state_dict().items())
    assert va.init_sha256(cfg, spec) == va.sha256(pt) and init['value_arm'] == 't15c'
    for over in ({'value_arm': 't16'}, {'smoke': True}, {'config': _load('value-t16.json')}):
        cfg = save(**over)
        with pytest.raises(ValueError, match='is not a full t15c checkpoint'):
            va.init_net(torch, cfg, spec, '/', ab.layout())


def test_compare_is_pending_until_t17_exists(tmp_path):
    import value_arms_gate as g
    gate = _load('value-t17w.json')['gate']
    assert g.load_compare(None, gate, tmp_path) is None
    assert g.compare_receipt(gate, tmp_path, None, {}) == {
        'arm': 't17', 'status': 'pending', 'note': 'checkpoint absent when this gate ran'}
    assert g.compare_receipt({}, tmp_path, None, {}) is None
    pt = tmp_path / 'value-t17-v1' / 't17.pt'
    pt.parent.mkdir()
    torch = pytest.importorskip('torch')
    torch.save({'value_arm': 't16', 'config': _load('value-t16.json'), 'smoke': False}, pt)
    with pytest.raises(ValueError, match='is not a full t17 checkpoint'):  # present but wrong: refused, never skipped
        g.load_compare(torch, gate, tmp_path)



def test_t17w_declares_no_swap_screen_of_its_own():
    t17w = _load('value-t17w.json')
    assert not list(EXP.glob('value-swap-t17w*.json')) and 'value-swap' not in json.dumps(t17w)
    assert 'Release 16' in t17w['screen_note'] and 'own PR' in t17w['screen_note']
