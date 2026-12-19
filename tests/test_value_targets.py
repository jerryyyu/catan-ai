"""value_stream optional arm keys: ``aux`` (C, multi-target value heads) and ``seat_weight`` (D, our-seat weighting)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
np = pytest.importorskip('numpy')

AUX = {'margin': {'weight': 0.5, 'scale': 5.0}, 'rank': {'weight': 0.25}}


def _cfg(tmp, **arm):
    from test_value_stream import _synth_cfg
    cfg, path = _synth_cfg(tmp)
    cfg['common']['epochs'] = 1
    cfg['arms']['s'].update(arm)
    path.write_text(json.dumps(cfg))
    return cfg, path


def _train(path, out):
    import value_arms as va
    return va.main(['--config', str(path), '--arm', 's', '--runs', '/', '--out', str(out), '--device', 'cpu',
                    '--stream', '--read-workers', '1'])


def test_aux_targets_from_producer_columns():
    import value_stream as vs
    arrays = {'final_vp': np.asarray([[10, 7, 9, 3], [6, 10, 2, 2], [8, 8, 1, 0]], np.uint8),
              'rank': np.asarray([1, 2, 1], np.uint8)}
    margin, rank = vs.aux_targets(arrays, np.arange(3))
    assert margin.tolist() == [1.0, -4.0, 0.0] and rank.tolist() == [0, 1, 0]
    margin, rank = vs.aux_targets({}, np.arange(2))   # a pre-loop root: no targets
    assert np.isnan(margin).all() and rank.tolist() == [-1, -1]


def test_seat_multiplier_reads_the_bot_column_or_the_root_class():
    import value_stream as vs
    sw = {'ours': 1.0, 'other': 0.3, 'roots': {'a': 'bot', 'b': 'other'}, 'bot_ours': [0]}
    arrays = {'bot': np.asarray([0, 1, 2, 0], np.int16)}
    assert vs.seat_multiplier(sw, 'a', arrays, np.arange(4)).tolist() == pytest.approx([1.0, .3, .3, 1.0])
    assert vs.seat_multiplier(sw, 'b', {}, np.arange(2)).tolist() == pytest.approx([.3, .3])
    assert vs.seat_multiplier(None, 'a', arrays, np.arange(4)).tolist() == [1.0] * 4
    with pytest.raises(ValueError, match='bot column'):
        vs.seat_multiplier(sw, 'a', {}, np.arange(2))


@pytest.mark.parametrize('bad, match', [
    ({'aux': {'margin': {'weight': 1}}}, 'exactly'),
    ({'aux': {'value': {'weight': 1}}}, 'unknown'),
    ({'aux': {'rank': {'weight': 0}}}, 'positive'),
    ({'seat_weight': {'ours': 1, 'other': .3, 'roots': {'a': 'ours'}}}, 'every trained root'),
    ({'seat_weight': {'ours': 1, 'other': .3, 'roots': {'a': 'bot', 'b': 'ours'}}}, 'bot_ours'),
    ({'seat_weight': {'ours': 1, 'other': 0, 'roots': {'a': 'ours', 'b': 'ours'}}}, 'positive'),
])
def test_bad_options_refuse(tmp_path, bad, match):
    pytest.importorskip('torch')
    _, path = _cfg(tmp_path, **bad)
    with pytest.raises(ValueError, match=match):
        _train(path, tmp_path / 'out')


def test_aux_heads_train_beside_an_unchanged_serving_state(tmp_path):
    torch = pytest.importorskip('torch')
    _, plain = _cfg(tmp_path / 'p')
    _, multi = _cfg(tmp_path / 'm', aux=AUX)
    a, b = _train(plain, tmp_path / 'p' / 'run'), _train(multi, tmp_path / 'm' / 'run')
    pa = torch.load(tmp_path / 'p' / 'run' / 's.pt', weights_only=False)
    pb = torch.load(tmp_path / 'm' / 'run' / 's.pt', weights_only=False)
    assert set(pa['state']) == set(pb['state']) and 'aux_state' not in pa   # serving format unchanged
    assert set(pb['aux_state']) == {'margin.weight', 'margin.bias', 'rank.weight', 'rank.bias'}
    assert pb['aux'] == AUX and b['aux'] == AUX
    assert set(b['history'][0]['train_aux']) == {'margin', 'rank'}
    assert all(np.isfinite(v) for v in b['history'][0]['train_aux'].values())
    assert a['fit_rows'] == b['fit_rows']
    # the aux loss moves the shared trunk: the served win net differs from the plain run's
    assert any(not torch.equal(pa['state'][k], pb['state'][k]) for k in pa['state'])


def test_unit_seat_weights_equal_no_seat_weight_bit_for_bit(tmp_path):
    torch = pytest.importorskip('torch')
    _, plain = _cfg(tmp_path / 'p')
    _, unit = _cfg(tmp_path / 'u', seat_weight={'ours': 1.0, 'other': 1.0, 'roots': {'a': 'bot', 'b': 'other'},
                                                 'bot_ours': [0]})
    _, down = _cfg(tmp_path / 'd', seat_weight={'ours': 1.0, 'other': 0.3, 'roots': {'a': 'ours', 'b': 'other'}})
    a, u, d = (_train(p, p.parent / 'run') for p in (plain, unit, down))
    assert [h['train_loss'] for h in a['history']] == [h['train_loss'] for h in u['history']]
    pa, pu, pd = (torch.load(p.parent / 'run' / 's.pt', weights_only=False) for p in (plain, unit, down))
    assert all(torch.equal(pa['state'][k], pu['state'][k]) for k in pa['state'])
    assert any(not torch.equal(pa['state'][k], pd['state'][k]) for k in pa['state'])
    assert pd['seat_weight']['other'] == 0.3 and d['seat_weight']['roots'] == {'a': 'ours', 'b': 'other'}


def test_c01_variant_declarations_differ_from_c01v_only_in_the_arm_keys():
    base = json.loads((ROOT / 'experiments/loop/c01/loop-c01-value.json').read_text())
    want = {'c01vm': {'aux'}, 'c01vs': {'seat_weight'}, 'c01vms': {'aux', 'seat_weight'}}
    for arm, keys in want.items():
        cfg = json.loads((ROOT / f'experiments/valtargets/{arm}.json').read_text())
        for k in ('roots', 'init', 'common', 'seeds', 'selection', 'storage', 'streaming'):
            assert cfg[k] == base[k], (arm, k)
        spec, ref = cfg['arms'][arm], base['arms']['loop_c01_value']
        assert set(spec) - set(ref) == keys
        assert {k: v for k, v in spec.items() if k not in keys | {'purpose'}} == \
            {k: v for k, v in ref.items() if k != 'purpose'}
        if 'seat_weight' in spec:
            assert sorted(spec['seat_weight']['roots']) == sorted(base['roots'])
