"""OH2 (experiments/value-oh2{s,b}.json): oh1a's OpenHex fine-tune recipe on the T12 nets, each gated vs its own init."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
EXP = ROOT / 'experiments'
INITS = {'oh2s': ('value-oh2s.json', 't12s'), 'oh2b': ('value-oh2b.json', 't12b')}


def _load(name):
    return json.loads((EXP / name).read_text())


def test_oh2_declarations_bind_roots_arms_and_t12_inits():
    import value_arms as va
    import value_arms_gate as g
    oh1, t12 = _load('value-oh1.json'), _load('value-t12.json')
    pins = _load('openhex-p1et-t12-dev.json')['arm_pins']  # the T12 train receipts' model_sha256
    for arm, (name, init) in INITS.items():
        cfg = _load(name)
        assert list(cfg['arms']) == [arm] and cfg['pair']['this_arm'] == arm
        assert cfg['reference']['pt'] == f'value-t12-v1/{init}.pt'
        assert cfg['reference']['pt_sha256'] == pins[init]['pt_sha256']
        assert cfg['roots']['openhex'] == oh1['roots']['openhex']  # same pinned OpenHex rows as OH1
        assert all(cfg['roots'][r] == t12['roots'][r] for r in ('original', 'onpolicy', 't13'))
        for root in cfg['roots'].values():
            assert (EXP / root['declaration']).exists()
        common, spec = va.arm_spec(cfg, arm)
        assert common == oh1['common'] and cfg['selection'] == oh1['selection'] == ['openhex']  # oh1a's recipe
        assert spec['init_from'] == 'reference' and 'grow' not in spec and 'size' not in spec
        assert spec['data'] == ['openhex', 't13']
        assert spec['sample'] == {'t13': oh1['arms']['oh1a']['sample']['onpolicy']}  # equal-size anti-forgetting
        assert g.test_bars(cfg['gate']) == {'openhex': 0.0, 'original': -0.01, 'onpolicy': -0.01, 't13': -0.01}
        assert cfg['gate']['capacity_arms'] == {'arms': [arm], 'gain_root': 'openhex', 'gain_lcb_gt': 0.0}
        p = cfg['power']
        assert p['alternative_effect'] > cfg['gate']['capacity_arms']['gain_lcb_gt'] and p['power'] >= 0.8
        from statistics import NormalDist
        assert abs(NormalDist().cdf(p['alternative_effect'] / p['planning_sigma'] - 2.326) - p['power']) < 0.01
        assert 'order' in cfg and 'value-oh1-gate.sh' in cfg['order']
        # Codex HOLD @e5f5b3e: the OpenHex test split is reused from OH1 (which chose this recipe): DEV only
        assert 'DEV transfer screen' in cfg['gate']['evidence'] and 'after 2026-12-11' in cfg['gate']['evidence']
        assert 'DEV transfer screen' in cfg['stage']
        assert not any('per-bot' in r for r in cfg['gate']['reported'])  # value_arms_gate emits aggregates only
    s, b = _load('value-oh2s.json'), _load('value-oh2b.json')
    assert s['out_dir'] == b['out_dir'] and s['reference'] != b['reference']
    skip = ('name', 'stage', 'pair', 'reference', 'arms', 'gate', 'power', 'order', 'note')
    assert {k: v for k, v in s.items() if k not in skip} == {k: v for k, v in b.items() if k not in skip}
    assert s['gate']['evidence'] == b['gate']['evidence'] and s['gate']['tests'] == b['gate']['tests']


def test_oh2_gate_verdict_names_every_declared_test():
    import value_arms_gate as g
    cfg = _load('value-oh2b.json')
    parts = {k: {'lcb_1pct': 0.001} for k in ('openhex', 'original', 'onpolicy', 't13')}
    xe, xr = {'eligible_for_next_gate': True, 'pick_minus_served': 0.0}, {'pick_minus_served': 0.0}
    checks, passed = g.verdict('oh2b', cfg['gate'], parts, xe, xr, [])
    assert set(checks) == {'openhex_auc', 'original_auc', 'onpolicy_auc', 't13_auc', 'xeval', 'openhex_gain'} and passed
    _, passed = g.verdict('oh2b', cfg['gate'], {**parts, 't13': {'lcb_1pct': -0.011}}, xe, xr, [])
    assert passed is False  # T13 forgetting beyond the margin fails
    _, passed = g.verdict('oh2b', cfg['gate'], {**parts, 'openhex': {'lcb_1pct': -0.0001}}, xe, xr, [])
    assert passed is False
    with pytest.raises(ValueError, match='no gate class'):
        g.verdict('oh2s', cfg['gate'], parts, xe, xr, [])  # each declaration gates only its own arm


torch = pytest.importorskip('torch')
np = pytest.importorskip('numpy')
import arch_bakeoff as ab  # noqa: E402
from test_value_arms import _root  # noqa: E402


def _six_layer_reference(path):
    """A t12b-shaped checkpoint: a 4-layer net grown by 2 and then trained (its new layers no longer zero)."""
    import value_arms as va
    torch.manual_seed(3)
    base = ab.make_net(torch, 'tiles', ab.layout())
    net = ab.make_net(torch, 'tiles', ab.layout(), size={'layers': ab.TILES_LAYERS + 2})
    va.grow_from(torch, net, base.state_dict(), ab.TILES_LAYERS)
    with torch.no_grad():
        for i in (ab.TILES_LAYERS, ab.TILES_LAYERS + 1):
            for t in (net.encoder.layers[i].self_attn.out_proj.weight, net.encoder.layers[i].linear2.weight):
                t.normal_(std=2e-2)
    torch.save({'arm': 'tiles', 'value_arm': 't12b', 'state': net.state_dict(), 'mean': torch.randn(ab.WIDTH) * .1,
                'sd': 1 + torch.rand(ab.WIDTH), 'size': {'layers': ab.TILES_LAYERS + 2}}, path)
    return net.eval()


def _oh2_cfg(tmp_path, ref):
    import value_arms as va
    cfg = _load('value-oh2b.json')
    cfg['reference'] = {'pt': str(ref), 'pt_sha256': va.sha256(ref)}
    cfg['roots'] = {name: _root(tmp_path, name, lo, 12, phase_rows=10)  # 10 rows/game: both classes in every test
                    for name, lo in (('openhex', 100), ('original', 300), ('onpolicy', 500), ('t13', 700))}
    cfg['roots']['openhex']['validation_games'] = 3
    cfg['arms']['oh2b']['sample'] = {'t13': 20}
    cfg['common'].update(validation_games=3, batch=8)
    conf = tmp_path / 'oh2b.json'
    conf.write_text(json.dumps(cfg))
    return cfg, conf


def test_six_layer_init_loads_as_saved_with_step_zero_parity(tmp_path):
    """t12b (6 layers) must start from its saved state: built at the reference's size, never re-grown or zeroed."""
    import value_arms as va
    ref = tmp_path / 't12b.pt'
    saved_net = _six_layer_reference(ref)
    cfg, _ = _oh2_cfg(tmp_path, ref)
    _, spec = va.arm_spec(cfg, 'oh2b')
    net, reference, size = va.init_net(torch, cfg, spec, '/', ab.layout())
    assert size == {'layers': ab.TILES_LAYERS + 2} and len(net.encoder.layers) == ab.TILES_LAYERS + 2
    assert reference['state'].keys() == net.state_dict().keys()
    assert all(torch.equal(net.state_dict()[k], v) for k, v in reference['state'].items())
    assert bool(net.encoder.layers[ab.TILES_LAYERS].linear2.weight.abs().sum() > 0)  # not re-zeroed
    x = torch.randn(16, ab.WIDTH)
    with torch.no_grad():
        assert torch.equal(net.eval()(x), saved_net(x))  # step-zero parity: the init computes the saved net
    # the pre-OH2 path (a default-size net) cannot hold this state: the size really comes from the reference
    with pytest.raises(RuntimeError):
        ab.make_net(torch, 'tiles', ab.layout()).load_state_dict(reference['state'])
    # a declared size still wins, and a 4-layer reference (T9, OH1) still builds the default net
    four = tmp_path / 't9.pt'
    torch.save({'state': ab.make_net(torch, 'tiles', ab.layout()).state_dict(), 'mean': torch.zeros(ab.WIDTH),
                'sd': torch.ones(ab.WIDTH), 'size': None}, four)
    cfg4 = {**cfg, 'reference': {'pt': str(four), 'pt_sha256': va.sha256(four)}}
    net4, _, size4 = va.init_net(torch, cfg4, spec, '/', ab.layout())
    assert size4 is None and len(net4.encoder.layers) == ab.TILES_LAYERS
    with pytest.raises(ValueError, match='differs from the declared'):
        va.init_net(torch, {**cfg, 'reference': {**cfg['reference'], 'pt_sha256': '0' * 64}}, spec, '/', ab.layout())


def test_oh2_trains_from_a_six_layer_init_and_the_gate_scores_it_against_that_init(tmp_path):
    """End to end on synthetic shards: train records the 6-layer size and the init digest; the gate reads the
    declaration's own reference (not T9) and scores all four declared tests."""
    import value_arms as va
    import value_arms_gate as g
    ref = tmp_path / 't12b.pt'
    _six_layer_reference(ref)
    cfg, conf = _oh2_cfg(tmp_path, ref)
    out = va.main(['--config', str(conf), '--arm', 'oh2b', '--runs', '/', '--out', str(tmp_path / 'o'),
                   '--device', 'cpu', '--epochs', '1'])
    assert out['step0_parity'] is None and sorted(out['train']) == ['openhex', 't13']
    assert out['selection_val_rows'] == 3 * 10 and 9 * 10 < out['fit_rows'] <= 9 * 10 + 20  # openhex + sampled t13
    saved = torch.load(tmp_path / 'o' / 'oh2b.pt', weights_only=False)
    assert saved['size'] == {'layers': ab.TILES_LAYERS + 2} and saved['init_from_sha256'] == cfg['reference']['pt_sha256']
    assert torch.equal(saved['mean'], torch.load(ref, weights_only=False)['mean'])
    report = tmp_path / 'gate.json'
    g.main(['--config', str(conf), '--arm', 'oh2b', '--runs', '/', '--model', str(tmp_path / 'o' / 'oh2b.pt'),
            '--out', str(report), '--device', 'cpu', '--max-rows', '40'])
    gate = json.loads(report.read_text())
    assert gate['reference_sha256'] == va.sha256(ref) and gate['pass'] is None and gate['smoke']
    assert set(gate['parts']) == {'openhex', 'original', 'onpolicy', 't13'}
    assert {'openhex_gain', 't13_auc'} <= set(gate['checks']) and 'step0_parity' not in gate['checks']
