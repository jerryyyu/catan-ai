"""OH2 (experiments/value-oh2{s,b}.json): oh1a's OpenHex fine-tune recipe on the T12 nets, each gated vs its own init."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'experiments'


def _load(name):
    return json.loads((EXP / name).read_text())


torch = pytest.importorskip('torch')
np = pytest.importorskip('numpy')
from scripts import arch_bakeoff as ab
from test_value_arms import _root


def _six_layer_reference(path):
    """A t12b-shaped checkpoint: a 4-layer net grown by 2 and then trained (its new layers no longer zero)."""
    from scripts import value_arms as va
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
    from scripts import value_arms as va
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
    from scripts import value_arms as va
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
