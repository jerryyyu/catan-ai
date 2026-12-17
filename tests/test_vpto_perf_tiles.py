"""Offline final-token qualification against the unchanged native kernel."""
import platform

import numpy as np
import pytest

from catan_ai import tiles_value as tv


@pytest.mark.parametrize('entry', ['forward_global_f32', 'forward_query_f32', 'forward_interleaved_f32', 'forward_packed_f32',
                                   'forward_qk8_f32'])
def test_compact_final_layer_byte_parity(monkeypatch, entry):
    native = pytest.importorskip('catan_ai._tiles_accel')
    if entry != 'forward_global_f32' and not (native.HAS_ACCELERATE and platform.machine() == 'arm64'):
        pytest.skip('query probe requires Apple Silicon')
    forward = getattr(native, entry)
    monkeypatch.delenv('CATAN_TILES_ACCEL', raising=False)
    rng = np.random.default_rng(193)
    d, ffn = tv.D, 256
    shapes = {'tile': (d, 116), 'player': (d, 27), 'glob': (d, 20), 'head': (1, d), 'norm': (d,)}
    for i in range(tv.LAYERS):
        p = f'encoder.layers.{i}.'
        shapes.update({p + k: s for k, s in {
            'norm1': (d,), 'norm2': (d,), 'self_attn.in_proj': (3*d, d),
            'self_attn.out_proj': (d, d), 'linear1': (ffn, d), 'linear2': (d, ffn),
        }.items()})
    w = {}
    for key, shape in shapes.items():
        sep = '_' if key.endswith('in_proj') else '.'
        w[key + sep + 'weight'] = rng.normal(1 if len(shape) == 1 else 0, .04, shape)
        w[key + sep + 'bias'] = rng.normal(0, .02, shape[0])
    net = tv.TilesValueNet.from_arrays(
        w, rng.normal(size=tv.WIDTH), rng.uniform(.5, 2, tv.WIDTH),
        tv.tile_index(), rng.normal(size=(24, d)), dtype='float32',
    )
    net._build_native_engine(native)
    engine = net._native_engine
    # Alternate sizes to catch stale padding and workspace reuse after a grow.
    for b in (0, 1, 16, 17, 15, 32, 33, 23, 24, 25, 129, 128, 127, 3):
        rows = rng.normal(size=(b, tv.WIDTH)).astype('float32')
        if entry in ('forward_packed_f32', 'forward_qk8_f32') and b in (16, 17, 32, 33, 128):
            rows[1:] = rows[0]
            if b != 16:
                rows[1::3, 0] += 1
                rows[2::4, 500] -= 1
                rows[:, -1] = np.arange(b)
        for standardize in (True, False):
            reference = np.empty(b, dtype='float32')
            result = np.full_like(reference, np.nan)
            native.forward_f32(engine, rows, reference, standardize)
            forward(engine, rows, result, standardize)
            assert np.isfinite(result).all()
            assert result.tobytes() == reference.tobytes(), (b, standardize)
            native.forward_f32(engine, rows, result, standardize)
            assert result.tobytes() == reference.tobytes()
    with pytest.raises(ValueError, match='out must'):
        forward(engine, rows, result[:-1])
