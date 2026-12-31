"""Regression and parity tests for fast TilesValueNet / ValueNetV2 forward pass and deepcopy."""
import json
import math

import numpy as np
import pytest

from catan_ai.experiments import source_files
from catan_ai.parameter_planner import DEFAULT
from catan_ai import tiles_value as tv


@pytest.fixture(autouse=True)
def _temp_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / 'model.json'
    path.write_text(json.dumps({'schema': 1, 'weights': DEFAULT, 'source': source_files()}))
    monkeypatch.setenv('CATAN_PARAMETER_MODEL', str(path))


def test_tiles_value_net_rejects_invalid_dtype():
    with pytest.raises(ValueError, match='unsupported TilesValueNet dtype'):
        tv.TilesValueNet(dtype='float16')
    with pytest.raises(ValueError, match='unsupported TilesValueNet dtype'):
        with tv.use_tiles_dtype('bfloat16'):
            pass


@pytest.mark.skipif(not tv.TILES_V1.with_suffix('.npz').exists(), reason='local tiles weights missing')
def test_tiles_value_net_f64_exact_and_f32_parity_and_scoped_opt_in(monkeypatch):
    monkeypatch.delenv('CATAN_TILES_ACCEL', raising=False)
    data = np.load(f'{tv.TILES_V1}.npz')
    px = data['parity_x']
    pl = data['parity_logit']

    net64 = tv.TilesValueNet(tv.TILES_V1)
    assert net64.dtype is np.float64
    got64 = net64.logits(px)
    assert got64.dtype == np.float64
    # Verify exact bitwise equality against naive un-transposed reference matmul.
    x = (np.asarray(px, dtype=np.float64) - net64.mean) / net64.sd
    tile, player, glob = tv.tokenize(np, x, net64.tidx)
    def ref_ln(h, name):
        mu = h.mean(-1, keepdims=True)
        var = ((h - mu) ** 2).mean(-1, keepdims=True)
        return (h - mu) / np.sqrt(var + tv.LN_EPS) * net64.w[f'{name}.weight'] + net64.w[f'{name}.bias']
    def ref_lin(h, name):
        return h @ net64.w[f'{name}.weight'].T + net64.w[f'{name}.bias']
    h = np.concatenate([ref_lin(tile, 'tile'), ref_lin(player, 'player'), ref_lin(glob, 'glob')[:, None]], 1) + net64.embed
    for i in range(tv.LAYERS):
        p = f'encoder.layers.{i}'
        hn = ref_ln(h, f'{p}.norm1')
        n, t, _ = hn.shape
        hd = tv.D // tv.HEADS
        qkv = hn @ net64.w[f'{p}.self_attn.in_proj_weight'].T + net64.w[f'{p}.self_attn.in_proj_bias']
        q, k, v = (qkv[..., j * tv.D:(j + 1) * tv.D].reshape(n, t, tv.HEADS, hd).transpose(0, 2, 1, 3) for j in range(3))
        s = q @ k.transpose(0, 1, 3, 2) / math.sqrt(hd)
        s = np.exp(s - s.max(-1, keepdims=True))
        a = (s / s.sum(-1, keepdims=True)) @ v
        h = h + ref_lin(a.transpose(0, 2, 1, 3).reshape(n, t, tv.D), f'{p}.self_attn.out_proj')
        f = np.maximum(ref_lin(ref_ln(h, f'{p}.norm2'), f'{p}.linear1'), 0.)
        h = h + ref_lin(f, f'{p}.linear2')
    ref64 = ref_lin(ref_ln(h[:, -1], 'norm'), 'head')[:, 0]
    assert net64._native_engine is None
    assert np.array_equal(got64, ref64)

    # Ambient environment variable must NOT bypass default float64 precision.
    monkeypatch.setenv('CATAN_TILES_DTYPE', 'float32')
    net_env = tv.load_tiles_value_net(tv.TILES_V1)
    assert net_env.dtype is np.float64
    assert np.array_equal(net_env.logits(px), got64)

    # Opt-in float32 via explicit kwarg or scoped use_tiles_dtype context manager.
    net32 = tv.TilesValueNet(tv.TILES_V1, dtype='float32')
    assert net32.dtype is np.float32
    got32 = net32.logits(px)
    assert got32.dtype == np.float32
    assert float(np.max(np.abs(got32 - pl))) < 1e-5
    assert float(np.max(np.abs(got32 - got64))) < 1e-5

    with tv.use_tiles_dtype('float32'):
        net32_scoped = tv.load_tiles_value_net(tv.TILES_V1)
        assert net32_scoped.dtype is np.float32
        assert np.array_equal(net32_scoped.logits(px), got32)
    assert tv.current_tiles_dtype() == 'float64'
