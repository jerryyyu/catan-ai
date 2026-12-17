"""Offline frozen-trunk checks. No game data or local weights required."""
import numpy as np
import pytest

from scripts.vpto_perf_final_pool import final_pool


@pytest.fixture
def trunk():
    torch = pytest.importorskip('torch')
    from scripts.tiles_v3 import make_net_v3
    from scripts.search_head import Trunk

    t = Trunk.__new__(Trunk)
    t.torch, t.device, t.encoder = torch, 'cpu', 'v3'
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        t.net = make_net_v3(torch).eval().requires_grad_(False)
    t.d = t.net.norm.normalized_shape[0]
    t.net.norm.register_forward_hook(lambda _m, _i, y: setattr(t, '_pooled', y))
    t.mean, t.sd = torch.full((1797,), .25), torch.full((1797,), .75)
    return t


def test_pool(trunk):
    x = np.random.default_rng(7).normal(size=(35, 1797)).astype(np.float16)
    ref = trunk.features(x, chunk=16)
    seen = []
    hook = trunk.net.encoder.layers[-1].linear1.register_forward_pre_hook(
        lambda _m, args: seen.append(tuple(args[0].shape)))
    try:
        got = final_pool(trunk, x, chunk=16)
    finally:
        hook.remove()
    assert seen == [(16, trunk.d), (16, trunk.d), (3, trunk.d)]
    assert got.dtype == np.float16 and got.shape == ref.shape
    assert got.tobytes() == ref.tobytes()
    assert trunk._pooled is None
    assert final_pool(trunk, x[:0]).shape == (0, trunk.d)
    assert trunk.features(x, chunk=16).tobytes() == ref.tobytes()


def test_refuse_unsupported(trunk):
    x = np.zeros((1, 1797), np.float16)
    with pytest.raises(ValueError, match='positive'):
        final_pool(trunk, x, 0)
    trunk.net.train()
    with pytest.raises(ValueError, match='frozen'):
        final_pool(trunk, x)
    trunk.net.eval().requires_grad_(True)
    with pytest.raises(ValueError, match='frozen'):
        final_pool(trunk, x)
    trunk.encoder = 'v2'
    with pytest.raises(ValueError, match='TilesV3'):
        final_pool(trunk, x)
