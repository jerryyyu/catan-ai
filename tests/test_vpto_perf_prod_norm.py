import shutil

import pytest

np = pytest.importorskip('numpy')

from scripts import vpto_perf_prod_norm as probe  # noqa: E402
from test_tiles_accel_v3 import _v3_net, t3  # noqa: E402


@pytest.fixture
def model(monkeypatch):
    if not shutil.which('cc'):
        pytest.skip('offline probe requires a C compiler')
    monkeypatch.delenv('CATAN_TILES_ACCEL', raising=False)
    w, mean, sd, rows = _v3_net()
    return t3.TilesValueNetV3.from_arrays(w, mean, sd), rows


def test_intermediates_and_strides(model):
    net, _ = model
    local = probe.normalized_value(net)
    x = np.random.default_rng(11).normal(size=(4, 24, 128))
    x[0] = 1
    x.flags.writeable = False
    for h in (x, x[::-1], x[:, -1], x[:, ::2], x[:0]):
        assert local._ln(h, 'norm').tobytes() == net._ln(h, 'norm').tobytes()
    assert '_ln' not in vars(net)


def test_refuses_wrong_layout_and_detects_drift(model, monkeypatch):
    net, _ = model
    local = probe.normalized_value(net)
    for x in (np.ones((1, 127)), np.ones((2, 128), dtype=np.float32)):
        with pytest.raises(ValueError):
            local._ln(x, 'norm')
    monkeypatch.setattr(net, '_ln', lambda h, name: np.full_like(h, 123.))
    with pytest.raises(ArithmeticError, match='LayerNorm'):
        local._ln(np.ones((1, 128)), 'norm')
    monkeypatch.setitem(net.w, 'norm.weight', np.ones(128)[::-1])
    with pytest.raises(ValueError):
        local._ln(np.ones((1, 128)), 'norm')


@pytest.mark.parametrize('verify', [True, False])
def test_rejects_changed_reduction_order(model, verify):
    net, _ = model
    local = probe.normalized_value(net, verify=verify)
    x = np.asfortranarray(np.random.default_rng(1301).normal(size=(8, 24, 128)))
    with pytest.raises(ValueError, match='feature axis'):
        local._ln(x, 'norm')


def test_end_to_end(model):
    net, rows = model
    timed = probe.normalized_value(net, verify=False)
    checked = probe.normalized_value(net)
    for x in (rows[:1], rows[::-3], rows[[1, 0, 1]]):
        ref = net.logits(x)
        got = timed.logits(x)
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)
        if got.tobytes() == ref.tobytes():
            assert checked.logits(x).tobytes() == ref.tobytes()
        else:
            with pytest.raises(ArithmeticError):
                checked.logits(x)


def test_prebuilt_without_compiler_and_stale_artifact(model, tmp_path, monkeypatch):
    net, rows = model
    path = tmp_path / 'offline.so'
    tag = probe.prebuild(path)
    ref = probe.normalized_value(net, verify=False)
    with pytest.raises(FileExistsError):
        probe.prebuild(path)

    def unavailable(*args):
        pytest.fail('unexpected compiler invocation')

    monkeypatch.setattr(probe, '_compile', unavailable)
    built = probe.normalized_value(net, prebuilt=(path, tag), verify=False)
    for x in (rows[:1], rows[::-3]):
        assert built.logits(x).tobytes() == ref.logits(x).tobytes()
    with monkeypatch.context() as patch:
        patch.setattr(probe, '_SOURCE', probe._SOURCE + ' ')
        with pytest.raises(ValueError, match='unqualified'):
            probe.normalized_value(net, prebuilt=(path, tag))
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='unqualified'):
        probe.normalized_value(net, prebuilt=(path, tag))
    path.unlink()
    with pytest.raises(FileNotFoundError):
        probe.normalized_value(net, prebuilt=(path, tag))
    assert built.logits(rows[:1]).tobytes() == ref.logits(rows[:1]).tobytes()


def test_setup_compact_native(model, tmp_path, monkeypatch):
    from catan_ai import tiles_value as tv
    from scripts import vpto_perf_prod_dense as dense
    from test_tiles_accel_v3 import _weights

    rng = np.random.default_rng(1330)
    w = _weights(rng, len(tv.tile_index()[0]), tv.PLAYER_W, tv.WIDTH - tv.G0)
    args = w, np.zeros(tv.WIDTH), np.ones(tv.WIDTH), tv.tile_index(), rng.normal(size=(24, tv.D))
    net = tv.TilesValueNet.from_arrays(*args, dtype='float64')
    path = tmp_path / 'norm.so'
    artifact = path, probe.prebuild(path)
    checked = probe.normalized_setup(net, prebuilt=artifact)
    timed = probe.normalized_setup(net, verify=False)
    widths = []
    project = dense._project

    def capture(net, x, key, sep='.'):
        if key.endswith('self_attn.out_proj'):
            widths.append(x.shape[1])
        return project(net, x, key, sep)

    monkeypatch.setattr(dense, '_project', capture)
    rows = rng.normal(size=(129, tv.WIDTH))
    rows.flags.writeable = False
    for x in (rows[:0], rows[:1], rows[:63], rows[:64], rows[:65], rows[::-1]):
        ref = net.logits(x)
        widths.clear()
        got = timed.logits(x)
        if len(x) == 129:
            assert widths == [24, 24, 24, 1] * 2 + [24, 24, 24, 8]
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)
        if got.tobytes() == ref.tobytes():
            assert checked.logits(x).tobytes() == ref.tobytes()
        else:
            with pytest.raises(ArithmeticError):
                checked.logits(x)
    assert '_ln' not in vars(net)
    for wrong in (checked, model[0], tv.TilesValueNet.from_arrays(*args, dtype='float32')):
        with pytest.raises(ValueError):
            probe.normalized_setup(wrong)
