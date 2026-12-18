import shutil
import sys

import pytest

np = pytest.importorskip('numpy')
from scripts.vpto_perf_prod_combined import combined_value  # noqa: E402
from test_tiles_accel_v3 import _v3_net, t3  # noqa: E402


@pytest.fixture
def fixture(monkeypatch):
    monkeypatch.delenv('CATAN_TILES_ACCEL', raising=False)
    w, mean, sd, rows = _v3_net()
    return t3.TilesValueNetV3.from_arrays(w, mean, sd), rows


def test_wrong_shape_before_native_call(fixture):
    net, _ = fixture
    net.wt['encoder.layers.3.linear1.weight'] = np.zeros((128, 255))
    with pytest.raises(ValueError, match='weights'):
        combined_value(net)


@pytest.mark.skipif(sys.platform != 'darwin' or not shutil.which('cc'), reason='Apple Accelerate required')
def test_exact_private_encoder(fixture, monkeypatch):
    net, rows = fixture
    checked, timed = combined_value(net), combined_value(net, verify=False)
    rows.flags.writeable = False
    for x in [rows[:1], rows[[0, 0]], rows[::-3], rows]:
        want = net.logits(x).tobytes()
        assert checked.logits(x).tobytes() == timed.logits(x).tobytes() == want
    assert '_numpy_forward_standardized' not in vars(net)
    with pytest.raises(ValueError, match='serving rows'):
        timed._numpy_forward_standardized(rows[:0])
    monkeypatch.setattr(net, '_numpy_forward_standardized', lambda x: np.zeros(len(x)))
    with pytest.raises(ArithmeticError, match='score bytes'):
        checked.logits(rows[:3])


@pytest.mark.skipif(sys.platform != 'darwin' or not shutil.which('cc'), reason='Apple Accelerate required')
def test_selected_recipient_scores(fixture, monkeypatch):
    net, rows = fixture
    checked, timed = combined_value(net), combined_value(net, verify=False)
    rows.flags.writeable = False
    for x in (rows[:17], rows[::-2], rows[[3, 2, 3, 2]]):
        ref = net.logits(x)
        for ids in ([0], [0, len(x) - 1], [0, 1, 3], range(len(x))):
            for m in (checked, timed):
                got = m.selected_logits(x, ids)
                assert got.shape == (len(ids),) and got.tobytes() == ref[list(ids)].tobytes()
    assert 'selected_logits' not in vars(net)
    for ids in ([], [-1], [1], [0, 0], [0, 3, 2], [0, 64], [False], [0, 1.0]):
        with pytest.raises(ValueError, match='indices'):
            timed.selected_logits(rows, ids)
    monkeypatch.setattr(net, '_numpy_forward_standardized', lambda x: np.zeros(len(x)))
    with pytest.raises(ArithmeticError, match='score bytes'):
        checked.selected_logits(rows, [0, 3])


@pytest.mark.skipif(sys.platform != 'darwin' or not shutil.which('cc'), reason='Apple Accelerate required')
def test_combined_prebuild(fixture, tmp_path, monkeypatch):
    from scripts import vpto_perf_prod_combined as probe

    net, rows = fixture
    artifact = tmp_path / 'local.dylib'
    tag = probe.prebuild(artifact)
    second = tmp_path / 'rebuilt.dylib'
    assert probe.prebuild(second) == tag
    assert second.read_bytes() == artifact.read_bytes()
    with pytest.raises(FileExistsError):
        probe.prebuild(artifact)

    def unavailable(*args):
        pytest.fail('unexpected compiler or second norm library')

    monkeypatch.setattr(probe.norm, '_kernel', unavailable)
    probe._kernel.cache_clear()
    compiled = combined_value(net)
    monkeypatch.setattr(probe, '_compile', unavailable)
    pin = (artifact, tag)
    built = combined_value(net, prebuilt=pin)
    for name, module in [('_SOURCE', probe.norm), ('_CORE', probe)]:
        with monkeypatch.context() as patch:
            patch.setattr(module, name, getattr(module, name) + ' ')
            with pytest.raises(ValueError, match='unqualified'):
                combined_value(net, prebuilt=pin)
    artifact.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='unqualified'):
        combined_value(net, prebuilt=pin)
    artifact.unlink()
    with pytest.raises(FileNotFoundError):
        combined_value(net, prebuilt=pin)
    assert built.logits(rows[:1]).tobytes() == compiled.logits(rows[:1]).tobytes()
    assert built.selected_logits(rows, [0, 2]).tobytes() == net.logits(rows)[[0, 2]].tobytes()


@pytest.mark.skipif(sys.platform != 'darwin' or not shutil.which('cc'), reason='Apple Accelerate required')
def test_combined_setup_blocks(fixture, tmp_path, monkeypatch):
    from catan_ai import tiles_value as tv
    from scripts import vpto_perf_prod_combined as probe
    from test_tiles_accel_v3 import _weights

    rng = np.random.default_rng(1831)
    w = _weights(rng, len(tv.tile_index()[0]), tv.PLAYER_W, tv.WIDTH - tv.G0)
    args = w, np.zeros(tv.WIDTH), np.ones(tv.WIDTH), tv.tile_index(), rng.normal(size=(24, tv.D))
    net = tv.TilesValueNet.from_arrays(*args, dtype='float64')
    lib = tmp_path / 'setup.dylib'
    pin = (lib, probe.prebuild(lib))
    checked = probe.combined_setup(net, prebuilt=pin)
    timed = probe.combined_setup(net, verify=False, prebuilt=pin)
    rows = rng.normal(size=(129, tv.WIDTH))
    rows.flags.writeable = False
    for x in (rows[:0], rows[:1], rows[:63], rows[:64], rows[:65], rows[::-1]):
        expected = net.logits(x).tobytes()
        assert checked.logits(x).tobytes() == timed.logits(x).tobytes() == expected
    assert '_numpy_forward_standardized' not in vars(net)
    for wrong in (checked, fixture[0], tv.TilesValueNet.from_arrays(*args, dtype='float32')):
        with pytest.raises(ValueError):
            probe.combined_setup(wrong)
    with pytest.raises(ValueError, match='unqualified'):
        probe.combined_setup(net, prebuilt=(lib, 'wrong'))
    original = net._numpy_forward_standardized
    monkeypatch.setattr(net, '_numpy_forward_standardized', lambda x: np.nextafter(original(x), np.inf))
    with pytest.raises(ArithmeticError):
        checked.logits(rows[:1])


@pytest.mark.skipif(sys.platform != 'darwin' or not shutil.which('cc'), reason='Apple Accelerate required')
def test_shared_tiles_are_call_local_and_preserve_selected_scores(fixture):
    net, rows = fixture
    model = combined_value(net, share_tiles=True)
    timed = combined_value(net, share_tiles=True, verify=False)
    seen = []
    linear = timed._lin

    def capture(x, name):
        if name == 'tile':
            seen.append(len(x))
        return linear(x, name)

    timed._lin = capture
    menu = rows[:17].copy()
    menu[:, net.tidx] = menu[:1, net.tidx]
    mixed = menu.copy()
    mixed[-1, net.tidx[0, 0]] += 1
    for x, width in ((menu[:3], 3), (menu[:4], 1), (menu, 1), (mixed, 17), (menu[::-1], 1)):
        x.flags.writeable = False
        expected = net.logits(x)
        for ids in ([0], list(range(0, len(x), 2)), list(range(len(x)))):
            for arm in (model, timed):
                assert arm.selected_logits(x, ids).tobytes() == expected[ids].tobytes()
            assert seen[-1] == width


@pytest.mark.skipif(sys.platform != 'darwin' or not shutil.which('cc'), reason='Apple Accelerate required')
@pytest.mark.parametrize('share', [False, True])
def test_grouped_logits_keep_game_boundaries(fixture, share, monkeypatch):
    net, rows = fixture
    checked = combined_value(net, share_tiles=share)
    timed = combined_value(net, share_tiles=share, verify=False)
    shared = rows[:4].copy()
    shared[:, net.tidx] = shared[:1, net.tidx]
    rows.flags.writeable = shared.flags.writeable = False
    groups = [rows[:1], rows[2:4], shared, rows[::-3], rows[-1:]]
    for menus in (groups[:1], groups[:2], groups, groups[::-1], [rows[:1]] * 8):
        expected = [net.logits(g).tobytes() for g in menus]
        for model in (checked, timed):
            got = model.grouped_logits(iter(menus))
            assert [v.tobytes() for v in got] == expected
    before = timed.grouped_logits(groups)
    after = timed.grouped_logits([rows[1:2], *groups[1:]])
    assert [v.tobytes() for v in before[1:]] == [v.tobytes() for v in after[1:]]
    for bad in ([], [rows[:0]], [rows[:1], rows[:0]], [rows[:1]] * 1025):
        with pytest.raises(ValueError, match='groups'):
            checked.grouped_logits(bad)
    original = net._numpy_forward_standardized
    monkeypatch.setattr(net, '_numpy_forward_standardized', lambda x: np.nextafter(original(x), np.inf))
    with pytest.raises(ArithmeticError):
        checked.grouped_logits(groups)


def test_balanced_encoder_preserves_order_and_share_flag():
    from scripts.vpto_perf_prod_combined import _blocked_encoder

    calls = []

    def encode(h, share):
        assert share
        calls.append(len(h))
        return h

    blocked = _blocked_encoder(encode)
    for n in (1, 31, 32, 33, 47, 48, 49, 244, 1024):
        calls.clear()
        rows = np.arange(n)
        np.testing.assert_array_equal(blocked(rows, True), rows)
        if n < 32:
            assert calls == [n]
        else:
            assert 2 <= min(calls) <= max(calls) <= 16
            assert max(calls) - min(calls) <= 1


@pytest.mark.skipif(sys.platform != 'darwin' or not shutil.which('cc'), reason='Apple Accelerate required')
@pytest.mark.parametrize('verify', [True, False])
def test_blocked_full_selected_and_grouped(fixture, verify):
    net, rows = fixture
    model = combined_value(net, verify=verify, share_tiles=True, block_encoder=True)
    x = rows[np.arange(67) % len(rows)].copy()
    x[:, net.tidx] = x[:1, net.tidx]
    x.flags.writeable = False
    for n in (31, 32, 33, 67):
        assert model.logits(x[:n]).tobytes() == net.logits(x[:n]).tobytes()
    ids = list(range(0, 67, 2))
    assert model.selected_logits(x, ids).tobytes() == net.logits(x)[ids].tobytes()
    groups = [x[:1], x[1:32], x[32:]]
    result = model.grouped_logits(groups)
    assert [y.tobytes() for y in result] == [net.logits(g).tobytes() for g in groups]
    assert '_numpy_forward_standardized' not in vars(net)
