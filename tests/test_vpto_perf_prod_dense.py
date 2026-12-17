from pathlib import Path

import pytest

np = pytest.importorskip('numpy')

from scripts import vpto_perf_prod_dense as dense  # noqa: E402
from test_tiles_accel_v3 import _v3_net, t3  # noqa: E402


@pytest.fixture
def model(monkeypatch):
    monkeypatch.delenv('CATAN_TILES_ACCEL', raising=False)
    w, mean, sd, rows = _v3_net()
    return t3.TilesValueNetV3.from_arrays(w, mean, sd), rows


@pytest.mark.parametrize('compact', [False, True])
def test_order_input_ownership_and_backend_drift(model, compact):
    net, rows = model
    checked = dense.dense_value(net, compact=compact)
    timed = dense.dense_value(net, verify=False, compact=compact)
    rows.flags.writeable = False
    for x in (rows[:0], rows[:1], rows[::9], rows[::-1], rows[[1, 0, 1, 2, 2]]):
        ref = net.logits(x)
        got = timed.logits(x)
        np.testing.assert_allclose(got, ref, atol=1e-12, rtol=1e-12)
        # Different BLAS shapes can change low bits on non-target builds.
        if got.tobytes() == ref.tobytes():
            assert checked.logits(x).tobytes() == ref.tobytes()
        else:
            with pytest.raises(ArithmeticError):
                checked.logits(x)
    assert '_numpy_forward_standardized' not in vars(net)
    with pytest.raises(ValueError):
        dense.dense_value(checked)


def test_byte_guard_detects_one_ulp(model, monkeypatch):
    net, rows = model
    checked = dense.dense_value(net)

    def altered(net, x):
        return np.nextafter(t3.TilesValueNetV3._numpy_forward_standardized(net, x), np.inf)

    monkeypatch.setattr(dense, '_dense', altered)
    with pytest.raises(ArithmeticError):
        checked.logits(rows[:1])


def test_refuse_other_precision(monkeypatch):
    monkeypatch.delenv('CATAN_TILES_ACCEL', raising=False)
    w, mean, sd, _ = _v3_net()
    with pytest.raises(ValueError):
        dense.dense_value(t3.TilesValueNetV3.from_arrays(w, mean, sd, dtype='float32'))


def test_local_r19_exact():
    stem = 'checkpoints/value-t16v3'
    if not Path(stem + '.npz').exists():
        pytest.skip('local R19 checkpoint required')
    model = t3.TilesValueNetV3(stem, dtype='float64')
    probe = dense.dense_value(model)
    compact = dense.dense_value(model, compact=True)
    with np.load(stem + '.npz') as data:
        x = data['parity_x']
    for n in (1, 2, 3, 7, 8, 17, 31, 32, 63, 64, 127, 128, 129, 257):
        rows = x[np.arange(n) % len(x)]
        probe.logits(rows)
        compact.logits(rows)



def test_placement_blocks_and_guard(monkeypatch, model):
    from catan_ai import tiles_value as tv
    from test_tiles_accel_v3 import _weights

    rng = np.random.default_rng(778)
    w = _weights(rng, len(tv.tile_index()[0]), tv.PLAYER_W, tv.WIDTH - tv.G0)
    args = w, np.zeros(tv.WIDTH), np.ones(tv.WIDTH), tv.tile_index(), rng.normal(size=(24, tv.D))
    net = tv.TilesValueNet.from_arrays(*args, dtype='float64')
    checked, timed = dense.dense_setup(net), dense.dense_setup(net, verify=False)
    rows = rng.normal(size=(257, tv.WIDTH))
    rows.flags.writeable = False
    for x in (rows[:0], rows[:1], rows[:63], rows[:64], rows[:65], rows[::-1]):
        ref = net.logits(x)
        got = timed.logits(x)
        np.testing.assert_allclose(got, ref, atol=1e-12, rtol=1e-12)
        if got.tobytes() == ref.tobytes():
            assert checked.logits(x).tobytes() == ref.tobytes()
        else:
            with pytest.raises(ArithmeticError):
                checked.logits(x)
    assert '_numpy_forward_standardized' not in vars(net)
    for wrong in (checked, model[0], tv.TilesValueNet.from_arrays(*args, dtype='float32')):
        with pytest.raises(ValueError):
            dense.dense_setup(wrong)
    monkeypatch.setattr(dense, '_encode', lambda net, h: np.zeros_like(h[:, -1]))
    with pytest.raises(ArithmeticError):
        checked.logits(rows[:1])


def test_local_placement_exact():
    stem = 'checkpoints/value_tiles_va_p1'
    if not Path(stem + '.npz').exists():
        pytest.skip('local P1 checkpoint required')
    probe = dense.dense_setup(dense.TilesValueNet(stem, dtype='float64'))
    with np.load(stem + '.npz') as data:
        x = data['parity_x']
    for n in (12, 65, 144, 257, 512):
        probe.logits(x[np.arange(n) % len(x)])


def test_only_compact_batch_shrinks_last_projection(model, monkeypatch):
    net, rows = model
    widths = []
    project = dense._project

    def capture(net, x, key, sep='.'):
        if key.endswith('self_attn.out_proj'):
            widths.append(x.shape[1])
        return project(net, x, key, sep)

    monkeypatch.setattr(dense, '_project', capture)
    for compact, n, expected in ((False, 3, 8), (True, 1, 8), (True, 3, 1)):
        widths.clear()
        dense.dense_value(net, verify=False, compact=compact).logits(rows[:n])
        assert widths == [24] * (dense.LAYERS - 1) + [expected]


def test_shared_first_projection(model, monkeypatch):
    import shutil
    if not shutil.which('cc'):
        pytest.skip('offline probe requires a C compiler')
    net, rows = model
    checked = dense.shared_value(net)
    timed = dense.shared_value(net, verify=False)
    widths = []
    project = dense._project

    def capture(net, x, key, sep='.'):
        if key == 'encoder.layers.0.self_attn.in_proj':
            widths.append(x.shape[:2])
        return project(net, x, key, sep)

    monkeypatch.setattr(dense, '_project', capture)
    x = rows[:7].copy()
    x[:, net.tidx] = x[0, net.tidx]
    mixed = x.copy()
    mixed[-1, net.tidx[0, 0]] += 1
    for batch, shape in [(x, (1, 54)), (mixed, (7, 24)), (x[::-1], (1, 54)), (x[:3], (3, 24))]:
        batch.flags.writeable = False
        ref = net.logits(batch)
        got = timed.logits(batch)
        assert widths[-1] == shape
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)
        if got.tobytes() == ref.tobytes():
            assert checked.logits(batch).tobytes() == ref.tobytes()
        else:
            with pytest.raises(ArithmeticError):
                checked.logits(batch)
    assert '_ln' not in vars(net) and '_numpy_forward_standardized' not in vars(net)


def test_shared_real_offer_order(monkeypatch):
    from test_vpto_perf_v3 import Planner, _offers, fast, vh

    stem = 'checkpoints/value-t16v3'
    if not Path(stem + '.npz').exists():
        pytest.skip('local v3 checkpoint required')
    monkeypatch.delenv('CATAN_TILES_ACCEL', raising=False)
    net = t3.TilesValueNetV3(stem, dtype='float64')
    quick = Planner(t3.V3ServingNet(dense.shared_value(net)))
    stock = Planner(t3.V3ServingNet(net))
    seen = nonempty = 0
    for _, seat, view, _, _, _ in _offers(range(51, 53), 160, 3):
        stock.net.bind(view)
        quick.net.bind(view)
        expected = vh.to_ranked(stock, view, seat)
        assert fast.ranked(quick, view, seat) == expected
        seen += 1
        nonempty += bool(expected)
    assert seen >= 20 and nonempty
