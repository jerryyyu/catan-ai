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


def test_order_input_ownership_and_backend_drift(model):
    net, rows = model
    checked, timed = dense.dense_value(net), dense.dense_value(net, verify=False)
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
    with np.load(stem + '.npz') as data:
        x = data['parity_x']
    for n in (1, 2, 3, 7, 8, 17, 31, 32, 63, 64, 127, 128, 129, 257):
        probe.logits(x[np.arange(n) % len(x)])
