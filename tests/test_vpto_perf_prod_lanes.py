from concurrent.futures import ThreadPoolExecutor
import shutil

import pytest

np = pytest.importorskip('numpy')

from scripts import vpto_perf_prod_lanes as probe  # noqa: E402
from test_tiles_accel_v3 import _v3_net, t3  # noqa: E402


@pytest.fixture
def sample(monkeypatch):
    if not shutil.which('cc'):
        pytest.skip('offline probe requires cc')
    monkeypatch.delenv('CATAN_TILES_ACCEL', raising=False)
    for name in ('VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        monkeypatch.setenv(name, '1')
    w, mean, sd, rows = _v3_net()
    return t3.TilesValueNetV3.from_arrays(w, mean, sd), rows


@pytest.mark.parametrize('lanes', [2, 3])
def test_menu_order_and_lifetime(sample, lanes):
    net, rows = sample
    with probe.lane_value(net, lanes=lanes, verify=False) as timed, probe.lane_value(net, lanes=lanes) as checked:
        for size in (1, 5, 6, 7, 19, 33, 65):
            x = rows[np.arange(size) % len(rows)][::-1]
            x.flags.writeable = False
            ref = net.logits(x)
            y = timed.logits(x)
            np.testing.assert_allclose(y, ref, atol=1e-12, rtol=1e-12)
            if y.tobytes() == ref.tobytes():
                assert checked.logits(x).tobytes() == ref.tobytes()
            else:  # Different BLAS builds can choose different GEMM reduction orders.
                with pytest.raises(ArithmeticError):
                    checked.logits(x)
        with ThreadPoolExecutor(1) as other, pytest.raises(RuntimeError, match='original thread'):
            other.submit(timed.logits, rows[:1]).result()
    with pytest.raises(RuntimeError, match='within context'):
        timed.logits(rows[:1])
    assert '_numpy_forward_standardized' not in vars(net)


def test_control_and_drift(sample, monkeypatch):
    net, rows = sample
    for lanes in (True, 1, 2., 4):
        with pytest.raises(ValueError), probe.lane_value(net, lanes=lanes):
            pytest.fail()
    with monkeypatch.context() as patch:
        patch.setenv('VECLIB_MAXIMUM_THREADS', '2')
        with pytest.raises(ValueError, match='single-thread'), probe.lane_value(net, lanes=2):
            pytest.fail()
    with probe.lane_value(net, lanes=2) as checked:
        monkeypatch.setattr(net, '_numpy_forward_standardized', lambda x: np.full(len(x), 100.))
        with pytest.raises(ArithmeticError):
            checked.logits(rows[np.arange(7) % len(rows)])
