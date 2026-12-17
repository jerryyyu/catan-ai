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
