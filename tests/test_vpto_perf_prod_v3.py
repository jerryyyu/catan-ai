from pathlib import Path

import pytest

np = pytest.importorskip('numpy')

from scripts.value_swap_seat import _v3  # noqa: E402
from scripts.vpto_perf_prod_v3 import query_block  # noqa: E402
from test_tiles_accel_v3 import _v3_net  # noqa: E402


def test_opt_in_is_local_and_requires_numpy_float64():
    w, mean, sd, rows = _v3_net()
    cls = _v3().TilesValueNetV3
    net = cls.from_arrays(w, mean, sd)
    before = net.logits(rows).tobytes()
    fast = query_block(net)
    assert fast is not net and fast.w is net.w
    assert '_numpy_forward_standardized' not in vars(net)
    assert fast.logits(rows).tobytes() == net.logits(rows).tobytes() == before
    for invalid in (fast, object(), cls.from_arrays(w, mean, sd, dtype='float32')):
        with pytest.raises(ValueError):
            query_block(invalid)


def test_v3_query_block_parity():
    w, mean, sd, rows = _v3_net()
    net = _v3().TilesValueNetV3.from_arrays(w, mean, sd)
    fast = query_block(net)
    for n in (0, 1, 2, 7, 8, 9, 23, 24, 25, 63, 64, 65, 129):
        x = np.tile(rows, (5, 1))[::2][:n]
        assert fast.logits(x).tobytes() == net.logits(x).tobytes()
        z = net.standardize(x)
        assert fast.forward_standardized(z).tobytes() == net.forward_standardized(z).tobytes()


def test_release_weights_when_available():
    stem = Path(__file__).resolve().parents[1] / 'checkpoints/value-t16v3'
    if not stem.with_suffix('.npz').exists():
        pytest.skip('local R19 export unavailable')
    net = _v3().TilesValueNetV3(stem, dtype='float64')
    fast = query_block(net)
    with np.load(stem.with_suffix('.npz')) as data:
        x = data['parity_x']
    for n in (1, 7, 8, 9, 32, 64, 127, 128, 129):
        rows = x[np.arange(n) % len(x)]
        assert fast.logits(rows).tobytes() == net.logits(rows).tobytes()
