from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.vpto_perf_balanced_f32 import balanced_forward

np = pytest.importorskip('numpy')


def _model(fn):
    mod = SimpleNamespace(HAS_ACCELERATE=True, forward_global_f32=fn)
    return SimpleNamespace(np=np, dtype_name='float32', mean=np.zeros(2), _native_mod=mod, _native_engine=object())


@pytest.mark.parametrize('n', [*range(130), 160, 161, 193, 225, 255, 256, 257, 513])
def test_no_new_short_tail(n):
    sizes = []

    def forward(engine, x, out, standardize):
        assert not standardize and x.flags.c_contiguous and x.dtype == np.float32
        sizes.append(len(x))
        out[:] = x[:, 0]

    rows = np.arange(n * 4).reshape(n, 4)[:, ::2]
    result = balanced_forward(_model(forward), rows, standardize=False, verify=False)
    assert result.tobytes() == rows[:, 0].astype(np.float32).tobytes()
    assert all(32 <= size < 64 for size in sizes[:-1])
    if n:
        assert sizes[-1] == (n % 128 if 0 < n % 128 < 32 else 32 + n % 32)
    for boundary in range(128, n, 128):
        assert boundary in np.cumsum(sizes)


def test_reject_drift_and_invalid_inputs():
    def forward(engine, x, out, standardize):
        out[:] = -0. if len(x) == 65 else 0.

    net = _model(forward)
    with pytest.raises(ArithmeticError, match='128, 193'):
        balanced_forward(net, np.zeros((193, 2)))
    with pytest.raises(ValueError, match='matrix'):
        balanced_forward(net, np.zeros((3, 3)))
    net.dtype_name = 'float64'
    with pytest.raises(ValueError, match='float32'):
        balanced_forward(net, np.zeros((3, 2)))


@pytest.mark.parametrize('name', ['value_tiles_va_p1', 'value-t16v3'])
def test_checkpoint_global_bytes(monkeypatch, name):
    from catan_ai.tiles_value import TilesValueNet
    from scripts.value_swap_seat import _v3
    from scripts.vpto_perf_v3 import global_forward

    stem = 'checkpoints/' + name
    if not Path(stem + '.npz').exists():
        pytest.skip('local export required')
    monkeypatch.setenv('CATAN_TILES_ACCEL', '1')
    kind = TilesValueNet if name == 'value_tiles_va_p1' else _v3().TilesValueNetV3
    net = kind(stem, dtype='float32')
    if net._native_engine is None or not net._native_mod.HAS_ACCELERATE:
        pytest.skip('native Accelerate required')
    global_forward(net)
    rng = np.random.default_rng(2006)
    z = rng.standard_normal((513, len(net.mean)), dtype=np.float32)
    for standardize, x in [(False, z), (True, z * net.sd + net.mean)]:
        for n in [0, 1, 33, 63, 64, 65, 97, 127, 128, 129, 161, 193, 225, 256, 513]:
            expected = net._native_forward(x[:n], standardize)
            actual = balanced_forward(net, x[:n], standardize=standardize)
            assert actual.tobytes() == expected.tobytes()


def test_qk8_requires_explicit_kernel_and_checks_unsplit_tail():
    calls = []

    def global_kernel(engine, x, out, standardize):
        calls.append(('global', len(x)))
        out[:] = x[:, 0]

    def qk8(engine, x, out, standardize):
        calls.append(('qk8', len(x)))
        out[:] = x[:, 0]
        if len(x) == 1:
            out[:] = -0.

    net = _model(global_kernel)
    rows = np.zeros((129, 2))
    with pytest.raises(ValueError, match='forward_qk8_f32'):
        balanced_forward(net, rows, qk8=True, verify=False)
    net._native_mod.forward_qk8_f32 = qk8
    with pytest.raises(ArithmeticError, match='128, 129'):
        balanced_forward(net, rows, qk8=True)
    assert calls == [('qk8', 32)] * 4 + [('global', 128), ('qk8', 1), ('global', 1)]
    calls.clear()
    balanced_forward(net, rows[:1])
    assert calls == [('global', 1)]
