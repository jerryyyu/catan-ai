import ctypes as ct
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.openhex.catanrl_residual import build, verify  # noqa: E402


@pytest.mark.skipif(not shutil.which('c++'), reason='native residual tests need a C++ compiler')
def test_residual_kernel_keeps_addition_order_and_signed_zero(tmp_path):
    target = tmp_path / 'kernel'
    pin = build(target)
    binary, verified = verify(target)
    assert verified == pin
    library = ct.CDLL(str(binary))
    for name, term_count in (('forward_two', 2), ('forward_four', 4)):
        fn = getattr(library, name)
        fn.argtypes = [ct.c_void_p] * (term_count + 2) + [ct.c_int] * 3 + [ct.c_ssize_t] * 2
        fn.restype = None
        update = np.tile(np.array([1e8, -0., 1, -5], dtype=np.float32), (2, 2, 1))
        previous = np.full_like(update, -0.)
        additions = [np.tile(np.array([-1e8, -0., 1, 2], dtype=np.float32), (2, 2, 1))]
        additions.extend(np.full_like(update, -0.) for _ in range(term_count - 2))
        if term_count == 4:
            additions[-1][:, :, 0] = 3
        valid = np.array([[[1], [0]]], dtype=np.float32)
        summed = update.copy()
        for addition in additions:
            summed = summed + addition
        activated = np.where(summed < 0, np.float32(0), summed)
        expected = (previous + activated) * valid
        tensors = (update, previous, *additions, valid)
        fn(*(x.ctypes.data for x in tensors), *update.shape, 0, 1)
        assert update.tobytes() == expected.tobytes()

    with binary.open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError, match='differs from its local build receipt'):
        verify(target)


def test_local_critic_topology_aggregation_and_residual_parity(monkeypatch):
    from hashlib import sha256

    from tools.openhex.catanrl import SPEC, critic_artifact
    from tools.openhex.catanrl_native_graph import DEFAULT as graph_build, SparseAggregation
    from tools.openhex.catanrl_residual import DEFAULT as residual_build, FusedResidual
    from tools.openhex.catanrl_worker import load_local_critic

    fixture = Path(__file__).resolve().parents[1] / 'runs/catanrl-local-critic-parity/rows.npz'
    adapter, pin = critic_artifact('openhex-v1-fused-residual')
    required = (fixture, adapter, graph_build / 'build.json', residual_build / 'build.json')
    if not all(path.is_file() for path in required):
        pytest.skip('requires the local adapter, kernels and sealed trade rows')
    torch = pytest.importorskip('torch')
    openhex = pytest.importorskip('catanrl.bridge.openhex')
    assert sha256(fixture.read_bytes()).hexdigest() == (
        'fadcb14eee35d5f76d212947431655f01185ee993366a90538a1baeb41d48dfd'
    )
    with np.load(fixture) as archive:
        calls = [archive[key] for key in sorted(archive.files)]
    monkeypatch.chdir(fixture.parents[2])
    native, _ = openhex.native_for(SPEC, device='cpu')
    factory = load_local_critic(adapter, pin)
    baseline = [factory(native, tight_batch=True)._values(rows) for rows in calls]
    for options in ({'shared_topology': True},
                    {'shared_topology': True, 'sparse': SparseAggregation(graph_build)},
                    {'shared_topology': True, 'sparse': SparseAggregation(graph_build),
                     'residual': FusedResidual(residual_build)}):
        with torch.inference_mode():
            critic = factory(native, tight_batch=True, **options)
            predictions = [critic._values(rows) for rows in calls]
        for expected, observed in zip(baseline, predictions, strict=True):
            np.testing.assert_array_equal(observed, expected)
