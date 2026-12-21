import hashlib
import platform
from pathlib import Path
import shutil
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.vpto_perf_gs_strided import VARIANT, patched_source, probe_runtime  # noqa: E402


def test_refuse_drift():
    with pytest.raises(ValueError, match='unexpected GoodSettler source'):
        patched_source(b'')


@pytest.mark.skipif(not Path('/usr/bin/patch').exists(), reason='needs patch')
def test_pinned_patch():
    source = ROOT / 'tools/openhex/goodsettler_accel.cpp'
    assert hashlib.sha256(patched_source(source.read_bytes())).hexdigest() == VARIANT


@pytest.mark.skipif(platform.system() != 'Darwin' or not shutil.which('c++'), reason='requires Accelerate')
def test_masked_and_batched_parity(tmp_path):
    np = pytest.importorskip('numpy')
    from tools.openhex import goodsettler_accel as gs

    if not (gs.HOME / 'weights/model.safetensors').is_file():
        pytest.skip('requires pinned local GoodSettler installation')
    original = gs.CPP_SOURCE
    reference = gs.AccelRuntime(build_dir=tmp_path / 'reference')
    trial = probe_runtime()
    assert gs.CPP_SOURCE == original
    assert trial.identity['accel_binary_sha256'] != reference.identity['accel_binary_sha256']
    rng = np.random.default_rng(42)
    for count in (1, 4, 2, 1):
        obs = rng.random((count, gs.OBS_SIZE), dtype=np.float32)
        hidden = rng.random((count, gs.GRU_HIDDEN), dtype=np.float32)
        for mask in (None, rng.random((count, gs.NUM_ACTIONS)) > .8):
            expected = reference.policy.forward_batch(obs, hidden, mask)
            actual = trial.policy.forward_batch(obs, hidden, mask)
            for x, y in zip(expected, actual, strict=True):
                assert x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes()
