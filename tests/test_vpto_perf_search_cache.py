import hashlib

import numpy as np
import pytest

from scripts.vpto_perf_search_cache import load_features, save_features

pytest.importorskip('compression.zstd')


@pytest.mark.parametrize('n', [0, 1, 8191, 8192, 8193, 16385])
def test_exact_bytes(tmp_path, n):
    # All binary16 bit patterns including signed zeros and NaN payloads.
    x = np.arange(n * 9, dtype='u2').view('<f2').reshape(n, 9)[:, ::-1]
    path = tmp_path / 'features'
    digest = save_features(path, x)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    y = load_features(path, digest, x.shape)
    assert y.dtype == x.dtype and y.shape == x.shape and y.flags.c_contiguous
    assert y.tobytes() == x.tobytes()
    with pytest.raises(FileExistsError):
        save_features(path, x)


def test_refuse_wrong_identity(tmp_path):
    path = tmp_path / 'features'
    with pytest.raises(ValueError):
        save_features(path, np.zeros((5, 7)))
    digest = save_features(path, np.zeros((5, 7), '<f2'))
    with pytest.raises(ValueError, match='header'):
        load_features(path, digest, (7, 5))
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match='changed'):
        load_features(path, digest, (5, 7))
