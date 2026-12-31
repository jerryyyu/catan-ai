"""Parity and regression tests for single-pass direct shard generation and persistent worker pools."""
import json
import os

import pytest

from catan_ai.experiments import source_files
from catan_ai.parameter_planner import DEFAULT

from scripts import _worker_env


@pytest.fixture(autouse=True)
def _temp_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / 'model.json'
    path.write_text(json.dumps({'schema': 1, 'weights': DEFAULT, 'source': source_files()}))
    monkeypatch.setenv('CATAN_PARAMETER_MODEL', str(path))


def test_worker_pool_pins_and_restores_blas_env(monkeypatch):
    monkeypatch.delenv('VECLIB_MAXIMUM_THREADS', raising=False)
    monkeypatch.setenv('OPENBLAS_NUM_THREADS', '4')
    observed = {}

    class _FakePool:
        def __init__(self, n):
            observed['n'] = n
            observed['veclib'] = os.environ.get('VECLIB_MAXIMUM_THREADS')
            observed['openblas'] = os.environ.get('OPENBLAS_NUM_THREADS')

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(_worker_env, 'Pool', _FakePool)
    with _worker_env.worker_pool(4) as pool:
        assert isinstance(pool, _FakePool)
    assert observed == {'n': 4, 'veclib': '1', 'openblas': '4'}
    assert 'VECLIB_MAXIMUM_THREADS' not in os.environ
    assert os.environ['OPENBLAS_NUM_THREADS'] == '4'
