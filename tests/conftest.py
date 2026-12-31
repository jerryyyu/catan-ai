import json
import os

import pytest

from catan_ai.engine import BACKEND


@pytest.fixture(autouse=True)
def isolated_pilot_storage(tmp_path, monkeypatch):
    """API tests must never write participant records, even with an inherited env."""
    monkeypatch.setenv('CATAN_PILOT_DIR', str(tmp_path / 'pilot-records'))


@pytest.fixture(scope='session')
def cython_checkpoint(tmp_path_factory):
    """The served weights bound to this Cython build, in a temporary file; None on the Python engine.

    ``scripts/bind_cython_checkpoint.py`` writes the real one after its parity games, which a bare test run has not
    played. ``tests/test_native.py`` compares the engines."""
    if BACKEND != 'cython':
        return None
    from catan_ai.experiments import source_files
    from catan_ai.parameter_planner import SERVED_CHECKPOINT
    path = tmp_path_factory.mktemp('binding') / 'planner_parameter.cython.json'
    path.write_text(json.dumps(json.loads(SERVED_CHECKPOINT.read_text()) | {'source': source_files()}))
    return path


@pytest.fixture
def fitted(cython_checkpoint, monkeypatch):
    """For tests that play a fitted planner: it loads on whichever engine is running."""
    if cython_checkpoint:
        monkeypatch.setenv('CATAN_PARAMETER_MODEL', str(cython_checkpoint))


@pytest.fixture
def engine_env(cython_checkpoint):
    """The environment of a subprocess that plays fitted planners on ``backend``."""
    def env(backend):
        chosen = {k: v for k, v in os.environ.items() if k != 'CATAN_PARAMETER_MODEL'} | {'CATAN_ENGINE': backend}
        return chosen | {'CATAN_PARAMETER_MODEL': str(cython_checkpoint)} if backend == 'cython' else chosen
    return env
