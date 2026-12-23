"""Screens get the same 1-thread BLAS pinning as data generation (#88): arena and parallel screen workers."""
import inspect
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from _worker_env import _BLAS_VARS, single_thread_blas  # noqa: E402


def test_single_thread_blas_pins_unset_vars_for_children_and_restores(monkeypatch):
    for k in _BLAS_VARS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv('OMP_NUM_THREADS', '3')  # an explicit setting is respected
    with single_thread_blas(8):
        out = subprocess.run([sys.executable, '-c', 'import os, json; print(json.dumps({k: os.environ.get(k) for k in %r}))'
                              % (list(_BLAS_VARS),)], capture_output=True, text=True, check=True).stdout
    child = __import__('json').loads(out)
    assert child['VECLIB_MAXIMUM_THREADS'] == '1' and child['OPENBLAS_NUM_THREADS'] == '1'
    assert child['OMP_NUM_THREADS'] == '3'
    assert 'VECLIB_MAXIMUM_THREADS' not in os.environ and os.environ['OMP_NUM_THREADS'] == '3'


def test_single_worker_leaves_env_alone(monkeypatch):
    monkeypatch.delenv('VECLIB_MAXIMUM_THREADS', raising=False)
    with single_thread_blas(1):
        assert 'VECLIB_MAXIMUM_THREADS' not in os.environ


def test_arena_and_screen_runner_pools_are_pinned():
    from tools.openhex import arena
    assert 'single_thread_blas(workers)' in inspect.getsource(arena.run_games)
    from scripts import arena_watch
    assert 'single_thread_blas(workers)' in inspect.getsource(arena_watch.run_games)
    source = (ROOT / 'scripts' / 'parallel_search_eval.py').read_text()
    assert 'single_thread_blas(args.process_cap), ThreadPoolExecutor(' in source
