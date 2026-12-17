"""Opt-in offline timing of encoder-v3 action-trace qualification only.

Call bind_tiles(config, workers=N) under a guarded main in scripts/cython_run.py.
This is not full arena admission. No CLI, scheduler or policy uses this by default.
The caller budgets N processes and must release competing pools first.
"""
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

from scripts import openhex_arena as arena

THREADS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')


def _check_runtime():
    from catan_ai.engine import BACKEND

    if BACKEND != 'cython' or os.environ.get('CATAN_TILES_ACCEL') != '1':
        raise arena.AdmissionRefused('parallel qualification requires Cython and CATAN_TILES_ACCEL=1')
    for name in THREADS:
        if os.environ.get(name) != '1':
            raise arena.AdmissionRefused(f'parallel qualification requires {name}=1')


def _one(job):
    policy, seed, dtype = job
    _check_runtime()
    (digest,) = arena._traces(policy, seed, 1, dtype)
    return digest


def bind_tiles(config, *, workers: int):
    """Keep the arena responsible for dispatch, comparison, binding and attestation.

    Spawn lazily inside the trace callback (after bind_tiles clears the ambient dtype).
    Map in seed order so differing_seeds and both hashes use the original order.
    """
    if type(workers) is not int or workers < 1:
        raise ValueError('workers must be a positive integer')
    if workers == 1:
        return arena.bind_tiles(config, trace=arena._traces)

    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        def trace(policy, seed, games, dtype):
            if not arena._fast_v3(policy):
                return arena._traces(policy, seed, games, dtype)
            _check_runtime()
            jobs = ((policy, s, dtype) for s in range(seed, seed + games))
            return list(pool.map(_one, jobs))

        return arena.bind_tiles(config, trace=trace)
