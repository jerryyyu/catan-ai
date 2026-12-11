"""Shared multiprocessing pool helper for data-generation scripts.

Pins single-threaded BLAS/Accelerate env vars before spawning worker processes when
``workers > 1`` so multi-process self-play does not oversubscribe CPU cores on tiny
per-decision NumPy GEMMs. Setting these in the parent before ``Pool`` creation ensures
macOS ``spawn`` workers inherit them before ``numpy`` initializes.
"""
from contextlib import contextmanager
from multiprocessing import Pool
import os

_BLAS_VARS = (
    'VECLIB_MAXIMUM_THREADS',
    'OPENBLAS_NUM_THREADS',
    'OMP_NUM_THREADS',
    'MKL_NUM_THREADS',
    'NUMEXPR_NUM_THREADS',
)


@contextmanager
def single_thread_blas(workers):
    """Set 1-thread BLAS/Accelerate env vars (only those unset) while ``workers > 1`` processes are spawned.

    Spawned or subprocess workers inherit the parent's environment at start-up, before numpy loads, so many
    small per-decision GEMMs do not each start a thread pool and oversubscribe the cores. Restored on exit.
    """
    saved = None
    if workers > 1:
        saved = {k: os.environ.get(k) for k in _BLAS_VARS}
        for k in _BLAS_VARS:
            os.environ.setdefault(k, '1')
    try:
        yield
    finally:
        if saved is not None:
            for k, prev in saved.items():
                if prev is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = prev


@contextmanager
def worker_pool(workers):
    """Yield a persistent ``multiprocessing.Pool(workers)`` with 1-thread BLAS in workers."""
    saved = None
    if workers > 1:
        saved = {k: os.environ.get(k) for k in _BLAS_VARS}
        for k in _BLAS_VARS:
            os.environ.setdefault(k, '1')
    try:
        with Pool(workers) as pool:
            yield pool
    finally:
        if saved is not None:
            for k, prev in saved.items():
                if prev is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = prev
