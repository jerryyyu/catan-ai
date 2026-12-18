"""Offline R19 model-only comparison. Run via scripts/cython_run.py with one math thread.

No scheduling delay, policy calls or network. All groups must already be ready.
"""

import itertools
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from catan_ai import engine
from scripts.value_swap_seat import _v3
from scripts.vpto_perf_prod_combined import combined_value, prebuild

# Sampled nonranking menu sizes from eight R19 LocalTable DEV traces, 21500000..7.
MIXED = [
    [9, 2, 2, 2, 1, 2, 2, 2],
    [2, 2, 1, 1, 2, 2, 2, 2],
    [2, 2, 2, 2, 2, 1, 2, 2],
    [2, 2, 2, 2, 12, 2, 10, 2],
    [12, 17, 2, 32, 2, 2, 12, 2],
    [1, 2, 2, 6, 2, 2, 48, 18],
    [2, 2, 2, 15, 2, 2, 1, 2],
    [12, 2, 2, 1, 18, 2, 13, 2],
    [2, 2, 2, 2, 1, 1, 1, 2],
    [2, 5, 2, 2, 48, 2, 2, 2],
    [2, 2, 2, 2, 2, 16, 1, 2],
    [2, 48, 2, 2, 21, 2, 48, 13],
    [2, 36, 2, 2, 2, 2, 1, 2],
    [2, 2, 2, 2, 2, 2, 2, 2],
    [2, 33, 2, 2, 2, 1, 15, 2],
    [6, 12, 2, 2, 21, 2, 48, 2],
    [8, 2, 17, 18, 2, 5, 2, 2],
    [2, 2, 2, 2, 5, 2, 1, 11],
    [2, 20, 2, 2, 21, 2, 12, 2],
    [2, 2, 2, 2, 6, 2, 2, 2],
    [2, 2, 2, 2, 1, 2, 2, 1],
    [2, 18, 8, 2, 2, 2, 2, 28],
    [2, 2, 2, 2, 5, 2, 2, 1],
    [2, 2, 2, 2, 2, 2, 2, 2],
]


def benchmark(model, net, rows):
    rng = np.random.default_rng(1926)
    orders = list(itertools.permutations(range(3)))

    def naive(groups):
        scores = model.logits(np.concatenate(groups))
        return np.split(scores, np.cumsum(list(map(len, groups)))[:-1])

    paths = (lambda groups: [model.logits(g) for g in groups], naive, model.grouped_logits)
    for j in range(-1, len(MIXED)):
        for n in rng.permutation([1, 2, 3, 4, 8, 0]).tolist():
            sizes = [n] * 8 if n else MIXED[j]
            groups = [rows[rng.integers(len(rows), size=m)] for m in sizes]
            expected = [net.logits(g) for g in groups]
            times, errors = [0] * 3, [0] * 3
            for i in orders[j % 6]:
                start = time.perf_counter_ns()
                results = paths[i](groups)
                times[i] = time.perf_counter_ns() - start
                for got, ref in zip(results, expected, strict=True):
                    assert got.shape == ref.shape and got.dtype == ref.dtype == np.float64
                    errors[i] += int(np.count_nonzero(got.view(np.uint64) != ref.view(np.uint64)))
            if errors[0] or errors[2]:
                raise ArithmeticError((j, sizes, errors))
            if j >= 0:
                print(json.dumps(dict(round=j, size=n, rows=sum(sizes), ns=times, errors=errors)))


def main():
    keys = ('VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')
    if engine.BACKEND != 'cython' or any(os.environ.get(k) != '1' for k in keys):
        raise RuntimeError('need Cython and single-thread math')
    stem = 'checkpoints/value-t16v3'
    net = _v3().TilesValueNetV3(stem, dtype='float64')
    with np.load(stem + '.npz') as data:
        rows = data['parity_x']
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / 'combined.dylib'
        tag = prebuild(lib)
        print(json.dumps(dict(tag=tag, numpy=np.__version__, dtype=net.dtype_name,
                              arms=['serial', 'naive', 'grouped'])))
        benchmark(combined_value(net, verify=False, prebuilt=(lib, tag)), net, rows)


if __name__ == '__main__':
    main()
