"""Paired game-level uncertainty for local latency probes, including tail latency."""
from functools import lru_cache
from itertools import product
import random

import numpy as np


def paired_stats(base, candidate):
    """Resample whole seeded games with replacement, using the same draw on both arms.

    Speed ratios use pooled time. Tail deltas are candidate minus control in ms.
    All ordered draws are enumerated through four games, then seeded Monte Carlo.
    """
    n = len(base)
    if not 1 <= n <= 8 or len(candidate) != n:
        raise ValueError('expected one to eight paired games')
    for i, (a, b) in enumerate(zip(base, candidate, strict=True)):
        if (a['seed'] != 21500000+i or not a['samples'] or
                any(a[k] != b[k] for k in ('seed', 'identity', 'replay')) or
                a['identity'] != base[0]['identity'] or
                [p for p, _ in a['samples']] != [p for p, _ in b['samples']]):
            raise ValueError('pairing or replay mismatch')
        for row in (a, b):
            elapsed = [row['wall'], *(t for _, t in row['samples'])]
            if any(not np.isfinite(t) or t <= 0 for t in elapsed):
                raise ValueError('invalid latency')
    arms = [[np.array([t for _, t in row['samples']]) for row in arm] for arm in (base, candidate)]

    @lru_cache(None)
    def estimate(draw):
        x, y = [np.concatenate([arm[i] for i in draw]) for arm in arms]
        wall = [sum(arm[i]['wall'] for i in draw) for arm in (base, candidate)]
        delta = np.percentile(y, [50, 95, 99]) - np.percentile(x, [50, 95, 99])
        return (wall[0]/wall[1], x.sum()/y.sum(), *delta)

    names = ('game_speedup', 'decision_speedup', 'p50_delta_ms', 'p95_delta_ms', 'p99_delta_ms')
    point = estimate(tuple(range(n)))
    if n == 1:
        return {k: dict(point=float(v), ci95=None) for k, v in zip(names, point)}
    rng = random.Random(173)
    draws = product(range(n), repeat=n) if n <= 4 else (rng.choices(range(n), k=n) for _ in range(5000))
    samples = [estimate(tuple(sorted(draw))) for draw in draws]
    ci = np.percentile(samples, [2.5, 97.5], axis=0, method="inverted_cdf").T
    return {k: dict(point=float(v), ci95=bounds.tolist()) for k, v, bounds in zip(names, point, ci)}
