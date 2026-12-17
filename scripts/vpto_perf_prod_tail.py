"""Estimate phase headroom from a verified --f64 log, without rerunning games.

python -m scripts.vpto_perf_prod_tail path/to/solo.log
This is a sensitivity analysis. It assumes unchanged actions, all other phases
fixed, and a uniform speedup within the chosen phase. It cannot predict actual
end-to-end improvements or substitute for a matched replay.
"""
from collections import Counter
import json

import numpy as np


def phase_budget(samples, target_ms):
    """Recompute the pooled p95 after scaling individual phases, retaining all calls."""
    phases, times = zip(*samples)
    t = np.asarray(times, dtype=float)
    if not np.isfinite(target_ms) or target_ms <= 0 or not np.all(np.isfinite(t) & (t > 0)):
        raise ValueError('invalid time')
    p95 = float(np.percentile(t, 95))
    counts = Counter(p for p, v in samples if v >= p95)
    masks = {'all_setup': np.array([p.startswith('setup_') for p in phases]),
             'actions': np.array([p == 'actions' for p in phases])}
    estimates = {}
    for name, mask in masks.items():
        def scaled(fraction, mask=mask):
            return float(np.percentile(np.where(mask, t * fraction, t), 95))

        floor = scaled(0)
        required = None
        if p95 <= target_ms:
            required = 1.
        elif floor <= target_ms:
            low, high = 0., 1.
            for _ in range(36):
                mid = (low + high) / 2
                if scaled(mid) <= target_ms:
                    low = mid
                else:
                    high = mid
            required = 1 / low if low else None
        estimates[name] = dict(calls=int(mask.sum()), zero_cost_p95_ms=floor,
                               half_cost_p95_ms=scaled(.5), required_speedup=required)
    return dict(p95_ms=p95, target_ms=target_ms, at_or_above_p95=counts, hypothetical=estimates)


def analyze(lines):
    from scripts.vpto_perf_prod import matching_model
    from scripts.vpto_perf_prod_stats import paired_stats

    meta, warm, init, accel, *games, summary = [json.loads(s) for s in lines if s.startswith('{"')]
    variants = ['native', 'f64']
    if (meta['variants'] != variants or not init['build']['accelerate'] or not accel['tiles_sha256']
            or meta['path'] not in ('solo', 'ladder') or meta['geometry'] != (meta['path'] == 'ladder')):
        raise ValueError('expected matched f64 probe')
    arms = {name: [] for name in variants}
    for i, row in enumerate(games):
        name = variants[(i % 2) ^ ((i // 2) % 2)]
        if row['variant'] != name or not matching_model(row['identity'], warm['identity'], name):
            raise ValueError('unexpected order or identity')
        arms[name].append(dict(row, identity=warm['identity']))
    if paired_stats(*arms.values()) != summary['paired']:
        raise ValueError('paired summary mismatch')
    pooled = {k: [pair for row in rows for pair in row['samples']] for k, rows in arms.items()}
    return {k: phase_budget(pooled['f64'], .7 * np.percentile([v for _, v in calls], 95))
            for k, calls in pooled.items()}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=argparse.FileType('r'))
    print(json.dumps(analyze(parser.parse_args().log), indent=2))
