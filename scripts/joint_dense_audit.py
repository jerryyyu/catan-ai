"""Read-only #307 diagnostics. Positive gains mean lower loss. No gate changes."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from scripts import joint_dense as d

HEAD = '259794bb3e047ced47382418e21f05eb4fc3cd3f'


def pinned(path, pin):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError(f'changed receipt {path}')
    return json.loads(raw)


def effects(original, before, after):
    if original.keys() != before.keys() or after.keys() != before.keys():
        raise ValueError('missing head')
    output = {}
    for key, (b, n) in before.items():
        a, m = original[key]
        c, k = after[key]
        if not (m == n == k and n > 0 and np.isfinite([a, b, c]).all() and min(a, b, c) >= 0):
            raise ValueError('unmatched metric')
        output[key] = dict(rows=n, original=a, canonical=b, dense=c,
                           counter_gain=a-b, training_gain=b-c, net_gain=a-c)
    return output


def paired(rows):
    """Paired whole-game draws, turn-weighted absolute gains for Brier and NLL."""
    matrix = np.asarray(rows, dtype=np.float64)
    if (matrix.shape != (len(rows), 5) or not len(rows) or not np.isfinite(matrix).all()
            or (matrix < 0).any() or (matrix[:, 0] < 1).any() or (matrix[:, 0] % 1).any()
            or (matrix[:, [1, 3]] > matrix[:, :1]).any()):
        raise ValueError('invalid game')
    rng = np.random.default_rng(d.CONFIG['seed'])
    diff = matrix[:, 1:3] - matrix[:, 3:5]
    stats = np.column_stack((matrix[:, 0], diff))
    draws = []
    for start in range(0, d.CONFIG['bootstrap'], 32):
        n = min(32, d.CONFIG['bootstrap']-start)
        batch = stats[rng.integers(len(rows), size=(n, len(rows)))].sum(1)
        draws.append(batch[:, 1:]/batch[:, :1])
    return np.quantile(np.concatenate(draws), [.025, .975], axis=0).T.tolist()


def audit(roles, games, result):
    groups = defaultdict(list)
    for shard, seed in roles:
        groups[shard.split('-')[0]].append(str(seed))
    if (set(games) != {str(seed) for _, seed in roles} or len(games) != len(roles)
            or any(set(groups) | {'all'} != result[k].keys() for k in ('original', 'before', 'after'))):
        raise ValueError('unmatched DEV')
    groups['all'] = list(games)
    report = {}
    for source, ids in groups.items():
        gains = effects(*(result[k][source] for k in ('original', 'before', 'after')))
        rows = [games[i] for i in ids]
        intervals = paired(rows)
        totals = np.sum(rows, axis=0)
        for j, key in enumerate(('end_brier', 'end_nll')):
            metric = gains[key]
            if (metric['rows'] != totals[0] or not np.allclose(
                    totals[[1+j, 3+j]]/totals[0], [metric['canonical'], metric['dense']], rtol=1e-5, atol=1e-7)):
                raise ValueError('inconsistent DEV scores')
            metric['training_gain_ci95'] = intervals[j]
        report[source] = dict(games=len(ids), metrics=gains)
    return report


def run(parent, folder, pin):
    meta = pinned(parent, d.PARENT)
    result = pinned(folder/'DONE.json', pin)
    if (result['parent'] != d.PARENT or result['revision'] != dict(head=HEAD, dirty=False)
            or result['config'] != d.CONFIG or result['backend'] != 'cython' or result['device'] != 'mps'
            or result['checkpoint'] != d.sha256(folder/'epoch-1.pt')
            or result['dev_columns'] != ['ends', 'brier_sum_before', 'nll_sum_before',
                                         'brier_sum_after', 'nll_sum_after']):
        raise ValueError('unexpected producer')
    games = pinned(folder/'dev.json', result['dev_sha256'])
    report = audit(meta['roles']['dev'], games, result)
    return dict(receipt=pin, sources=report, exploratory=True)


if __name__ == '__main__':
    print(json.dumps(run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]), allow_nan=False))
