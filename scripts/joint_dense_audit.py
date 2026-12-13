"""Read-only #307 diagnostics. Positive gains mean lower loss. No gate changes."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts import joint_dense as d
from scripts.artifact_guard import publish, refuse_existing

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


POLISH = '37f76b5b3ff06f06dd016a83a1bed2eab2af13656cdff8d2efa41a3acf420913'


def polish_panel(folder):
    # The #304 panel contains both Full500 and its linear readout on stored inputs.
    fit = pinned(folder/'DONE.json', POLISH)
    if (fit['parent'] != d.PARENT or fit['checkpoint'] != d.sha256(folder/'value.pt')
            or fit['source'] != dict(head='858e047bd8355e41b45049df6d1a98edf843fac7', dirty=False)):
        raise ValueError('unexpected polish fit')
    return pinned(folder/'dev.json', fit['dev_sha256']), fit


def add_comparators(roles, games, report, stored, fit):
    """Join by seed, never by file order. The two producers group shards differently."""
    if set(stored) != set(games) or len(stored) != len(roles):
        raise ValueError('unmatched polish panel')
    groups = defaultdict(list)
    for shard, seed in roles:
        groups[shard.split('-')[0]].append(str(seed))
    groups['all'] = list(games)
    for source, ids in groups.items():
        ref = fit['overall'] if source == 'all' else fit['dev'][source]
        old = np.asarray([stored[i] for i in ids], dtype=np.float64)
        new = np.asarray([games[i] for i in ids], dtype=np.float64)
        if (old.shape != (len(ids), 5) or not np.array_equal(old[:, 0], new[:, 0])
                or ref['rows'] != old[:, 0].sum() or ref['games'] != len(ids)):
            raise ValueError('unmatched handoffs')
        metrics = report[source]['metrics']
        for arm, name in enumerate(('original', 'polish')):
            baseline = old[:, 1+2*arm:3+2*arm]
            intervals = paired(np.column_stack((old[:, 0], baseline, new[:, 3:5])))
            for j, key in enumerate(('brier', 'nll')):
                value = float(baseline[:, j].sum()/ref['rows'])
                metric = metrics['end_'+key]
                if (abs(value-ref[key][arm]) > 1e-10
                        or (arm == 0 and abs(value-metric['original']) > 1e-6)):
                    raise ValueError('inconsistent stored scores')
                # Use per-game sums for both sides of the point estimate and interval.
                metric['vs_'+name] = dict(baseline=value, gain=value-float(new[:, 3+j].sum()/ref['rows']),
                                          gain_ci95=intervals[j])


def run(parent, folder, pin, polish=None):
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
    out = dict(receipt=pin, parent=d.PARENT, sources=report, exploratory=True,
               bootstrap=d.CONFIG['bootstrap'], seed=d.CONFIG['seed'])
    if polish is not None:
        add_comparators(meta['roles']['dev'], games, report, *polish_panel(polish))
        out['polish_receipt'] = POLISH
    return out


def write_report(path, report, revision):
    if revision['dirty'] or not revision['head'] or d.source_revision() != revision:
        raise ValueError('unverified audit source')
    raw = json.dumps(dict(report, audit_revision=revision), allow_nan=False).encode()
    publish(path, lambda tmp: tmp.write_bytes(raw))
    return d.sha256(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('pin')
    parser.add_argument('--polish', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.out:
        refuse_existing(args.out)
    revision = d.source_revision()
    report = run(args.parent, args.folder, args.pin, args.polish)
    if args.out:
        print(write_report(args.out, report, revision), args.out)
    else:
        print(json.dumps(report, allow_nan=False))
