"""Paired joint-network arms at the GoodSettler table: one seat against three qualified accel GoodSettler seats.

Every arm plays the same (seed, rotation) games; arms are interleaved so a partial run stays balanced. One JSON line
per game is appended to ``--out`` (rerunning resumes), and ``--read`` reports each arm's win share and every pair's
seed-clustered paired difference. GoodSettler is an evaluation opponent only.

    python scripts/cython_run.py -- env CATAN_TILES_ACCEL=1 CATAN_ARENA_TILES_DTYPE=float32 \\
        python scripts/joint_pv_arena.py --config experiments/joint-pv-q1.json --out runs/q1.jsonl --workers 5
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import multiprocessing
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

GS = 'plugin:tools.openhex.goodsettler_accel:make:uniform'
KEEP = ('seed', 'rotation', 'candidate_won', 'winner_position', 'vp', 'turns', 'actions', 'truncated', 'rejected',
        'bridge_errors', 'fallbacks', 'reply_fallbacks', 'crash', 'healthy', 'seconds')


def _play(task):
    from tools.openhex.arena import play_game
    arm, spec, seed, rotation = task
    row, think = play_game(seed, rotation, [spec, GS, GS, GS], 5000)
    think.sort()
    return {'arm': arm, **{k: row[k] for k in KEEP}, 'think_ms_mean': sum(think) / max(len(think), 1),
            'think_ms_p95': think[int(.95 * len(think))] if think else None}


def read(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    arms = {}
    for r in rows:
        arms.setdefault(r['arm'], {})[r['seed'], r['rotation']] = r
    out = {'arms': {}, 'pairs': {}}
    for arm, games in arms.items():
        k, n = sum(r['candidate_won'] for r in games.values()), len(games)
        out['arms'][arm] = {'games': n, 'win_pct': round(100 * k / n, 2),
                            'se': round(100 * math.sqrt(k / n * (1 - k / n) / n), 2),
                            'unhealthy': sum(not r['healthy'] for r in games.values()),
                            'truncated': sum(r['truncated'] for r in games.values()),
                            'think_ms': round(sum(r['think_ms_mean'] for r in games.values()) / n, 2)}
    names = list(arms)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            out['pairs'][f'{a} - {b}'] = paired(arms[a], arms[b])
    return out


def paired(a, b):
    """Seed-clustered paired difference in points of win share, with its two-sided 95% interval."""
    seeds = {}
    for key in a.keys() & b.keys():
        seeds.setdefault(key[0], []).append(a[key]['candidate_won'] - b[key]['candidate_won'])
    d = [sum(v) / len(v) for v in seeds.values() if len(v) == 4]
    n = len(d)
    if n < 2:
        return None
    mean = sum(d) / n
    se = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1) / n)
    return {'seeds': n, 'diff_pp': round(100 * mean, 2), 'se': round(100 * se, 2),
            'ci95': [round(100 * (mean - 1.96 * se), 2), round(100 * (mean + 1.96 * se), 2)]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', type=Path)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--read', type=Path)
    ap.add_argument('--only', nargs='+', help='play only these arms now (the rest on a later run)')
    args = ap.parse_args(argv)
    if args.read:
        print(json.dumps(read(args.read), indent=1))
        return
    config = json.loads(args.config.read_text())
    first, count = config['seeds']
    done = set()
    if args.out.exists():
        done = {(r['arm'], r['seed'], r['rotation']) for r in map(json.loads, args.out.read_text().splitlines())}
    tasks = [(arm, spec, seed, rot) for seed in range(first, first + count) for rot in range(4)
             for arm, spec in config['arms'].items()
             if (arm, seed, rot) not in done and (not args.only or arm in args.only)]
    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(args.workers, multiprocessing.get_context('spawn')) as pool, \
            args.out.open('a') as f:
        for i, row in enumerate(pool.map(_play, tasks), 1):
            f.write(json.dumps(row) + '\n')
            f.flush()
            if i % 200 == 0:
                print(i, len(tasks), round(time.time() - t0), json.dumps(read(args.out)['arms']), flush=True)
    print(json.dumps(read(args.out), indent=1))


if __name__ == '__main__':
    main()
