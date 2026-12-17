"""Latency curve of the K-world seats (``scripts/kworld.py``) at the GoodSettler table. Timing only, not a screen.

Every configuration plays the same seeded games (seed ``--seed`` + g, rotation g % 4) as the candidate against three
stock GoodSettler seats (``plugin:tools.openhex.goodsettler:make:uniform``) in the local OpenHex arena, one process,
one game at a time. Think times are the arena's own per-decision measurements of the candidate seat
(``arena.play_game``); per-game seconds are wall time. Outcomes are recorded but a handful of games carries no
strength claim. Writes one JSON receipt (config, source revision, per-game rows, per-configuration summary).

    nice -n 19 uv run --group native --with numpy --with torch==2.15.0 python scripts/cython_run.py -- \\
        env CATAN_TILES_ACCEL=1 CATAN_ARENA_TILES_DTYPE=float32 uv run --group native --with numpy \\
        --with torch==2.15.0 python scripts/kworld_latency.py --games 3 --out runs/kworld-latency-v1/latency.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

GS = 'plugin:tools.openhex.goodsettler:make:uniform'
STEM = 'checkpoints/value-t16v3'
R19 = 'make_r16_vp_to_v3_seat'


def factory(k: int, width: int) -> str:
    return R19 if (k, width) == (0, 4) else f'make_r19_kw{k}' + ('' if width == 4 else f'_b{width}') + '_seat'


def quantile(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    i = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return xs[i]


def summary(ms, seconds):
    return {'decisions': len(ms), 'p50_ms': quantile(ms, .5), 'p95_ms': quantile(ms, .95), 'p99_ms': quantile(ms, .99),
            'max_ms': max(ms) if ms else None, 'mean_ms': statistics.fmean(ms) if ms else None,
            'game_seconds_mean': statistics.fmean(seconds), 'game_seconds_max': max(seconds)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--k', default='0,1,2,4,8,16', help='K values; 0 = the Release 19 seat itself')
    ap.add_argument('--widths', default='4,8')
    ap.add_argument('--games', type=int, default=3)
    ap.add_argument('--seed', type=int, default=19170000)
    ap.add_argument('--max-actions', type=int, default=5000)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    from tools.openhex.arena import play_game
    rev = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = bool(subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain', '--untracked-files=no'],
                                         text=True).strip())
    configs = []
    for w in map(int, args.widths.split(',')):
        for k in map(int, args.k.split(',')):
            if k == 0 and w != 4:
                continue
            configs.append((k, w))
    receipt = {'kind': 'kworld-latency', 'source_revision': rev, 'dirty_tracked': dirty, 'host': os.uname().nodename,
               'engine': os.environ.get('CATAN_ENGINE'), 'tiles_dtype': os.environ.get('CATAN_ARENA_TILES_DTYPE'),
               'tiles_accel': os.environ.get('CATAN_TILES_ACCEL'), 'opponents': [GS] * 3,
               'seeds': [args.seed + g for g in range(args.games)], 'games': [], 'summary': {}}
    started = time.time()
    for k, w in configs:
        spec = f'plugin:scripts.value_swap_seat:{factory(k, w)}:{STEM}'
        ms_all, secs = [], []
        for g in range(args.games):
            seed, rotation = args.seed + g, g % 4
            t0 = time.perf_counter()
            row, think = play_game(seed, rotation, [spec, GS, GS, GS], max_actions=args.max_actions)
            dt = time.perf_counter() - t0
            ms_all += list(think)
            secs.append(dt)
            receipt['games'].append({'k': k, 'width': w, 'spec': spec, 'seed': seed, 'rotation': rotation,
                                     'seconds': dt, 'decisions': len(think), 'p50_ms': quantile(think, .5),
                                     'p95_ms': quantile(think, .95), 'max_ms': max(think) if think else None,
                                     'healthy': row.get('healthy'), 'crash': row.get('crash'),
                                     'candidate_won': row.get('candidate_won', row.get('winner_is_candidate')),
                                     'winner': row.get('winner'), 'truncated': row.get('truncated')})
            print(json.dumps(receipt['games'][-1]), flush=True)
        receipt['summary'][f'K={k or "R19"} beam={w}x5'] = summary(ms_all, secs)
    receipt['elapsed_seconds'] = time.time() - started
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=1, sort_keys=True) + '\n')
    print(json.dumps(receipt['summary'], indent=1))


if __name__ == '__main__':
    main()
