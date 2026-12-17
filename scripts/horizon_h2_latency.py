"""Per-decision latency of the H2 seat vs Release 19 at the GoodSettler table (seeded arena games, no gate).

    CATAN_TILES_ACCEL=1 CATAN_ARENA_TILES_DTYPE=float32 python scripts/cython_run.py -- env CATAN_TILES_ACCEL=1 \
        CATAN_ARENA_TILES_DTYPE=float32 python scripts/horizon_h2_latency.py --seed 19605000 --seeds 2 --out OUT.json

Each seed is played in every rotation in ``--rotations`` by both fast v3 seats (the screen's arms) (same seed, same rotation) against three
qualified accel GoodSettler seats; our seat's think times (``arena.play_game``) give p50/p95/max per arm. The seed
block is a latency probe only (no outcome is used); it is outside every declared screen block.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

ARMS = {'r19': 'plugin:scripts.vpto_perf_v3:make_r16_vp_to_v3_fast_seat:checkpoints/value-t16v3',
        'h2': 'plugin:scripts.vpto_perf_v3:make_r19_h2_fast_seat:checkpoints/value-t16v3'}
GSA = 'plugin:tools.openhex.goodsettler_accel:make:uniform'


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--seeds', type=int, default=2)
    ap.add_argument('--rotations', default='0,1,2,3')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--arms', default='r19,h2')
    args = ap.parse_args(argv)
    from tools.openhex import arena
    rotations = [int(r) for r in args.rotations.split(',')]
    out = {'arms': {}, 'games': []}
    for name in args.arms.split(','):
        spec = ARMS[name]
        think = []
        t0 = time.time()
        for s in range(args.seed, args.seed + args.seeds):
            for r in rotations:
                row, ms = arena.play_game(s, r, [spec, GSA, GSA, GSA])
                think += ms
                out['games'].append(dict(arm=name, seed=s, rotation=r, won=row.get('candidate_won'),
                                         turns=row.get('turns'), healthy=row.get('healthy'),
                                         rejected=sum(row.get('rejected') or []), decisions=len(ms),
                                         p95=pct(ms, .95), max=max(ms) if ms else None))
                print(name, s, r, out['games'][-1], flush=True)
        out['arms'][name] = dict(n=len(think), p50=pct(think, .5), p95=pct(think, .95), p99=pct(think, .99),
                                 max=max(think) if think else None, wall_s=time.time() - t0,
                                 games=args.seeds * len(rotations))
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out['arms'], indent=1))


if __name__ == '__main__':
    main()
