"""Step c of the look-ahead plan: how many plans are close, how often look-ahead changes the choice, and how often two
independent sets of rollouts agree. A live Release 22 seat plays its own choices against three GoodSettlers; each close
decision is only measured. GoodSettler never plays inside a rollout.

    cython_run.py -- env CATAN_TILES_ACCEL=1 CATAN_ARENA_TILES_DTYPE=float32 python scripts/lookahead_measure.py collect --out DIR --seed N --games N
    python scripts/lookahead_measure.py read --out DIR
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from scripts import lookahead as la  # noqa: E402

DRAWS = 256            # per plan: two independent halves of up to 128
STEM = 'checkpoints/value-c02v'
GS = 'plugin:tools.openhex.goodsettler_accel:make:uniform'
FOUND, BOTS = [], []


def probe(arg, rng):
    bot = la.make_look_planner(arg, rng)

    def hook(view, seat, pick, plans):
        t0 = time.perf_counter()
        x, done, fast, bad = bot._bridge.run([p for p, _ in plans], DRAWS, la.stream(view))
        t1 = time.perf_counter()
        judged = la.judge(bot.net, x, done)
        t2 = time.perf_counter()
        FOUND.append({'turn': view.turn, 'points': view.players[seat].public_points, 'plans': [p for p, _ in plans],
                      'now': [la.sigmoid(v) for _, v in plans], 'ended': float((done >= 0).mean()), 'bad': bad,
                      'roll_ms': 1000 * (t1 - t0), 'judge_ms': 1000 * (t2 - t1),
                      'judged': np.round(judged, 5).tolist(), 'fast': np.round(fast.astype(float), 5).tolist()})
        return pick
    bot.look_hook = hook
    BOTS.append(bot)
    return bot


def make_probe_seat(*, client, color, seed, arg, counting: bool = True):
    return la.look_seat(client, color, seed, arg, counting, build_planner=probe)


def collect(args):
    from tools.openhex.arena import play_game
    import scripts.lookahead_measure as me                  # the module the arena's plugin loader imports
    args.out.mkdir(parents=True, exist_ok=True)
    for g in range(args.games):
        path = args.out / f'{args.seed + g}.json'
        if path.exists():
            continue
        me.FOUND.clear()
        me.BOTS.clear()
        row, think = play_game(args.seed + g, g % 4, [f'plugin:scripts.lookahead_measure:make_probe_seat:{STEM}'] + [GS] * 3)
        plans = sum(b.look_stats['decisions'] for b in me.BOTS)
        path.write_text(json.dumps({'healthy': row['healthy'], 'turns': row['turns'], 'decisions': len(think), 'seat_ms': sum(think),
                                    'plan_searches': plans, 'close': me.FOUND}))
        print(g, row['healthy'], row['turns'], len(me.FOUND), round(sum(d['roll_ms'] + d['judge_ms'] for d in me.FOUND) / 1000, 1), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=('collect',))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, default=31_000_000)
    p.add_argument('--games', type=int, default=40)
    a = p.parse_args()
    collect(a)
