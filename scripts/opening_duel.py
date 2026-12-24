"""Does look-ahead in the setup win games? One seat of ``setup_lookahead`` against three Release 24 seats, in self-play.

Four equal seats win a quarter of the games each, exactly, so the seat's win rate is compared with 25% and needs no control games.
Every seed is played with the new seat in each of the four places. It differs from the other three in its four opening decisions
only. The same games answer Jerry's condition on ``opening_playouts``: if a seat that places by the playouts alone does not lose
to Release 24, the playouts' labels are good enough to learn from.

The playout network's own simulated wins decide nothing here. These games are for this check only, never for training.

    cython_run.py -- env CATAN_TILES_ACCEL=1 python scripts/opening_duel.py --config experiments/setup-lookahead-duel.json --version combined --out F.jsonl --workers 28
    python scripts/opening_duel.py --config ... --read F1.jsonl F2.jsonl --out F.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

MAX_TURNS = 1000
SPARE = 100          # seeds in front of the declared block, for tiny runs


def one_game(job):
    import time
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    from scripts import lookahead as la, setup_lookahead as sl
    seed, place, version, budget = job
    began = time.perf_counter()
    game, bots, clock = Game.new([f'value-swap-{i}' for i in range(4)], seed), [], []
    for i in range(4):
        rng = random.Random(seed * 17 + i + 1)               # as every self-play trace of these seats
        bots.append(sl.make_planner(la.STEM, rng, 'float32', version, budget) if i == place
                    else la.make_look_planner(la.STEM, rng, 'float32', arm='R23'))
    while game.winner is None and game.turn < MAX_TURNS:
        seat, t0 = game.current, time.perf_counter()
        setup = game.phase.startswith('setup')
        action = bots[seat].choose(Observation.for_policy(game, seat, bots[seat]), seat)
        if setup and seat == place:
            clock.append(round(time.perf_counter() - t0, 3))
        game.apply(seat, action)
    if game.winner is None:
        raise ValueError(f'seed {seed}: no winner after {MAX_TURNS} turns')
    return {'version': version, 'seed': seed, 'place': place, 'won': int(game.winner == place), 'turns': game.turn, 'seconds': round(time.perf_counter() - began, 2),
            'changed': bots[place].setup_stats['changed'], 'setup_s': clock}


def read(np, rows, rule):
    """Each version's win rate against 25%, clustered by seed. Never rounded."""
    out = {}
    for version in rule['versions']:
        some = [r for r in rows if r['version'] == version]
        by_seed = np.zeros((len(some) // 4, 4))
        seeds = {s: i for i, s in enumerate(sorted({r['seed'] for r in some}))}
        for r in some:
            by_seed[seeds[r['seed']], r['place']] = r['won']
        rate = by_seed.mean(1)
        se = rate.std(ddof=1) / len(rate) ** .5
        gain = rate.mean() - .25
        out[version] = {'games': len(some), 'gain over 25%': float(gain), 'se': float(se), 'low 97.5%': float(gain - 1.95996 * se),
                        'low 95%': float(gain - 1.64485 * se), 'setup choices changed': float(np.mean([r['changed'] for r in some]) / 4),
                        'slowest setup decision (s)': max(max(r['setup_s']) for r in some)}
        out[version]['wins'] = out[version]['low 97.5%'] > 0
    out['labels hold up'] = out['alone']['low 95%'] > -rule['label_limit']
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--version')
    ap.add_argument('--read', type=Path, nargs='+')
    ap.add_argument('--short', action='store_true', help='the declared fallback when the full plan would take over 6 hours')
    ap.add_argument('--tiny', type=int, help='tiny runs only: this many seeds, from the 100 before the declared ones')
    args = ap.parse_args(argv)
    if args.tiny is not None and not 1 <= args.tiny <= SPARE:
        ap.error(f'--tiny takes 1 to {SPARE}: more would play declared seeds')
    rule = json.loads(args.config.read_text())
    if bool(args.read) == bool(args.version) or args.version not in (None, *rule['versions']):
        ap.error(f'either --read or --version, one of {list(rule["versions"])}')
    first = rule['seeds'][0]
    seeds = {v: args.tiny or (rule['short'] if args.short else n) for v, n in rule['versions'].items()}
    if args.tiny is not None:
        first -= SPARE
    jobs = {v: [(seed, place) for seed in range(first, first + n) for place in range(4)] for v, n in seeds.items()}
    if args.read:
        import numpy as np
        rows = [json.loads(line) for path in args.read for line in path.read_text().splitlines()]
        if sorted((r['version'], r['seed'], r['place']) for r in rows) != sorted((v, *j) for v in jobs for j in jobs[v]):
            raise ValueError('not one game for every version, declared seed and place')
        result = read(np, rows, rule)
        args.out.write_text(json.dumps(result, indent=1))
        print(json.dumps(result, indent=1))
        return
    from scripts import lookahead as la, opening_playouts as ops
    la.check_release(la.STEM)
    ops.library()
    with concurrent.futures.ProcessPoolExecutor(args.workers, multiprocessing.get_context('spawn')) as pool, args.out.open('x') as f:
        for row in pool.map(one_game, [(*j, args.version, rule['budget']) for j in jobs[args.version]]):
            f.write(json.dumps(row) + '\n')
            f.flush()


if __name__ == '__main__':
    main()
