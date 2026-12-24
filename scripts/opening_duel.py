"""Does look-ahead in the setup win games? One seat of ``setup_lookahead`` against three Release 24 seats, in self-play.

Four equal seats win a quarter of the games each, exactly, so the seat's win rate is compared with 25% and needs no control games.
Every seed is played with the new seat in each of the four places. It differs from the other three in its four opening decisions
only. The same games answer Jerry's condition on ``opening_playouts``: if a seat that places by the playouts alone does not lose
to Release 24, the playouts' labels are good enough to learn from.

The playout network's own simulated wins decide nothing here. These games are for this check only, never for training.

How many games are played is settled first, by code: ``--decide`` reads a timing on spare seeds and writes the size, and every
later step needs that file.

    cython_run.py -- env CATAN_TILES_ACCEL=1 python scripts/opening_duel.py --config experiments/setup-lookahead-duel.json --version combined --tiny 14 --workers 28 --out T.jsonl
    python scripts/opening_duel.py --config ... --decide T.jsonl --out size.json
    cython_run.py -- env CATAN_TILES_ACCEL=1 python scripts/opening_duel.py --config ... --size size.json --version combined --workers 28 --out F.jsonl
    python scripts/opening_duel.py --config ... --size size.json --read F1.jsonl F2.jsonl --out F.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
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
            clock.append(time.perf_counter() - t0)
        game.apply(seat, action)
    if game.winner is None:
        raise ValueError(f'seed {seed}: no winner after {MAX_TURNS} turns')
    return {'version': version, 'budget': budget, 'seed': seed, 'place': place, 'won': int(game.winner == place), 'turns': game.turn,
            'seconds': time.perf_counter() - began,           # raw: it decides how many games are played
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


def size(config, timing):
    """The declared choice between the full and the short plan, from the declared timing and no other. Compared unrounded."""
    rule = json.loads(config.read_text())
    rows = [json.loads(line) for line in timing.read_text().splitlines()]
    first, workers = rule['seeds'][0] - SPARE, rule['timing']['workers']
    want = [('combined', rule['budget'], seed, place, workers) for seed in range(first, first + rule['timing']['seeds']) for place in range(4)]
    if sorted((r['version'], r['budget'], r['seed'], r['place'], r['workers']) for r in rows) != want:
        raise ValueError(f'{timing}: not the declared timing, {rule["timing"]}')
    hours = 4 * sum(rule['versions'].values()) * sum(r['seconds'] for r in rows) / len(rows) / workers / 3600
    short = hours > rule['most_hours']
    return {'hours of the full plan': hours, 'short': short, 'seeds': {v: rule['short'] if short else n for v, n in rule['versions'].items()},
            'workers': workers, 'timing': str(timing.resolve()), 'timing_sha256': hashlib.sha256(timing.read_bytes()).hexdigest(),
            'config_sha256': hashlib.sha256(config.read_bytes()).hexdigest()}


def sized(config, path):
    """The recorded decision, once its timing and declaration are still the same and give it again."""
    made = json.loads(path.read_text())
    if made != size(config, Path(made['timing'])):
        raise ValueError(f'{path}: the timing or the declaration changed since the size was decided')
    return made['seeds']


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--version')
    ap.add_argument('--read', type=Path, nargs='+')
    ap.add_argument('--decide', type=Path, metavar='TIMING', help='write the number of games')
    ap.add_argument('--size', type=Path, help='that decision; needed for every declared game')
    ap.add_argument('--tiny', type=int, help='tiny runs only: this many seeds, from the 100 before the declared ones')
    args = ap.parse_args(argv)
    if args.tiny is not None and not 1 <= args.tiny <= SPARE:
        ap.error(f'--tiny takes 1 to {SPARE}: more would play declared seeds')
    rule = json.loads(args.config.read_text())
    if [bool(args.read), bool(args.version), bool(args.decide)].count(True) != 1 or args.version not in (None, *rule['versions']):
        ap.error(f'one of --decide, --read or --version, which is one of {list(rule["versions"])}')
    if args.decide:
        made = size(args.config, args.decide)
        args.out.write_text(json.dumps(made, indent=1))
        print(json.dumps(made, indent=1))
        return
    if (args.tiny is None) != bool(args.size):
        ap.error('declared games need --size, the decision made from the timing; tiny runs take none')
    first = rule['seeds'][0]
    seeds = dict.fromkeys(rule['versions'], args.tiny) if args.size is None else sized(args.config, args.size)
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
            f.write(json.dumps({**row, 'workers': args.workers}) + '\n')
            f.flush()


if __name__ == '__main__':
    main()
