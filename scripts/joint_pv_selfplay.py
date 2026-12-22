"""Self-play data for the next turn of the joint policy + value loop, with exploration.

Four copies of the joint search seat play on ``LocalTable``. Every real decision becomes one ``joint_pv_extract`` row:
the label is the move the search (after every rule on top of it) chose, the outcome is the game's.

Exploration. At a setup, roll, robber, own-turn or free-road decision, with probability ``--explore`` the move played
is drawn from the joint policy (temperature ``--temperature``) over every legal action, offers included, instead of
the search's. That puts moves on the board the planner's menu never holds, and the next value net sees how they end.
The label stays the search's move; ``played`` is what was played. Trade answers and discards are never explored.

    python scripts/cython_run.py -- env CATAN_TILES_ACCEL=1 CATAN_ARENA_TILES_DTYPE=float32 \\
        python scripts/joint_pv_selfplay.py --seat 'runs/jpv-1/net.pt' --seeds 28100000 3000 --out runs/jpv-self1
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import joint_pv as jp  # noqa: E402
from joint_pv_extract import CHUNK, pack, save  # noqa: E402

EXPLORED = ('setup_settlement', 'setup_road', 'roll', 'actions', 'robber', 'free_roads')


class Recorder:
    """A search planner whose decisions are kept as rows, some of them played from the policy instead."""

    def __init__(self, bot, path, rng, explore, temperature):
        self.bot, self.net, self.rng = bot, jp.load(path), rng
        self.explore, self.temperature = explore, temperature
        self.rows, self.turn, self.made = [], None, []
        self.counts = {'decisions': 0, 'explored': 0, 'explored_other': 0}

    def __getattr__(self, name):
        return getattr(self.bot, name)

    def choose(self, view, seat):
        if view.turn != self.turn:
            self.turn, self.made = view.turn, []
        action = self.bot.choose(view, seat)
        label = jp.action_index(action, seat)
        opts = jp.options(view, seat, self.made)
        if label in opts and len(opts) > 1:
            x = jp.input_row(view, self.bot._world(view), self.made)
            played = label
            self.counts['decisions'] += 1
            if view.phase in EXPLORED and self.rng.random() < self.explore:
                p = jp.logits(self.net, [x])[0][0]
                keys = list(opts)
                logp = jp.log_softmax([float(p[i]) / self.temperature for i in keys])
                played = self.rng.choices(keys, [2.718281828459045 ** v for v in logp])[0]
                self.counts['explored'] += 1
                self.counts['explored_other'] += played != label
                if played != label:
                    action = dict(opts[played])
                    self.bot._dev_plan = self.bot._cd_plan = None   # a plan of the replaced move no longer applies
            self.rows.append((x, sorted(opts), label, played, seat, view.turn, jp.PHASES.index(view.phase)))
            label = played
        if action['type'] == 'offer_trade' and label is not None:
            self.made.append(label - jp.OFFER)
        return action


def play(seat, seed, explore, temperature):
    from joint_pv_seats import make_search_planner, parse
    from tools.openhex.client import LocalTable
    from tools.openhex.decide_counted import R14_POLICY, policy_seat
    table = LocalTable(seed)
    path, _ = parse(seat)
    bots = {}
    for k, c in enumerate(table.colors):
        bots[c] = Recorder(make_search_planner(seat, random.Random(seed * 4 + k)), path,
                           random.Random(f'explore-{seed}-{k}'), explore, temperature)
        table.seats[c] = policy_seat(R14_POLICY, client=table.client(c), color=c, seed=seed,
                                     factory=lambda _s, c=c: bots[c])
    outcome = table.play()
    errors = sum(table.seats[c].stats.get('errors', 0) + table.seats[c].stats['rejected'] for c in table.colors)
    if errors or outcome['winner'] is None:
        raise ValueError(f'{errors} errors, winner {outcome["winner"]}')
    counts = {k: sum(b.counts[k] for b in bots.values()) for k in ('decisions', 'explored', 'explored_other')}
    return [(*r, int(c == outcome['winner'])) for c, b in bots.items() for r in b.rows], {**counts, **{
        'turns': outcome['turns']}}


def _work(job):
    seat, seed, explore, temperature = job
    t0 = time.perf_counter()
    try:
        rows, counts = play(seat, seed, explore, temperature)
    except Exception as exc:  # noqa: BLE001 (counted with its reason)
        return {'error': f'{seed}: {type(exc).__name__}: {exc}'}
    return {'data': pack(rows, seed, 0), 'counts': counts, 'seconds': time.perf_counter() - t0}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seat', required=True)
    ap.add_argument('--seeds', type=int, nargs=2, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--explore', type=float, default=0.05)
    ap.add_argument('--temperature', type=float, default=1.0)
    ap.add_argument('--workers', type=int, default=5)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    first, count = args.seeds
    with concurrent.futures.ProcessPoolExecutor(args.workers, multiprocessing.get_context('spawn')) as pool:
        for lo in range(first, first + count, CHUNK):
            path = args.out / f'self-{lo}.npz'
            if path.exists():
                continue
            t0, parts, counts, errors, seconds = time.time(), [], {}, [], 0.
            jobs = [(args.seat, s, args.explore, args.temperature) for s in range(lo, min(lo + CHUNK, first + count))]
            for out in pool.map(_work, jobs):
                if 'error' in out:
                    errors.append(out['error'])
                    continue
                parts.append(out['data'])
                seconds += out['seconds']
                for k, v in out['counts'].items():
                    counts[k] = counts.get(k, 0) + v
            save(path, parts)
            receipt = {'part': path.stem, 'seat': args.seat, 'explore': args.explore, 'temperature': args.temperature,
                       'games': len(jobs), 'errors': errors, 'rows': sum(len(p['label']) for p in parts),
                       'counts': counts, 'game_seconds': round(seconds, 1), 'wall_s': round(time.time() - t0, 1)}
            path.with_suffix('.json').write_text(json.dumps(receipt, indent=1))
            print(json.dumps({**receipt, 'errors': errors[:3], 'n_errors': len(errors)}), flush=True)


if __name__ == '__main__':
    main()
