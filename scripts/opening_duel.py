"""Do the playout network's favourite opening spots hold up when Release 24 plays on? The check before a net trained on
``opening_playouts`` is used (Jerry's condition, 2026-12-23).

One choice per fresh seed. Four Release 24 seats place until that choice comes up. Three judges each name a spot: the playout
network (most wins over ``playouts`` games of the ten spots the plan net likes best), P1 and the plan net (best one step ahead, of
all legal spots). From the same table, deck and dice each different spot is then placed and four fresh Release 24 seats play the game
to its end. A judge's score is how often the seat that had the choice wins; two judges who agree tie on that seed.

This is self-play of our own seats. The games are for this check only, never for training, and are not recorded as rows.

    cython_run.py -- env CATAN_TILES_ACCEL=1 python scripts/opening_duel.py --config experiments/opening-playouts-62k.json --out F.jsonl --workers 28
    python scripts/opening_duel.py --read F.jsonl --config ... --out F.json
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

import opening_playouts as ops  # noqa: E402

JUDGES = ('playout network', 'P1', 'plan net')
MAX_TURNS = 1000
SPARE = 100          # seeds in front of the declared block, for tiny runs
_READY = {}


def table(seed):
    """Four Release 24 seats, as ``lookahead.traces`` builds them."""
    from scripts import lookahead as la
    return [la.make_look_planner(la.STEM, random.Random(seed * 17 + i + 1), 'float32', arm='R23') for i in range(4)]


def play_on(game, bots, until=lambda game: False):
    from catan_ai.observation import Observation
    while game.winner is None and game.turn < MAX_TURNS and not until(game):
        seat = game.current
        game.apply(seat, bots[seat].choose(Observation.for_policy(game, seat, bots[seat]), seat))
    return game


def placed(game, seat, spot):
    """A copy of the table with ``spot`` taken: its own copy of the dice and the deck, so every spot meets the same luck, and
    the history that the seats count cards from."""
    fork = game.clone(copy_rng=True, copy_events=True)
    fork.apply(seat, {'type': 'build_settlement', 'vertex': spot})
    return fork


def favourites(bot, view, steps, seed):
    """{judge: vertex} at one settlement choice; everything read from the seat's own view."""
    import numpy as np
    from one_net_check import p1
    if not _READY:
        _READY.update(player=ops.Player(), p1=p1()[0])
    spots = [a['vertex'] for a in view.legal_actions(view.seat)]
    x = ops.spot_rows(view, spots)
    plan = bot.net.inner.logits(x)
    tops = np.argsort(-plan, kind='stable')[:ops.BEST]
    first = _READY['player'].play(view.board, steps, [spots[i] for i in tops], ops.FIRST, ops.seed_of('duel', seed)).mean(1)
    finals = np.argsort(-first, kind='stable')[:ops.TOP]
    more = _READY['player'].play(view.board, steps, [spots[tops[i]] for i in finals], ops.MORE, ops.seed_of('duel again', seed)).mean(1)
    best = finals[int(np.argmax(ops.FIRST * first[finals] + ops.MORE * more))]
    return {'playout network': spots[tops[best]], 'P1': spots[int(np.argmax(_READY['p1'](x)))], 'plan net': spots[int(np.argmax(plan))]}


def one_seed(seed):
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    index, steps = seed % 8, []
    game, bots = Game.new([f'value-swap-{i}' for i in range(4)], seed), table(seed)

    def reached(game):
        return game.phase == 'setup_settlement' and game.setup_index == index
    while not reached(game):
        seat, phase = game.current, game.phase
        action = bots[seat].choose(Observation.for_policy(game, seat, bots[seat]), seat)
        steps.append(action['vertex'] if phase == 'setup_settlement' else tuple(sorted(action['edge'])))
        game.apply(seat, action)
    seat = game.current
    view = Observation.for_policy(game, seat, bots[seat])
    pick = favourites(bots[seat], view, list(zip(steps[::2], steps[1::2])), seed)
    won = {}
    for spot in sorted(set(pick.values())):
        fork = play_on(placed(game, seat, spot), table(seed))
        if fork.winner is None:
            raise ValueError(f'seed {seed}, spot {spot}: no winner after {MAX_TURNS} turns')
        won[spot] = int(fork.winner == seat)
    return {'seed': seed, 'choice': index, 'spots': pick, 'won': {j: won[v] for j, v in pick.items()}, 'games': len(won)}


def read(np, rows, limit):
    """The playout network's favourites against each other judge's, one choice per seed. Never rounded."""
    out = {'choices': len(rows), 'games': sum(r['games'] for r in rows), 'wins': {j: float(np.mean([r['won'][j] for r in rows])) for j in JUDGES}}
    for other in JUDGES[1:]:
        d = np.array([r['won'][JUDGES[0]] - r['won'][other] for r in rows], float)
        se = d.std(ddof=1) / len(d) ** .5
        out[f'against {other}'] = {'gain': float(d.mean()), 'se': float(se), 'low': float(d.mean() - 1.645 * se),
                                   'same spot': float(np.mean([r['spots'][JUDGES[0]] == r['spots'][other] for r in rows]))}
    out['pass'] = out['against P1']['low'] > -limit
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--read', type=Path)
    ap.add_argument('--choices', type=int, help='tiny runs only: this many choices, on the 100 seeds before the declared ones')
    args = ap.parse_args(argv)
    if args.choices is not None and not 1 <= args.choices <= SPARE:
        ap.error(f'--choices takes 1 to {SPARE}: more would play declared seeds')
    rule = json.loads(args.config.read_text())['release_check']
    first, n = rule['seeds']
    if args.choices is not None:
        first, n = first - SPARE, args.choices
    if args.read:
        import numpy as np
        rows = [json.loads(line) for line in args.read.read_text().splitlines()]
        if sorted(r['seed'] for r in rows) != list(range(first, first + n)):
            raise ValueError(f'{args.read}: not one row for each declared seed')
        result = read(np, rows, rule['limit'])
        args.out.write_text(json.dumps(result, indent=1))
        print(json.dumps(result, indent=1))
        return
    ops.library()
    with concurrent.futures.ProcessPoolExecutor(args.workers, multiprocessing.get_context('spawn')) as pool, args.out.open('x') as f:
        for row in pool.map(one_seed, range(first, first + n), chunksize=1):
            f.write(json.dumps(row) + '\n')
            f.flush()


if __name__ == '__main__':
    main()
