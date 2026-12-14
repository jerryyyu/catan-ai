"""Horizon diagnosis for docs/MULTITURN.md: does the T12s value net price "save for a city" the way play does?

Plays seeded native self-play games of Release 14 (``planner_hybrid_158k_d12``, all four seats). At every
actions-phase decision where the acting seat can buy a development card, cannot afford a city, is exactly one card
short of one and has a settlement to upgrade (the game reviews' "dev buy one card short of a city"), it records:

* ``v_save`` / ``v_buy``: Release 14's own score (``_score_sequences``, logits) of [end the turn now] and [buy];
* ``q_save`` / ``q_buy``: the two-turn lookahead score of the same two plans (``multiturn_planner``, ``--samples``
  shared outcomes) and ``p_city_save`` / ``p_city_buy``: the share of those outcomes in which a city (incl. one bank
  trade) is affordable at our next turn;
* ``release``: the action Release 14 took;
* forks: ``--forks`` playouts per arm from the true position (save = ``end_turn`` now; buy = ``buy_development``
  then Release 14 continues), common random numbers across arms (same dice stream and deck order per fork), every
  seat Release 14; ``w_save`` / ``w_buy`` = the acting seat's wins.

At most ``MAX_PER_GAME`` rows per game, one per seat-turn, each qualifying seat-turn kept with probability ``KEEP``.
The forks are ground truth for "is saving better here under Release 14 continuation play"; the scores say which arm
each evaluator prefers. Per-decision hidden state never reaches a policy: every choice goes through
``Observation.for_policy``.

    uv run --group native --with numpy --with torch==2.15.0 python scripts/cython_run.py -- uv run --group native \\
        --with numpy --with torch==2.15.0 python scripts/multiturn_horizon.py --seeds 16620000 64 --forks 8 \\
        --workers 4 --out runs/multiturn-horizon-v1.json
"""
from __future__ import annotations

import argparse
import json
import math
from multiprocessing import Pool
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from catan_ai.engine import BACKEND, COSTS, Game  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402

POLICY = 'planner_hybrid_158k_d12'
CITY = COSTS['city']
BUY = {'type': 'buy_development'}
MAX_PER_GAME = 4
KEEP = 0.5   # each qualifying seat-turn is kept with this probability (seeded per game), spreading rows over the game


def _bots(seed):
    from catan_ai.bots import make_policy
    return [make_policy(POLICY, seed * 17 + i) for i in range(4)]


def near_city(game, seat):
    p = game.players[seat]
    if game.phase != 'actions' or game.current != seat or not p.settlements or len(p.cities) >= 4:
        return False
    if BUY not in game.legal_actions(seat) or p.can_afford('city'):
        return False
    return sum(max(0, CITY[r] - p.resources[r]) for r in CITY) == 1


def playout(root, seat, action, seed, max_turns=1000):
    game = root.clone(copy_rng=True, copy_events=True)
    game.rng = random.Random(seed)
    deck = list(game.deck)
    random.Random(seed ^ 0x5EED).shuffle(deck)
    game.deck = deck
    bots = _bots(seed)
    game.apply(seat, action)
    while game.winner is None and game.turn < root.turn + max_turns:
        s = game.current
        game.apply(s, bots[s].choose(Observation.for_policy(game, s, bots[s]), s))
    return None if game.winner is None else int(game.winner == seat)


def evaluate(scorer, view, seat, samples):
    """Release 14 scores and two-turn lookahead scores of [end now] and [buy] for the decision in ``view``."""
    from catan_ai import multiturn_planner as mt
    from catan_ai.purchase_scoring import deck_prior
    scored = {json.dumps(s): (v, w) for s, v, w in scorer._score_sequences(view, seat, [[], [dict(BUY)]])}
    prior = deck_prior(view, seat)
    outcomes = mt.chance_outcomes(view, seat, prior, samples)
    out = {}
    for name, seq in (('save', []), ('buy', [dict(BUY)])):
        value, world = scored[json.dumps(seq)]
        ps, cities = [], 0
        for rolls, card in outcomes:
            w = mt.next_turn_world(world, seat, rolls, card if seq else None)
            ps.append(scorer._best_next(view, seat, w, True))
            plans = scorer._next_plans(w, seat, True)
            cities += any(a['type'] == 'build_city' for plan in plans for a in plan)
        p = sum(ps) / len(ps)
        out[f'v_{name}'] = value
        out[f'q_{name}'] = math.log(max(p, 1e-12) / max(1 - p, 1e-12))
        out[f'p_city_{name}'] = cities / len(outcomes)
    return out


def run_game(args):
    seed, forks, samples = args
    from catan_ai.bots import make_policy
    scorer = make_policy('planner_hybrid_158k_d12_l2', 0)
    game = Game.new([f'h{i}' for i in range(4)], seed)
    bots = _bots(seed)
    rows, start, coin, seen = [], time.time(), random.Random(seed ^ 0xD1A6), set()
    while game.winner is None and game.turn < 1000:
        s = game.current
        view = Observation.for_policy(game, s, bots[s])
        candidate = (len(rows) < MAX_PER_GAME and (game.turn, s) not in seen and near_city(game, s))
        if candidate:
            seen.add((game.turn, s))
            candidate = coin.random() < KEEP
        if candidate:
            row = {'seed': seed, 'turn': game.turn, 'seat': s, 'points': game.players[s].points,
                   **evaluate(scorer, Observation.for_policy(game, s, scorer), s, samples)}
        action = bots[s].choose(view, s)
        if candidate:
            row['release'] = action['type']
            fork_seed = seed * 1000 + len(rows)
            for name, first in (('save', {'type': 'end_turn'}), ('buy', dict(BUY))):
                results = [playout(game, s, first, fork_seed * 100 + k) for k in range(forks)]
                done = [r for r in results if r is not None]
                row[f'w_{name}'], row[f'n_{name}'] = sum(done), len(done)
            rows.append(row)
        game.apply(s, action)
    return {'seed': seed, 'winner': game.winner, 'turns': game.turn, 'rows': rows, 'seconds': time.time() - start}


def summarize(games):
    rows = [r for g in games for r in g['rows'] if r['n_save'] and r['n_buy']]
    for r in rows:
        r['d'] = r['w_save'] / r['n_save'] - r['w_buy'] / r['n_buy']
        r['m1'], r['m2'] = r['v_save'] - r['v_buy'], r['q_save'] - r['q_buy']

    def mean_se(xs):
        if len(xs) < 2:
            return [statistics.fmean(xs) if xs else None, None]
        return [statistics.fmean(xs), statistics.stdev(xs) / math.sqrt(len(xs))]

    def agree(key, subset):
        informative = [r for r in subset if r['d'] != 0]
        if not informative:
            return None
        return sum((r[key] > 0) == (r['d'] > 0) for r in informative) / len(informative)

    def corr(key, subset):
        if len(subset) < 3:
            return None
        return statistics.correlation([r[key] for r in subset], [r['d'] for r in subset])

    likely = [r for r in rows if r['p_city_save'] >= 0.5]
    out = {'decisions': len(rows), 'release_choice': {k: sum(r['release'] == k for r in rows)
                                                       for k in sorted({r['release'] for r in rows})}}
    for name, subset in (('all', rows), ('p_city_save>=.5', likely)):
        net_buy = [r for r in subset if r['m1'] < 0]
        out[name] = {
            'n': len(subset),
            'save_minus_buy_winrate': mean_se([r['d'] for r in subset]),
            'net_prefers_buy': len(net_buy),
            'save_minus_buy_where_net_prefers_buy': mean_se([r['d'] for r in net_buy]),
            'release_bought': sum(r['release'] == 'buy_development' for r in subset),
            'save_minus_buy_where_release_bought': mean_se([r['d'] for r in subset
                                                            if r['release'] == 'buy_development']),
            'lookahead_prefers_buy': sum(r['m2'] < 0 for r in subset),
            'sign_agreement_net': agree('m1', subset), 'sign_agreement_lookahead': agree('m2', subset),
            'corr_net': corr('m1', subset), 'corr_lookahead': corr('m2', subset),
            'mean_p_city_save': mean_se([r['p_city_save'] for r in subset])[0],
            'mean_p_city_buy': mean_se([r['p_city_buy'] for r in subset])[0],
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', nargs=2, type=int, required=True, metavar=('START', 'COUNT'))
    parser.add_argument('--forks', type=int, default=8)
    parser.add_argument('--samples', type=int, default=48)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f'{args.out} exists')
    start = time.time()
    jobs = [(s, args.forks, args.samples) for s in range(args.seeds[0], args.seeds[0] + args.seeds[1])]
    with Pool(args.workers) as pool:
        games = pool.map(run_game, jobs, chunksize=1)
    from catan_ai.experiments import source_files
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    report = {'config': {**vars(args), 'out': str(args.out), 'policy': POLICY, 'max_per_game': MAX_PER_GAME, 'keep': KEEP},
              'backend': BACKEND, 'revision': revision, 'source': source_files(),
              'elapsed_s': time.time() - start, 'truncated': sum(g['winner'] is None for g in games),
              'summary': summarize(games), 'games': games}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, default=str) + '\n')
    print(json.dumps(report['summary'], indent=1))


if __name__ == '__main__':
    main()
