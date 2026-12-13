"""Development-card headroom diagnostic for the opt-in D1/D2 variants of Release 13 (src/catan_ai/devcard_planner.py).

Two seeded, engine-native parts, written to one receipt (config, source revision, backend, per-game rows,
truncations, elapsed time):

* ``headroom``: Release 13 self-play (4x ``planner_hybrid_158k``). At every decision of any seat in the actions phase
  (end of turn legal) or the roll phase with a playable knight, shadow D1, D2 and D1+D2 planners for that seat choose
  on the same observation (with production's offer bookkeeping copied in first) and the receipt counts how often
  their action differs from production's, with the value-net logit margin of the best new candidate over the best
  production candidate (pre-prior, the deciding road-biased score).
* ``behaviour``: for production and each arm, ``games`` games of that policy at a rotating seat (game i at seat
  i % 4) against three Release 13 seats on the same seeds; dev-card buys, plays by card, dev VP cards, largest army,
  wins and final VP per game for the candidate seat.

    nice -n 15 uv run --group native --with numpy --with torch==2.15.0 python scripts/cython_run.py -- \
        uv run --group native --with numpy --with torch==2.15.0 python scripts/devcard_headroom.py \
        --out runs/devcard-headroom-v1 --workers 6
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROD = 'planner_hybrid_158k'
ARMS = {'d1': 'planner_hybrid_158k_d1', 'd2': 'planner_hybrid_158k_d2', 'd12': 'planner_hybrid_158k_d12'}
HEADROOM_SEEDS = (16120000, 200)     # disjoint from every declared block (scripts/check_seed_blocks.py)
BEHAVIOUR_SEEDS = (16120200, 64)
MAX_DECISIONS = 3000
OFFER_STATE = ('_oh_turn', '_oh_made', 'last_offer_turn')


def _game(seed):
    from catan_ai.engine import Game
    return Game.new([f'p{s}' for s in range(4)], seed)


SELECTED = list(ARMS)


def _select(arms):
    SELECTED[:] = arms


def headroom_game(job):
    seed, arms = job
    _select(arms)
    from catan_ai.bots import make_policy
    from catan_ai.observation import Observation
    start = time.monotonic()
    prod = [make_policy(PROD, seed * 17 + s + 1) for s in range(4)]
    shadows = {arm: [make_policy(ARMS[arm], seed * 17 + s + 1) for s in range(4)] for arm in SELECTED}
    for arm in shadows:
        for bot in shadows[arm]:
            bot.probe = []
    game = _game(seed)
    rows, decisions = [], 0
    while game.winner is None and decisions < MAX_DECISIONS:
        seat = game.current
        view = Observation.for_policy(game, seat, prod[seat])
        probed = (view.phase == 'actions' and any(a['type'] == 'end_turn' for a in view.actions)) or (
            view.phase == 'roll' and any(a['type'] == 'play_development' and a['card'] == 'knight' for a in view.actions))
        shadow_actions = {}
        if probed:
            for arm, bots in shadows.items():
                bot = bots[seat]
                for k in OFFER_STATE:
                    value = getattr(prod[seat], k, None)
                    setattr(bot, k, list(value) if isinstance(value, list) else value)
                bot._dev_plan = None
                del bot.probe[:]
                shadow_actions[arm] = (bot.choose(view, seat), list(bot.probe))
        action = prod[seat].choose(view, seat)
        if probed:
            row = {'phase': view.phase, 'prod': action['type'], 'arms': {}}
            for arm, (a, probe) in shadow_actions.items():
                record = probe[-1] if probe else None
                margin = None
                if record and record['best_new'] is not None and record['best_old'] is not None:
                    margin = record['best_new'] - record['best_old']
                    margin = None if math.isnan(margin) else max(-1e9, min(1e9, margin))
                row['arms'][arm] = {'differs': a != action, 'type': a['type'], 'card': a.get('card'),
                                    'margin': margin, 'new_pick': bool(record and record.get('new_pick'))}
            rows.append(row)
        game.apply(seat, action)
        decisions += 1
    return {'seed': seed, 'winner': game.winner, 'decisions': decisions, 'truncated': game.winner is None,
            'rows': rows, 'seconds': time.monotonic() - start}


def _dev_counts(game, seat):
    buys, plays = 0, {}
    for event in game.observed_events(seat):
        action = event.get('action') or {}
        if event.get('seat') != seat:
            continue
        if action.get('type') == 'buy_development':
            buys += 1
        elif action.get('type') == 'play_development':
            plays[action['card']] = plays.get(action['card'], 0) + 1
    return buys, plays


def behaviour_game(job):
    from catan_ai.bots import make_policy
    from catan_ai.observation import Observation
    arm, seed, index = job
    start = time.monotonic()
    cand_seat = index % 4
    name = PROD if arm == 'prod' else ARMS[arm]
    pols = [make_policy(name if s == cand_seat else PROD, seed * 17 + s + 1) for s in range(4)]
    game = _game(seed)
    decisions = 0
    while game.winner is None and decisions < MAX_DECISIONS:
        seat = game.current
        view = Observation.for_policy(game, seat, pols[seat])
        game.apply(seat, pols[seat].choose(view, seat))
        decisions += 1
    me = game.players[cand_seat]
    buys, plays = _dev_counts(game, cand_seat)
    vp_cards = sum(card == 'victory_point' for card, _ in me.development)
    return {'arm': arm, 'seed': seed, 'seat': cand_seat, 'winner': game.winner, 'won': game.winner == cand_seat,
            'truncated': game.winner is None, 'decisions': decisions, 'buys': buys, 'plays': plays,
            'vp_cards': vp_cards, 'largest_army': game.largest_army_holder == cand_seat, 'knights': me.knights,
            'points': me.points, 'dev_stats': getattr(pols[cand_seat], 'dev_stats', None),
            'seconds': time.monotonic() - start}


def _q(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else None


def summarize_headroom(games):
    rows = [r for g in games for r in g['rows']]
    out = {'decisions': len(rows), 'actions_phase': sum(r['phase'] == 'actions' for r in rows),
           'roll_knight': sum(r['phase'] == 'roll' for r in rows)}
    for arm in SELECTED:
        diff = [r for r in rows if r['arms'][arm]['differs']]
        margins = [r['arms'][arm]['margin'] for r in diff if r['arms'][arm]['margin'] is not None]
        kinds = {}
        for r in diff:
            a = r['arms'][arm]
            key = f"{r['prod']}->{a['type']}" + (f":{a['card']}" if a['card'] else '')
            kinds[key] = kinds.get(key, 0) + 1
        out[arm] = {'differ': len(diff), 'differ_rate': len(diff) / max(1, len(rows)),
                    'new_pick': sum(r['arms'][arm]['new_pick'] for r in rows),
                    'margin_differ': {'n': len(margins), 'median': _q(margins, .5), 'p10': _q(margins, .1),
                                      'p90': _q(margins, .9)},
                    'transitions': dict(sorted(kinds.items(), key=lambda kv: -kv[1])[:12])}
    return out


def summarize_behaviour(games):
    out = {}
    for arm in sorted({g['arm'] for g in games}, key=['prod', *ARMS].index):
        rows = [g for g in games if g['arm'] == arm]
        n = max(1, len(rows))
        cards = {}
        for g in rows:
            for c, k in g['plays'].items():
                cards[c] = cards.get(c, 0) + k
        out[arm] = {'games': len(rows), 'wins': sum(g['won'] for g in rows), 'win_rate': sum(g['won'] for g in rows) / n,
                    'truncated': sum(g['truncated'] for g in rows),
                    'buys_per_game': sum(g['buys'] for g in rows) / n,
                    'plays_per_game': sum(sum(g['plays'].values()) for g in rows) / n,
                    'plays_by_card_per_game': {c: k / n for c, k in sorted(cards.items())},
                    'vp_cards_per_game': sum(g['vp_cards'] for g in rows) / n,
                    'largest_army_rate': sum(g['largest_army'] for g in rows) / n,
                    'points_mean': statistics.fmean(g['points'] for g in rows) if rows else None}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--headroom-games', type=int, default=HEADROOM_SEEDS[1])
    parser.add_argument('--behaviour-games', type=int, default=BEHAVIOUR_SEEDS[1])
    parser.add_argument('--arms', default='d1,d2,d12', help='comma-separated subset of d1,d2,d12')
    parser.add_argument('--no-prod', action='store_true', help='skip the production behaviour arm')
    args = parser.parse_args()
    from catan_ai.engine import BACKEND
    from tools.openhex.arena import source_revision
    if args.out.exists():
        raise SystemExit(f'{args.out} exists; a new run needs a new folder')
    args.out.mkdir(parents=True)
    os.environ.setdefault('PYTHONHASHSEED', '0')
    arms = args.arms.split(',')
    if not arms or set(arms) - set(ARMS):
        raise SystemExit(f'unknown arms {args.arms!r}')
    _select(arms)
    beh_arms = arms if args.no_prod else ['prod', *arms]
    rev = source_revision()
    start = time.monotonic()
    config = {'production': PROD, 'arms': ARMS, 'headroom_seeds': [HEADROOM_SEEDS[0], args.headroom_games],
              'behaviour_seeds': [BEHAVIOUR_SEEDS[0], args.behaviour_games], 'max_decisions': MAX_DECISIONS,
              'workers': args.workers, 'backend': BACKEND,
              'selected_arms': arms, 'behaviour_arms': beh_arms}
    with ProcessPoolExecutor(args.workers) as pool:
        head = list(pool.map(headroom_game, [(seed, arms) for seed in range(HEADROOM_SEEDS[0],
                                                                            HEADROOM_SEEDS[0] + args.headroom_games)]))
        jobs = [(arm, BEHAVIOUR_SEEDS[0] + i, i) for arm in beh_arms for i in range(args.behaviour_games)]
        beh = list(pool.map(behaviour_game, jobs))
    if source_revision() != rev:
        raise SystemExit('source changed during the run')
    receipt = {'config': config, 'source': rev, 'elapsed_s': time.monotonic() - start,
               'truncated': {'headroom': sum(g['truncated'] for g in head), 'behaviour': sum(g['truncated'] for g in beh)},
               'headroom': summarize_headroom(head), 'behaviour': summarize_behaviour(beh),
               'per_game': {'headroom': [{k: v for k, v in g.items() if k != 'rows'} | {'probed': len(g['rows'])}
                                         for g in head], 'behaviour': beh}}
    (args.out / 'decisions.jsonl').write_text(''.join(json.dumps(g, allow_nan=False) + '\n' for g in head))
    (args.out / 'receipt.json').write_text(json.dumps(receipt, indent=1, allow_nan=False))
    print(json.dumps({k: receipt[k] for k in ('elapsed_s', 'truncated', 'headroom', 'behaviour')}, indent=1))


if __name__ == '__main__':
    main()
