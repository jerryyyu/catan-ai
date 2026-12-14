"""Offline D3 change rate: how often the D3 card -> trade -> build plans (src/catan_ai/devcard_trades.py) change a
Release 14 decision. Sizes the d3-card-trade-dev screen; plays no screen game.

Release 14 native self-play (4x ``planner_hybrid_158k_d12``), seeded. At every actions-phase decision of any seat
where a monopoly or Year of Plenty play is legal, two shadow planners for that seat choose on the same observation
with production's offer bookkeeping copied in: Release 14 (D1+D2) and the D3 arm (D1+D2+D3), built from the same
derived seed and asked at exactly the same decisions, so the only difference between them is D3. A decision
"changes" when the two shadows' actions differ; a seat-game changes when any of its decisions does (the screen's
unit is the candidate seat in one game). A second part plays the same seeds with D3 at seat ``i % 4`` against three
Release 14 seats and counts the D3 plans chosen, the steps followed, the plans followed through to their build and
the plans dropped (``CardTradeMixin.dev_stats``). The receipt records the config, source revision, backend, per-game rows,
truncations and elapsed time.

    uv run --group native --with numpy --with torch==2.15.0 python scripts/cython_run.py -- \
        uv run --group native --with numpy --with torch==2.15.0 python scripts/d3_change_rate.py \
        --out runs/d3-change-rate-v2 --games 64 --workers 8
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROD = 'planner_hybrid_158k_d12'
ARM = 'planner_hybrid_158k_d123'
SEEDS = 16600000     # disjoint from every declared block (scripts/check_seed_blocks.py, all remote refs)
MAX_DECISIONS = 3000
OFFER_STATE = ('_oh_turn', '_oh_made', 'last_offer_turn')
TRADE_PLAYS = ('monopoly', 'year_of_plenty')


def play_game(seed):
    from catan_ai.bots import make_policy
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    start = time.monotonic()
    prod = [make_policy(PROD, seed * 17 + s + 1) for s in range(4)]
    shadows = {name: [make_policy(name, seed * 17 + s + 1) for s in range(4)] for name in (PROD, ARM)}
    game = Game.new([f'p{s}' for s in range(4)], seed)
    rows, decisions = [], 0
    while game.winner is None and decisions < MAX_DECISIONS:
        seat = game.current
        view = Observation.for_policy(game, seat, prod[seat])
        probed = view.phase == 'actions' and any(
            a['type'] == 'play_development' and a['card'] in TRADE_PLAYS for a in view.actions)
        picks = {}
        if probed:
            for name, bots in shadows.items():
                bot = bots[seat]
                for k in OFFER_STATE:
                    value = getattr(prod[seat], k, None)
                    setattr(bot, k, list(value) if isinstance(value, list) else value)
                bot._dev_plan = None
                bot._trade_plan = None if name == ARM else getattr(bot, '_trade_plan', None)
                picks[name] = bot.choose(view, seat)
        action = prod[seat].choose(view, seat)
        if probed:
            d3 = shadows[ARM][seat].dev_stats['d3_plans']
            rows.append({'seat': seat, 'turn': view.turn, 'prod': action, 'r14': picks[PROD], 'd3': picks[ARM],
                         'changed': picks[PROD] != picks[ARM], 'r14_is_prod': picks[PROD] == action,
                         'd3_plans_total': d3})
        game.apply(seat, action)
        decisions += 1
    changed_seats = sorted({r['seat'] for r in rows if r['changed']})
    return {'seed': seed, 'winner': game.winner, 'decisions': decisions, 'truncated': game.winner is None,
            'probed': len(rows), 'probed_seats': sorted({r['seat'] for r in rows}), 'changed_seats': changed_seats,
            'rows': rows, 'seconds': time.monotonic() - start}


FOLLOW_KEYS = ('d3_plans', 'd3_chosen', 'd3_followed', 'd3_completed', 'd3_dropped')


def follow_game(job):
    from catan_ai.bots import make_policy
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    seed, index = job
    start = time.monotonic()
    cand = index % 4
    pols = [make_policy(ARM if s == cand else PROD, seed * 17 + s + 1) for s in range(4)]
    game = Game.new([f'p{s}' for s in range(4)], seed)
    decisions = 0
    while game.winner is None and decisions < MAX_DECISIONS:
        seat = game.current
        view = Observation.for_policy(game, seat, pols[seat])
        action = pols[seat].choose(view, seat)
        if seat == cand and action['type'] != 'offer_trade':
            assert action in view.legal_actions(seat), action
        game.apply(seat, action)
        decisions += 1
    stats = {k: pols[cand].dev_stats[k] for k in FOLLOW_KEYS}
    return {'seed': seed, 'seat': cand, 'winner': game.winner, 'won': game.winner == cand,
            'truncated': game.winner is None, 'decisions': decisions, **stats, 'seconds': time.monotonic() - start}


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--games', type=int, default=64)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    from catan_ai.engine import BACKEND
    from tools.openhex.arena import source_revision
    if args.out.exists():
        raise SystemExit(f'{args.out} exists; a new run needs a new folder')
    args.out.mkdir(parents=True)
    os.environ.setdefault('PYTHONHASHSEED', '0')
    rev = source_revision()
    start = time.monotonic()
    config = {'production': PROD, 'arm': ARM, 'seeds': [SEEDS, args.games], 'max_decisions': MAX_DECISIONS,
              'workers': args.workers, 'backend': BACKEND, 'probe': 'actions phase with a legal monopoly/YoP play'}
    with ProcessPoolExecutor(args.workers) as pool:
        games = list(pool.map(play_game, range(SEEDS, SEEDS + args.games)))
        follow = list(pool.map(follow_game, [(SEEDS + i, i) for i in range(args.games)]))
    if source_revision() != rev:
        raise SystemExit('source changed during the run')
    seat_games = 4 * len(games)
    changed = sum(len(g['changed_seats']) for g in games)
    probed_seat_games = sum(len(g['probed_seats']) for g in games)
    rows = [r for g in games for r in g['rows']]
    summary = {
        'games': len(games), 'seat_games': seat_games, 'truncated': sum(g['truncated'] for g in games),
        'probed_decisions': len(rows), 'changed_decisions': sum(r['changed'] for r in rows),
        'seat_games_with_a_probe': probed_seat_games, 'seat_games_changed': changed,
        'change_rate_per_seat_game': changed / seat_games, 'change_rate_wilson95': wilson(changed, seat_games),
        'games_with_any_seat_changed': sum(bool(g['changed_seats']) for g in games),
        'r14_shadow_equals_prod': sum(r['r14_is_prod'] for r in rows),
        'changed_d3_first_actions': {},
    }
    summary['follow_through'] = {k: sum(g[k] for g in follow) for k in FOLLOW_KEYS} | {
        'games': len(follow), 'games_with_a_chosen_plan': sum(g['d3_chosen'] > 0 for g in follow),
        'truncated': sum(g['truncated'] for g in follow), 'candidate_wins': sum(g['won'] for g in follow)}
    for r in rows:
        if r['changed']:
            k = r['d3']['type'] + (':' + r['d3']['card'] if r['d3'].get('card') else '')
            summary['changed_d3_first_actions'][k] = summary['changed_d3_first_actions'].get(k, 0) + 1
    receipt = {'config': config, 'source': rev, 'elapsed_s': time.monotonic() - start, 'summary': summary,
               'per_game': [{k: v for k, v in g.items() if k != 'rows'} for g in games], 'follow_games': follow}
    (args.out / 'decisions.jsonl').write_text(''.join(json.dumps(g) + '\n' for g in games))
    (args.out / 'receipt.json').write_text(json.dumps(receipt, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
