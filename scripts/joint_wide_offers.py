"""Measure the cost of filtering proposals by heuristic gain before learned ranking."""
import argparse
from pathlib import Path
import time

from catan_ai.engine import Resource
from catan_ai.openhex_tuned import LEADER_POINTS
from scripts.joint_offer_picker import CFG, key, rerank, run

WIDE = dict(CFG, seed=172218, shard=3, games=97,
            gate='Same offer timing as production. Conditional on teacher proposing, '
                 'require game bootstrap 95% lower bound above +1pp exact top choice vs #216 '
                 'and p95 below 100ms including expansion. Count empty menus and unreachable terms.')


def expand(candidates, moves, prior, game, seat):
    """Preserve existing partners. For additions use the highest public card estimate."""
    out = list(candidates)
    seen = set(prior) | {key(m) for _, m in candidates}
    for move in moves:
        if move['type'] != 'offer_trade' or sum(move['receive'].values()) != 1 or key(move) in seen:
            continue
        card = Resource(next(iter(move['receive'])))
        eligible = [(p.resources[card], -i) for i, p in enumerate(game.players)
                    if i != seat and p.public_points < LEADER_POINTS and p.resources[card] > 0]
        if eligible:
            out.append((0., dict(move, recipient=-max(eligible)[1])))
            seen.add(key(move))
    return out


def compare(obs, events, candidates, moves, prior, bot, model, bundle):
    baseline = rerank(obs, events, candidates, model, bundle)
    start = time.monotonic()
    # No new offer slots. Production must have been willing to trade.
    wider = expand(candidates, moves, prior, bot._world(obs), obs.seat) if candidates else []
    ranked = rerank(obs, events, wider, model, bundle)
    return baseline, ranked, (time.monotonic()-start)*1000


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('root', 'fit', 'head', 'greedy', 'out'):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()), spec=WIDE, compare=compare)
