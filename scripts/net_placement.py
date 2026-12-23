"""Placing the two opening settlements and roads with the value net alone: no placement net (P1), no pip rule.

The rule is #637's (reviewed there, never played), on a net that has learned from openings (``opening_rows``). Today's rule
(``value_placement``) uses P1 twice: to shortlist our settlements and to guess where the others settle. Here the net does both.

1. Candidates. A settlement: every legal spot is scored one step ahead from our seat, the best ``KEEP`` go on. A road: every
   legal one.
2. Each candidate is placed and the rest of the setup is played out once, in the real order. Every later settlement and road,
   ours and theirs, is the placing seat's best by the net from that seat's own view. Nothing is random, so once is exact.
3. The finished setup is scored from our seat; the best candidate is played. Ties keep the earlier candidate.

The net is asked about three kinds of position, marked as in its training (``turn_phase``): a settlement whose road is still
to come (OPEN), a road just placed (WAIT), and the finished setup (END, as any plan). Only public setup state is read, and the
planner's generator is not touched.
"""
from __future__ import annotations

from contextlib import contextmanager

from scripts.turn_phase import OPEN, WAIT
from scripts.value_placement import SETUP, _key, setup_world, spot_row

KEEP = 16
CHUNK = 256          # rows per call, fixed, so a score never depends on what else is in the batch
IDENTITY = {'tiles_dtype': 'float32', 'tiles_kernel': 'accelerate', 'setup_dtype': None, 'setup_kernel': None}


def road_row(game, seat, edge, encode):
    """``encode(game, seat)`` with ``seat``'s setup road on ``edge``, without copying the game."""
    roads = game.players[seat].roads
    roads.add(edge)
    try:
        return encode(game, seat)
    finally:
        roads.discard(edge)


def step_rows(game, encode):
    """(seat to place, its legal actions, the position after each from its own view, their moment)."""
    seat = game.current
    legal = game.legal_actions(seat)
    if game.phase == 'setup_settlement':
        return seat, legal, [spot_row(game, seat, a['vertex'], encode) for a in legal], OPEN
    return seat, legal, [road_row(game, seat, tuple(a['edge']), encode) for a in legal], WAIT


def values(net, rows, seat, moment=None):
    """The net's logits of ``rows`` seen by ``seat``. ``moment`` None: a finished setup, scored as any plan."""
    def score():
        with net.seat_rows(seat):
            return [float(v) for i in range(0, len(rows), CHUNK) for v in net.logits(rows[i:i + CHUNK])]
    if moment is None:
        return score()
    with net.asking(dict.fromkeys(range(4), moment)):
        return score()


def best(scores):
    return max(range(len(scores)), key=lambda i: (scores[i], -i))


def finish(net, games, encode):
    """Play every game to the end of the setup by the rule above, one batch per step."""
    chosen = {}
    while games[0].phase in SETUP:                          # all games are at the same step
        need = {}
        for g in games:
            key = _key(g)
            if key not in chosen and key not in need:
                need[key] = step_rows(g, encode)
        if need:
            seat, _, _, moment = next(iter(need.values()))
            p = iter(values(net, [r for _, _, rows, _ in need.values() for r in rows], seat, moment))
            for key, (_, legal, rows, _) in need.items():
                chosen[key] = legal[best([next(p) for _ in rows])]
        for g in games:
            g.apply(g.current, chosen[_key(g)])
    return games


def choose_setup(planner, view, seat):
    """(action, {candidates, their scores}) at one of our setup decisions."""
    from catan_ai.encoding import encode_world
    world = setup_world(planner, view)
    _, legal, rows, moment = step_rows(world, encode_world)
    if view.phase == 'setup_settlement':
        one = values(planner.net, rows, seat, moment)
        legal = [legal[i] for i in sorted(range(len(legal)), key=lambda i: (-one[i], i))[:KEEP]]
    games = []
    for action in legal:
        games.append(world.clone())
        games[-1].apply(seat, action)
    scores = values(planner.net, [encode_world(g, seat) for g in finish(planner.net, games, encode_world)], seat)
    return dict(legal[best(scores)]), {'candidates': legal, 'scores': scores}


class NetPlacementMixin:
    """In front of a built planner class: the four setup decisions are the rule above."""

    def choose(self, view, seat):
        if view.phase not in SETUP:
            return super().choose(view, seat)
        self.net_placed += 1
        return choose_setup(self, view, seat)[0]

    def admission_identity(self):
        return {**super().admission_identity(), 'placement': f'value net alone, no P1: best {KEEP} by one step, one greedy '
                'playout of the setup, the finished setup scored'}


@contextmanager
def without_p1():
    """Inside the block a planner is built with no placement net (its file is never opened), and the arena's precision check
    asks for that instead of a float32 P1. Every other pinned load passes through."""
    from catan_ai import arena_tiles, value_arms_serving as vas
    load, attest = vas._load_pinned, arena_tiles.attest

    def check(bot):
        found = arena_tiles.identity(bot)
        if found != IDENTITY or getattr(bot, 'setup_net', None) is not None:
            raise ValueError(f'declared float32 Accelerate without P1, but the seat runs {found}')
        return bot
    vas._load_pinned = lambda stem, pins, arm: None if 'p1' in (stem, arm) else load(stem, pins, arm)
    arena_tiles.attest = check
    try:
        yield
    finally:
        vas._load_pinned, arena_tiles.attest = load, attest


def attach(bot):
    """Put the rule in front of a planner built inside ``without_p1``, in place."""
    from scripts.vpto_trade_rules import rebind_choose
    if getattr(bot, 'setup_net', None) is not None:
        raise ValueError('the seat was built with P1')
    bot.__class__ = type(f'NetPlacement_{type(bot).__name__}', (NetPlacementMixin, type(bot)), {})
    bot.net_placed = 0
    return rebind_choose(bot)
