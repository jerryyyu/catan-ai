"""Release 23: Release 22 with a second value net. This file says which net answers which decision (``ANSWERS``).

    plan net   c02v, Release 22's value net. It learned from the ends of turns, so it judges whole plans.
    turn net   c02m, trained on the position after every action (#662). Inside a turn it reads positions better than the
               plan net, at the end of a turn slightly worse, so it never sees one.

The two nets' values are never compared with each other. Each decision below is answered by one net, which scores every
option, "do nothing" included, in one block. An offer is looked for only once the plan net's search has chosen to end the
turn: a fixed order, not a comparison.

The robber after a 7: the turn net scores every legal hex and victim (our chance to win with the robber there and one card
taken, averaged over the victim's counted hand); highest wins, ties keep the lower hex, then the lower victim. While a
rival is close to winning (``r20_closer_dc.threat``), only choices that block or rob such a rival are considered, if there
are any. The hand-written rule Release 22 uses here still picks the hexes a knight plan tries, in both releases.

The screen (#663, experiments/r23-two-nets-gs.json, seats at 7447021d) played this seat as its arm
``gs-trades-robber``; ``tests/test_two_nets.py`` replays the games its admission sealed.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.turn_phase import ACT, WAIT, pose  # noqa: E402

PLAN, TURN = 'plan net', 'turn net'
ANSWERS = {
    'set up': PLAN,
    'plan our turn': PLAN,          # what to build, buy and play, knight plans included
    'discard': PLAN,
    'offer a trade': TURN,
    'answer an offer': TURN,
    'move the robber after a 7': TURN,   # and whom to rob
}
# {net: (stem, npz sha256, meta sha256)}: one release, one pair. Neither file is used unless both match.
PAIR = {
    PLAN: ('checkpoints/value-c02v', '22a49b7c466c6a291b266f43d23d0abbcbe26ab9789a10c4e6ff9f94c32dc888',
           'fbcfd7aaa69fa93d0dba2a74177f9fac257ed75f709b2044162a4c166b9522e7'),
    TURN: ('checkpoints/value-c02m', '1591cc83fd8748b49a37c0a12b3daaef5d59dd8d6f8e7694e08909a32cd87416',
           '57dbf33a5c45c6e57d69de35bb3c66e65f1a8d117ed4c08951125684affb603b'),
}
IDENTITY = 'r23-two-nets-v2'
# Every pair a seat may use, by its arm in ``r20_closer_dc``. The candidates (experiments/valtargets/c03.json) are
# refused until their nets exist and their pins are filled in here. One net in both places is a pair of the same file.
_ONE = ('checkpoints/value-c03n', 'pending', 'pending')
_OPEN = ('checkpoints/value-c03o', 'pending', 'pending')      # has also learned from openings
PAIRS = {
    'R23': PAIR,
    'C03_ONE': {PLAN: _ONE, TURN: _ONE},
    'C03_OPEN': {PLAN: _OPEN, TURN: _OPEN},
    'C03_ALONE': {PLAN: _OPEN, TURN: _OPEN},                   # and P1 is not loaded at all
    'C03_NO_U158': {PLAN: _ONE, TURN: _ONE},                    # and u158 is not loaded; the playout network proposes
    'R23_NO_U158': PAIR,                                       # the same change on Release 24's own nets, for tests
    'C03_PAIR': {PLAN: ('checkpoints/value-c03v', 'pending', 'pending'), TURN: ('checkpoints/value-c03m', 'pending', 'pending')},
}


def moments(decision, view, seat):
    """{seat: moment} of the rows a turn-net decision scores (``turn_phase``)."""
    if ANSWERS.get(decision) != TURN:
        raise ValueError(f'{decision!r} is not a turn-net decision')
    if decision == 'offer a trade':
        return {s: ACT if s == seat else WAIT for s in range(4)}
    if decision == 'answer an offer':
        return {seat: WAIT, view.trade_offer['owner']: ACT}
    return {seat: ACT}   # the robber after a 7: our turn, and we play on


# ------------------------------------------------------------------------------------------------ the pair
def check_pair(plan_stem, arm='R23'):
    """The turn net's bytes, once BOTH nets' files are exactly the arm's pair and the seat is built on that plan net."""
    pair = PAIRS[arm]
    if plan_stem != pair[PLAN][0]:
        raise ValueError(f'{plan_stem}: the plan net of this pair is {pair[PLAN][0]}')
    files = {}
    for net, (stem, *pins) in pair.items():
        files[net] = tuple((ROOT / f'{stem}.{kind}').read_bytes() for kind in ('npz', 'meta.json'))
        if [hashlib.sha256(raw).hexdigest() for raw in files[net]] != pins:
            raise ValueError(f'{stem}: not the pinned {net} of the pair')
    return files[TURN]


@lru_cache(maxsize=10)
def _turn_net(dtype, arm='R23'):
    from scripts.vpto_perf_v3 import global_forward
    from tiles_value_v3 import TilesValueNetV3
    npz, meta = check_pair(PAIRS[arm][PLAN][0], arm)
    net = TilesValueNetV3(str(ROOT / PAIRS[arm][TURN][0]), dtype=dtype, _meta_bytes=meta, _npz_bytes=npz)
    return global_forward(net) if dtype == 'float32' else net


@lru_cache(maxsize=4)
def serving_class(base):
    """The seat's serving net (``tiles_value_v3.V3ServingNet``, belief-filled) with the turn net beside it. Outside
    ``asking`` it is the plan net exactly as Release 22 has it; inside, the turn net scores, and every row must belong to
    a seat whose moment is named."""

    class TwoNets(base):
        turn_net = None
        _moments = None

        @contextmanager
        def asking(self, moments):
            if self._moments is not None:
                raise RuntimeError('the turn net is already being asked')
            rows, plan_net = self.rows, self.inner
            try:   # a refusal at the door must put everything back, too
                self._moments = moments
                self.rows = self._at_moment(rows, self.view.seat)
                self.inner = self.turn_net
                yield self
            finally:
                self._moments, self.rows, self.inner = None, rows, plan_net

        def _at_moment(self, rows, seat):
            if seat not in self._moments:
                raise RuntimeError(f'the turn net was asked about seat {seat} without its moment')
            moment = self._moments[seat]
            return lambda v2: pose(rows(v2), moment)

        @contextmanager
        def seat_rows(self, seat):
            with super().seat_rows(seat):
                if self._moments is not None:   # ``super`` puts the previous rows back
                    self.rows = self._at_moment(self.rows, seat)
                yield self

    return TwoNets


# ------------------------------------------------------------------------------------------------ the robber after a 7
def robber_options(planner, view, seat):
    """[(hex, victim or None, [(weight, world)])] for a robber or steal decision, on the counted world."""
    from scripts.value_heuristics_r16 import _steal_worlds
    world = planner._world(view)
    steals = sorted({a['victim'] for a in view.actions if a['type'] == 'steal'})
    if steals:
        return [(world.robber_tile, v, _steal_worlds(world, seat, v)) for v in steals]
    out = []
    for tile in sorted({a['tile'] for a in view.actions if a['type'] == 'move_robber'}):
        moved = world.clone()
        moved.robber_tile = tile
        victims = planner._victims(moved, seat, tile)
        out += [(tile, v, _steal_worlds(moved, seat, v)) for v in victims] or [(tile, None, [(1., moved)])]
    return out


def denying(view, options, threats):
    """The options that rob a threat or stand on its production; all of them when none does."""
    if not threats:
        return options
    owner = {v: s for s, p in enumerate(view.players) for v in (*p.settlements, *p.cities)}
    hit = [o for o in options if o[1] in threats
           or any(owner.get(v) in threats for v in view.board.tiles[o[0]].vertices)]
    return hit or options


def robber_action(planner, view, seat, threats):
    from scripts.value_heuristics_r16 import probs
    options = denying(view, robber_options(planner, view, seat), threats)
    with planner.net.asking(moments('move the robber after a 7', view, seat)):
        p = iter(probs(planner, [(w, seat) for _, _, worlds in options for _, w in worlds]))
    scores = [sum(weight * next(p) for weight, _ in worlds) for _, _, worlds in options]
    tile, victim, _ = options[max(range(len(options)), key=lambda i: (scores[i], -i))]
    if any(a['type'] == 'steal' for a in view.actions):
        return next(dict(a) for a in view.actions if a['type'] == 'steal' and a['victim'] == victim)
    return next(dict(a) for a in view.actions if a['type'] == 'move_robber' and a['tile'] == tile)


# ------------------------------------------------------------------------------------------------ the seat
class TwoNetMixin:
    """In front of Release 22's planner: hands the three turn-net decisions of ``ANSWERS`` to the turn net."""

    nets_arm = 'R23'

    def ranked_offers(self, view, seat):
        with self.net.asking(moments('offer a trade', view, seat)):
            return super().ranked_offers(view, seat)

    def choose(self, view, seat):
        if view.phase == 'trade_response' and view.trade_offer is not None:
            with self.net.asking(moments('answer an offer', view, seat)):
                return super().choose(view, seat)
        followed = self.dev_stats['d2_followed']
        action = super().choose(view, seat)   # always first: it keeps the turn's plan and tells a knight plan's robber apart
        if (action['type'] in ('move_robber', 'steal') and view.rolled == 7
                and self.dev_stats['d2_followed'] == followed):
            from scripts.r20_closer_dc import threats
            new = robber_action(self, view, seat, threats(view, seat))
            self.robber_stats['robber'] += 1
            self.robber_stats['robber_changed'] += new != action
            return new
        return action

    def admission_identity(self):
        return {**super().admission_identity(), 'two_nets': f'{IDENTITY}: {TURN} {PAIRS[self.nets_arm][TURN][1][:16]} for '
                + ', '.join(d for d, net in ANSWERS.items() if net == TURN)}

    def turn_net_identity(self):
        """The turn net as it is loaded: weights, precision and kernel. Sealed at admission."""
        from types import SimpleNamespace
        from catan_ai.arena_tiles import identity
        ran = identity(SimpleNamespace(net=self.net.turn_net))
        return {'npz_sha256': self.net.turn_net.meta['npz_sha256'], 'dtype': ran['tiles_dtype'], 'kernel': ran['tiles_kernel']}


@lru_cache(maxsize=4)
def seat_class(base):
    return type(f'TwoNets_{base.__name__}', (TwoNetMixin, base), {})


def attach(bot, attested=False, arm='R23'):
    """Give a built Release 22 planner the arm's turn net, in place (``r20_closer_dc.make_closer_planner``)."""
    from scripts.vpto_trade_rules import rebind_choose
    if bot.net.inner.meta['npz_sha256'] != PAIRS[arm][PLAN][1]:
        raise ValueError('the seat was built on another plan net')
    bot.net.__class__ = serving_class(type(bot.net))
    bot.net.turn_net = _turn_net(bot.net.dtype_name, arm)
    bot.__class__ = seat_class(type(bot))
    bot.nets_arm = arm
    bot.robber_stats = {'robber': 0, 'robber_changed': 0}
    ran = bot.turn_net_identity()
    if attested and (ran['dtype'], ran['kernel']) != ('float32', 'accelerate'):
        raise ValueError(f'declared float32 Accelerate, but the turn net runs {ran}')
    return rebind_choose(bot)
