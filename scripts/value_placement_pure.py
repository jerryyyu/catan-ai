"""P1-free value placement ("vplace-pure") for the Release 16 candidate (``value_swap_seat.make_r16_vpure_seat``).

``scripts/value_placement.py`` (vplace, PR #469) replaces Release 16's four setup decisions with a t15c lookahead to
the end of setup, but still uses the P1 placement net twice: to shortlist our settlement candidates (top 8 by P1
logit) and as the rollout opponent model (softmax(P1 / 0.2) over the 12 highest-pip spots; our own later settlement
P1 argmax). vplace-pure removes P1 from both, so the seat never loads it: every setup decision is the planner's own
actions-phase value net (t15c) and nothing else (Jerry, 2026-12-16: "try without short listing ... use value to
simulate opponent placement"; the aim is to retire P1).

At each of our ``setup_settlement`` and ``setup_road`` decisions (declared 2026-12-16, before any game of
experiments/vplace-pure-dev.json):

1. Candidates. Settlements: every legal vertex is scored one step ahead by t15c from our seat (the position right
   after placing, with the engine's second-round grant; ``value_placement.spot_row``) and the ``M`` best (16) go to
   the full lookahead (ties keep the legal order). ``M`` None would send every legal vertex. Roads: every legal setup
   road (2 or 3). No P1 and no pip prefilter.
2. Rollouts. Each candidate is applied to the seat's world and the rest of setup is played out in the real snake
   order, to the first roll, with one rule for every later placement, ours and theirs, settlement and road:
   the placing seat takes the legal action whose immediate afterstate has the highest t15c value **from that seat's
   own encoding** (greedy one-step; first max in legal order). The rule is deterministic, so one rollout per
   candidate is exact (``N`` = 1); there is no sampling and no stream seed.
   All live rollouts advance in lockstep: one t15c batch per setup step (at most 16 per decision), each holding
   every afterstate row of every rollout at that step; identical positions are scored once.
3. Score. The end-of-setup position is encoded from our seat and scored by t15c; P(win) = sigmoid(logit). The best
   candidate is played; ties keep the prefilter order (settlements) or the legal order (roads).

The seat never calls Release 16's served setup choice (that is the P1 argmax), so at a setup decision only this
module runs; it reads public setup state and draws no planner RNG. Every decision after setup is Release 16's: the
mixin returns ``super().choose`` outside the two setup phases. P1 is not loaded: the Release 16 base is constructed
under ``no_p1`` (``PlacementValuePlanner`` gets ``setup_net = None``), and ``attest`` requires the value net float32
on Accelerate and no setup net. With ``ENABLED`` False the seat is built with P1 and is Release 16 action for action.

Information: setup has no hidden hands. The world is the seat's card-counted world (``value_placement.setup_world``)
with the setup counters copied from the view; the hidden development deck does not enter the encoding.
"""
from __future__ import annotations

from contextlib import contextmanager
import math

from scripts.value_placement import SETUP, _key, setup_world, spot_row

# Declared 2026-12-16 before any game of experiments/vplace-pure-dev.json (latency profile in the config).
M = 16       # settlement candidates: top-M legal vertices by one-step t15c value from our seat (None: all legal)
N = 1        # rollouts per candidate: the opponent rule is deterministic, so one rollout is exact
OPPONENT = 'greedy'   # every rollout placement: argmax one-step t15c value from the placing seat (no softmax)
CHUNK = 256  # rows per t15c call inside a batch (a fixed split, so results never depend on batch composition)
ENABLED = True   # tests switch the arm off to compare with Release 16 action for action
IDENTITY = {'tiles_dtype': 'float32', 'tiles_kernel': 'accelerate', 'setup_dtype': None, 'setup_kernel': None}


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def logits(net, rows) -> list[float]:
    out: list[float] = []
    for i in range(0, len(rows), CHUNK):
        out.extend(float(v) for v in net.logits(rows[i:i + CHUNK]))
    return out


def road_row(game, seat, edge, encode):
    """``encode_world`` of ``game`` after ``seat`` places setup road ``edge``, in place (a setup road changes only the
    road set: no longest-road update, no grant). Tests check it equals the copied-and-applied afterstate row."""
    roads = game.players[seat].roads
    roads.add(edge)
    try:
        return encode(game, seat)
    finally:
        roads.discard(edge)


def step_rows(game, encode):
    """(placing seat, legal actions, afterstate rows from the placing seat) at a setup step of ``game``."""
    s = game.current
    legal = game.legal_actions(s)
    if game.phase == 'setup_settlement':
        return s, legal, [spot_row(game, s, a['vertex'], encode) for a in legal]
    return s, legal, [road_row(game, s, tuple(a['edge']), encode) for a in legal]


class _Greedy:
    """Lockstep setup playouts under the greedy one-step value rule; one t15c batch per setup step."""

    def __init__(self, net, seat):
        from catan_ai.encoding import encode_world
        self.net, self.seat, self.encode = net, seat, encode_world
        self.cache: dict = {}
        self.rows = 0
        self.batches = 0

    def _batch(self, rows):
        self.rows += len(rows)
        self.batches += 1
        return logits(self.net, rows)

    def finish(self, games):
        live = [g for g in games if g.phase in SETUP]
        while live:
            keys, need = [], {}
            for g in live:
                key = _key(g)
                keys.append(key)
                if key not in self.cache and key not in need:
                    need[key] = step_rows(g, self.encode)
            if need:
                values = self._batch([r for _, _, rows in need.values() for r in rows])
                i = 0
                for key, (_, legal, rows) in need.items():
                    v = values[i:i + len(rows)]
                    self.cache[key] = legal[max(range(len(v)), key=v.__getitem__)]
                    i += len(rows)
            for g, key in zip(live, keys):
                g.apply(g.current, self.cache[key])
            live = [g for g in live if g.phase in SETUP]
        return games

    def score(self, games) -> list[float]:
        return [_sigmoid(v) for v in self._batch([self.encode(g, self.seat) for g in games])]


def candidates(planner, world, legal, seat) -> tuple[list[dict], list[float] | None]:
    """(lookahead candidates, one-step values of every legal action or None) at a real setup decision."""
    if world.phase != 'setup_settlement':
        return list(legal), None
    from catan_ai.encoding import encode_world
    one = logits(planner.net, [spot_row(world, seat, a['vertex'], encode_world) for a in legal])
    order = sorted(range(len(legal)), key=lambda i: (-one[i], i))
    if M is not None:
        order = order[:M]
    return [legal[i] for i in order], one


def choose_setup(planner, view, seat) -> tuple[dict, dict]:
    """(the vplace-pure action, diagnostics) at one of our setup decisions."""
    world = setup_world(planner, view)
    legal = view.legal_actions(seat)
    cands, one = candidates(planner, world, legal, seat)
    diag = {'legal': len(legal), 'candidates': len(cands), 'prefilter_rows': 0 if one is None else len(one)}
    if len(cands) == 1:
        return dict(cands[0]), diag
    games = []
    for action in cands:
        g = world.clone()
        g.apply(seat, action)
        games.append(g)
    ro = _Greedy(planner.net, seat)
    ro.finish(games)
    p = ro.score(games)
    best = max(range(len(cands)), key=lambda i: (p[i], -i))
    diag.update(rows=ro.rows + diag['prefilter_rows'], batches=ro.batches + (one is not None), best=best,
                scores=[round(x, 6) for x in p])
    return dict(cands[best]), diag


class PureValuePlacementMixin:
    """In front of the Release 16 planner class; ``VPLACE`` False is the base planner action for action."""

    VPLACE = True

    def _vp_state(self):
        if not hasattr(self, 'vplace_stats'):
            self.vplace_stats = {'settlements': 0, 'roads': 0, 'rows': 0}
        return self.vplace_stats

    def admission_identity(self):
        ident = super().admission_identity()
        ident['placement'] = (f'value-only lookahead (no P1): M={M} by one-step t15c, rollouts {OPPONENT} one-step '
                              f't15c from the placing seat, N={N}, end-of-setup net value' if self.VPLACE else 'off')
        return ident

    def choose(self, view, seat):
        if not self.VPLACE or view.phase not in SETUP:
            return super().choose(view, seat)
        action, diag = choose_setup(self, view, seat)
        stats = self._vp_state()
        stats['settlements' if view.phase == 'setup_settlement' else 'roads'] += 1
        stats['rows'] += diag.get('rows', diag['prefilter_rows'])
        return action


_CLASSES: dict = {}


def placement_class(base, on: bool):
    key = (base, on)
    if key not in _CLASSES:
        _CLASSES[key] = type(f'PureValuePlacement_{"on" if on else "off"}_{base.__name__}',
                             (PureValuePlacementMixin, base), {'VPLACE': on})
    return _CLASSES[key]


@contextmanager
def no_p1():
    """Construct a Release 16 planner without loading P1: ``PlacementValuePlanner.__init__`` gets ``setup_net`` None
    instead of the pinned P1 export (any later P1 call would raise). Every other pinned load passes through."""
    from catan_ai import value_arms_serving as vas
    real = vas._load_pinned

    def guarded(stem, pins, arm):
        if stem == 'p1' or arm == 'p1':
            return None
        return real(stem, pins, arm)
    vas._load_pinned = guarded
    try:
        yield
    finally:
        vas._load_pinned = real


def attach(bot):
    """Recompose a built Release 16 planner in place (constructor, RNG draws and weights untouched)."""
    if ENABLED and getattr(bot, 'setup_net', None) is not None:
        raise ValueError('vplace-pure must be built without P1 (value_placement_pure.no_p1)')
    bot.__class__ = placement_class(type(bot), ENABLED)
    bot._vp_state()
    return bot


def attest(bot):
    """``bot`` if its value net runs float32 on Accelerate and no setup net is loaded; raises otherwise."""
    from catan_ai.arena_tiles import identity
    found = identity(bot)
    if found != IDENTITY or getattr(bot, 'setup_net', None) is not None:
        raise ValueError(f'declared float32 Accelerate with no P1, but the loaded nets run {found}')
    return bot
