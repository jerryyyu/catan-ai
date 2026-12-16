"""Value-net placement for the Release 16 candidate (``value_swap_seat.make_r16_vplace_seat``). Arena candidate only.

Release 16 places its two setup settlements by the P1 placement net's afterstate argmax
(``value_arms_serving.PlacementValuePlanner``) and its two setup roads by the inherited pip rule
(``bots.HeuristicBot._road_score`` through ``EconomicPlanner._fallback``). ``ValuePlacementMixin`` replaces only
those four decisions with a lookahead to the end of setup scored by the planner's own actions-phase value net
(t15c), so the choice values the whole position at the start of play (resource mix against the others', ports,
expansion room, contention), not a placement net's one-step afterstate.

At each of our ``setup_settlement`` and ``setup_road`` decisions (declared 2026-12-15, before any game of
experiments/value-placement-r16-dev.json):

1. Candidates. Settlements: the top ``K`` (8) legal vertices by P1 afterstate logit (P1's argmax is always one).
   Roads: every legal setup road (2 or 3).
2. Rollouts. Each candidate is applied to the seat's world and the rest of setup is played out ``N`` (6) times,
   in the real snake order, to the first roll:
   * opponents' settlements: sampled from softmax(P1 logit / ``TAU``) (0.2) over their ``M`` (12) legal vertices
     with the most pips (P1 scores each afterstate from the placing seat);
   * our own later settlement: P1 argmax over every legal vertex (not this rule recursively; latency);
   * every road in the rollout, ours and theirs: Release 16's served pip rule.
   Setup grants are deterministic (the second settlement's adjacent tiles), so the samples average only over the
   opponent model. Sample ``n`` draws from the same stream for every candidate (common random numbers); the
   stream seed is a digest of the public position, never the planner's rng or the clock. When no opponent
   settlement remains, one rollout is exact and is used.
3. Score. The end-of-setup position is encoded from our seat (``encode_world``: seat-relative, phase-free) and
   scored by t15c; a candidate's score is its mean P(win) = mean sigmoid(logit). The best score is played; ties
   keep the P1 order (settlements) or the legal order (roads).

Release 16's own ``choose`` always runs first (the served pick, kept in ``vplace_stats``), so planner state and RNG
evolve exactly as in Release 16; the rollouts read only public setup state and draw no planner RNG. Every decision
after setup is Release 16's: the mixin returns ``super().choose`` outside the two setup phases. With
``ENABLED`` False it is Release 16 action for action.

Information: setup has no hidden hands. The world is the seat's card-counted world (``self._world(view)``) with
the setup counters copied from the view (``value_arms_serving.setup_afterstates``); the hidden development deck
does not enter the encoding.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import random

# Declared 2026-12-15 before any game of experiments/value-placement-r16-dev.json.
K = 8        # settlement candidates: top-K legal vertices by P1 afterstate logit
N = 6        # rollouts per candidate (common random numbers across candidates)
TAU = 0.2    # opponent model: softmax(P1 logit / TAU)
M = 12       # opponent settlement support: their M legal vertices with the most pips
SETUP = ('setup_settlement', 'setup_road')
ENABLED = True   # tests switch the arm off to compare with Release 16 action for action

_WEIGHTS = {2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 5, 9: 4, 10: 3, 11: 2, 12: 1}


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def pips(board, vertex: int) -> int:
    return sum(_WEIGHTS.get(t.number, 0) for t in board.tiles if vertex in t.vertices)


def road_rule(game, seat: int, legal: list[dict]) -> dict:
    """Release 16's setup road (``HeuristicBot.choose``: the first max of ``_road_score`` over the legal roads)."""
    from catan_ai.bots import HeuristicBot
    return max(legal, key=lambda a: HeuristicBot._road_score(game, seat, a['edge']))


def setup_world(planner, view):
    """The seat's world at a setup decision with the view's setup counters (as ``setup_afterstates``)."""
    world = planner._world(view)
    world.setup_index = view.setup_index
    world.pending_setup_vertex = view.pending_setup_vertex
    return world


def _key(game) -> tuple:
    return (game.setup_index, game.current, game.phase,
            tuple((tuple(sorted(p.settlements)), tuple(sorted(tuple(e) for e in p.roads)),
                   tuple(sorted((str(r), n) for r, n in p.resources.items()))) for p in game.players))


def stream_seed(game) -> str:
    """Digest of the public setup position (board numbers and resources, every piece, the setup counter)."""
    board = [(str(t.resource), t.number) for t in game.board.tiles]
    return hashlib.sha256(json.dumps([board, repr(_key(game))]).encode()).hexdigest()


def _child(game, seat, action):
    child = deepcopy(game, {id(game.board): game.board})
    child.apply(seat, action)
    return child


def spot_row(game, seat, vertex, encode):
    """``encode_world`` of ``game`` after ``seat`` places its setup settlement on ``vertex``, without copying the game:
    the settlement (and, from the second round, the engine's adjacent grant, ``Game._grant_adjacent``) is added in
    place and removed after encoding. Tests check it equals ``encode_world(_child(game, seat, action), seat)``."""
    player = game.players[seat]
    granted = []
    if game.setup_index >= 4:
        for res in game.board._vertex_tiles[vertex]:
            if game.bank[res] > 0:
                granted.append(res)
    player.settlements.add(vertex)
    for res in granted:
        player.resources[res] += 1
    try:
        return encode(game, seat)
    finally:
        player.settlements.discard(vertex)
        for res in granted:
            player.resources[res] -= 1


class _Rollouts:
    """Lockstep setup playouts; P1 afterstate logits batched per depth and memoized per position."""

    def __init__(self, planner, seat):
        from catan_ai.encoding import encode_world
        self.planner, self.seat, self.encode = planner, seat, encode_world
        self.cache: dict = {}
        self.p1_rows = 0

    def _settle(self, games):
        """For each game at a setup_settlement: (legal subset, P1 logits) of the placing seat."""
        need, out = {}, []
        for g in games:
            key = _key(g)
            out.append(key)
            if key in self.cache or key in need:
                continue
            s = g.current
            legal = g.legal_actions(s)
            if s != self.seat:
                legal = sorted(legal, key=lambda a: -pips(g.board, a['vertex']))[:M]
            need[key] = (legal, [spot_row(g, s, a['vertex'], self.encode) for a in legal])
        if need:
            rows = [r for _, rs in need.values() for r in rs]
            self.p1_rows += len(rows)
            logits = [float(v) for v in self.planner.setup_net.logits(rows)]
            i = 0
            for key, (legal, rs) in need.items():
                self.cache[key] = (legal, logits[i:i + len(rs)])
                i += len(rs)
        return [self.cache[k] for k in out]

    def finish(self, games, rngs):
        """Play every game to the end of setup in lockstep; returns the finished games."""
        live = list(range(len(games)))
        while live:
            for i in live:   # roads by the served rule, until every live game waits on a settlement
                g = games[i]
                while g.phase == 'setup_road':
                    g.apply(g.current, road_rule(g, g.current, g.legal_actions(g.current)))
            live = [i for i in live if games[i].phase == 'setup_settlement']
            if not live:
                break
            picks = self._settle([games[i] for i in live])
            for i, (legal, logits) in zip(live, picks):
                g = games[i]
                s = g.current
                if s == self.seat:
                    j = max(range(len(legal)), key=logits.__getitem__)
                else:
                    top = max(logits)
                    w = [math.exp((v - top) / TAU) for v in logits]
                    u, acc, j = rngs[i].random() * sum(w), 0.0, len(w) - 1
                    for k, wk in enumerate(w):
                        acc += wk
                        if u < acc:
                            j = k
                            break
                g.apply(s, legal[j])
        return games

    def score(self, games) -> list[float]:
        rows = [self.encode(g, self.seat) for g in games]
        return [_sigmoid(float(v)) for v in self.planner.net.logits(rows)]


def opponent_settlements_left(world, seat) -> int:
    """Opponent setup settlements still to come after the current decision."""
    return sum(1 for s in world.setup_order[world.setup_index + 1:] if s != seat)


def lookahead(planner, view, seat, candidates):
    """(mean end-of-setup P(win) per candidate action, diagnostics) for actions legal at this setup decision."""
    world = setup_world(planner, view)
    n = N if opponent_settlements_left(world, seat) else 1
    seed = stream_seed(world)
    games, rngs = [], []
    for action in candidates:
        start = _child(world, seat, action)
        for r in range(n):
            games.append(deepcopy(start, {id(start.board): start.board}))
            rngs.append(random.Random(f'{seed}:{r}'))
    ro = _Rollouts(planner, seat)
    ro.finish(games, rngs)
    p = ro.score(games)
    means = [sum(p[i * n:(i + 1) * n]) / n for i in range(len(candidates))]
    return means, {'samples': n, 'p1_rows': ro.p1_rows, 'rollouts': len(games)}


def choose_setup(planner, view, seat) -> tuple[dict, dict]:
    """(the value-placement action, diagnostics) at a setup decision."""
    legal = view.legal_actions(seat)
    if view.phase == 'setup_settlement':
        from catan_ai.value_arms_serving import setup_afterstates
        legal, rows = setup_afterstates(planner, view, seat)
        logits = [float(v) for v in planner.setup_net.logits(rows)]
        order = sorted(range(len(legal)), key=lambda i: (-logits[i], i))[:K]
        candidates = [legal[i] for i in order]
    else:
        candidates = list(legal)
    if len(candidates) == 1:
        return dict(candidates[0]), {'candidates': 1}
    means, diag = lookahead(planner, view, seat, candidates)
    best = max(range(len(candidates)), key=lambda i: (means[i], -i))
    diag.update(candidates=len(candidates), scores=[round(m, 6) for m in means], best=best)
    return dict(candidates[best]), diag


class ValuePlacementMixin:
    """In front of the Release 16 planner class; ``VPLACE`` False is the base planner action for action."""

    VPLACE = True

    def _vp_state(self):
        if not hasattr(self, 'vplace_stats'):
            self.vplace_stats = {'settlements': 0, 'roads': 0, 'settlement_flips': 0, 'road_flips': 0}
        return self.vplace_stats

    def admission_identity(self):
        ident = super().admission_identity()
        ident['placement'] = (f'value lookahead: K={K} N={N} tau={TAU} M={M}, end-of-setup net value'
                              if self.VPLACE else 'off')
        return ident

    def choose(self, view, seat):
        served = super().choose(view, seat)
        if not self.VPLACE or view.phase not in SETUP:
            return served
        action, _ = choose_setup(self, view, seat)
        stats = self._vp_state()
        kind = 'settlement' if view.phase == 'setup_settlement' else 'road'
        stats[f'{kind}s'] += 1
        stats[f'{kind}_flips'] += action != served
        return action


_CLASSES: dict = {}


def placement_class(base, on: bool):
    key = (base, on)
    if key not in _CLASSES:
        _CLASSES[key] = type(f'ValuePlacement_{"on" if on else "off"}_{base.__name__}', (ValuePlacementMixin, base),
                             {'VPLACE': on})
    return _CLASSES[key]


def attach(bot):
    """Recompose a built Release 16 planner in place (constructor, RNG draws and weights untouched)."""
    bot.__class__ = placement_class(type(bot), ENABLED)
    bot._vp_state()
    return bot
