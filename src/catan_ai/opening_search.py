"""Opening-placement search for the OpenHex 4p ladder: ``planner_pv2_tiles_va_t9_os`` (predeclared in
experiments/opening-search-oh.json, 2026-12-10).

The served T9 (``planner_pv2_tiles_va_t9``) except at its own ``setup_settlement`` decisions:

1. Candidates: the top ``K`` legal vertices by the P1 placement net's afterstate value
   (``value_arms_serving.setup_afterstates``); if the P1 weights are unavailable, by the served T9's own
   fitted economic placement score. ``diagnostics['setup']`` records which ranking was used.
2. Each candidate is played out ``R`` times. Stream ``r`` is identical for every candidate (common random
   numbers): the same dice/steal rng, the same development deck order and the same opponent styles.
3. Rollout world = the "OpenHex trade model": nobody (opponents or our seat) makes or accepts a domestic
   trade (``NoDomesticTrade``); bank and port trades stay legal. Opponents are T9 under that flag by
   default; the pool is configurable (``pool``) so a robust variant can mix in other styles.
   Our own seat in rollouts is T9 under the same flag whose LATER setup settlement is chosen by P1's
   afterstate value given the earlier one (``planner_pv2_tiles_va_p1``; T9's economic rule only if the P1
   weights are missing), so scoring a first pick scores it with its best follow-up, with the opponents taking
   spots in between in the real snake order.
   Back-to-back seat (our placements are setup placements 4 and 5, nothing in between): the pair is searched
   jointly. Plans = the top ``pair_first`` (K1) first picks, each with the served road and then the top
   ``pair_second`` (K2) second picks by the same ranking given it; every plan is played out from after both
   settlements on the same streams. The second placement then places the searched pair's second vertex.
   Setup roads are the served rule's; each is recorded in ``diagnostics['setup_roads']``.
4. Truncated playouts: ``horizon_rounds`` full rounds after setup, then our seat is scored by the T9 value
   net's P(win) from our own observation of the playout; a finished game scores 1 or 0. A candidate's score
   is its mean over the streams; the best score is placed (ties keep the ranking order).
5. Playouts run in a persistent spawn process pool of ``workers`` processes. Scores depend only on the
   streams (the stream seed comes from the public position, never from the served rng or the clock), not
   on the worker count or wall time.

Every other decision, including setup roads, is the served T9's: the class inherits T9 and the setup search
never touches the served rng or offer state.

Information: setup has no hidden hands. The playout world is rebuilt from the observation's public fields
only (board, robber, pieces, setup index, public hand sizes): settlements and roads are replayed in the
standard snake order through a fresh engine game, which re-derives every setup grant. A seat with two
settlements got its hand from its second one; which one that was comes from the public setup events when the
observation carries them (simulator), else from the public hand size (the bridges' synthetic events carry no
setup history); a remaining tie takes the lower vertex first and is counted in ``ambiguous_orders``. Only the
development deck order (hidden; the standard 25-card composition, nothing bought yet) and the dice are sampled.
"""
from __future__ import annotations

import atexit
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import math
import multiprocessing
import os
import random
import time

from .engine import Game, Player, Resource
from .value_arms_serving import CHECKPOINTS, PLACEMENT_ARMS, ValueArmPlanner, _load_pinned, setup_afterstates

DECK = ['knight'] * 14 + ['victory_point'] * 5 + ['monopoly', 'year_of_plenty', 'road_building'] * 2
SETUP_ORDER = (0, 1, 2, 3, 3, 2, 1, 0)
T9 = 'planner_pv2_tiles_va_t9'
P1 = 'planner_pv2_tiles_va_p1'
DOMESTIC = ('offer_trade', 'accept_trade')


# ------------------------------------------------------------------ rollout trade model
class NoDomesticTrade:
    """A rollout policy under the OpenHex trade model: ``domestic_trades`` False means it never offers a
    domestic trade and rejects every offer it receives. Bank and port trades are untouched. The wrapped
    policy's own offer step is switched off where it has one (``offers``); an offer it still returns is
    replaced by ending the turn (counted in ``blocked``). Only rollouts build this; served play never does."""

    domestic_trades = False

    def __init__(self, inner):
        self.inner = inner
        self.needs_history = getattr(inner, 'needs_history', True)
        self.blocked = 0
        if hasattr(inner, 'offers'):
            inner.offers = False

    def choose(self, view, seat):
        legal = view.legal_actions(seat)
        reject = next((a for a in legal if a['type'] == 'reject_trade'), None)
        if reject is not None:
            return reject
        action = self.inner.choose(view, seat)
        if action['type'] in DOMESTIC:
            self.blocked += 1
            action = next((a for a in legal if a['type'] == 'end_turn'),
                          next(a for a in legal if a['type'] not in DOMESTIC))
        return action


def rollout_policy(name, seed):
    from .bots import make_policy
    return NoDomesticTrade(make_policy(name, seed))


# ------------------------------------------------------------------ public world
def _grant_count(board, vertex):
    return sum(1 for tile in board.tiles if vertex in tile.vertices and isinstance(tile.resource, Resource))


def _event_settlement_order(view):
    """{seat: [vertex, ...]} in placement order from engine setup events, when the observation has them."""
    order = {}
    for event in view.events:
        action = event.get('action') or {}
        if event.get('phase') == 'setup_settlement' and action.get('type') == 'build_settlement':
            order.setdefault(event['seat'], []).append(action['vertex'])
    return order


def setup_world(view):
    """(the true setup state rebuilt from public information only, ambiguous_orders).

    Raises ValueError if the observation is not a consistent own ``setup_settlement`` position.
    """
    if view.phase != 'setup_settlement':
        raise ValueError(f'setup_world needs a setup_settlement observation, got {view.phase}')
    board, seat, index = view.board, view.seat, view.setup_index
    if not 0 <= index < len(SETUP_ORDER) or SETUP_ORDER[index] != seat:
        raise ValueError(f'setup index {index} is not seat {seat}\'s settlement')
    placed = SETUP_ORDER[:index]
    events = _event_settlement_order(view)
    ambiguous = 0
    order = {}
    for s, p in enumerate(view.players):
        settlements = sorted(p.settlements)
        if p.cities or len(settlements) != placed.count(s) or len(p.roads) != len(settlements):
            raise ValueError(f'seat {s}: pieces do not match setup index {index}')
        if len(settlements) == 2:
            if sorted(events.get(s, [])) == settlements:
                settlements = list(events[s])
            else:
                fits = [o for o in (settlements, settlements[::-1])
                        if _grant_count(board, o[1]) == p.resource_count]
                if not fits:
                    raise ValueError(f'seat {s}: hand size {p.resource_count} fits neither setup order')
                ambiguous += len(fits) > 1
                settlements = fits[0]
        roads = {}
        for edge in p.roads:
            touching = [v for v in settlements if v in edge]
            if len(touching) != 1 or touching[0] in roads:
                raise ValueError(f'seat {s}: road {edge} does not pair with one settlement')
            roads[touching[0]] = edge
        order[s] = [(v, roads[v]) for v in settlements]
    game = Game(board, [Player(str(s)) for s in range(4)], random.Random(0), robber_tile=view.robber_tile, deck=[])
    nth = [0] * 4
    for s in placed:
        vertex, edge = order[s][nth[s]]
        nth[s] += 1
        game.apply(s, {'type': 'build_settlement', 'vertex': vertex})
        game.apply(s, {'type': 'build_road', 'edge': sorted(edge)})
    if (game.phase, game.current, game.setup_index) != ('setup_settlement', seat, index):
        raise ValueError('replayed setup does not reach this decision')
    for s, p in enumerate(view.players):
        if sum(game.players[s].resources.values()) != p.resource_count:
            raise ValueError(f'seat {s}: replayed hand size differs from the public one')
    if game.players[seat].resources != dict(view.players[seat].resources):
        raise ValueError('replayed own hand differs from the observation')
    return game, ambiguous


def stream_seed(view, seat):
    """The base stream seed of this decision, from the public position only."""
    tiles = tuple((str(t.resource), t.number) for t in view.board.tiles)
    pieces = tuple((tuple(sorted(p.settlements)), tuple(sorted(tuple(e) for e in p.roads))) for p in view.players)
    return random.Random(repr((tiles, pieces, view.setup_index, seat))).randrange(1 << 40)


def stream_world(world, stream):
    """``world`` for playout stream ``stream``: its own dice/steal rng and deck order."""
    game = deepcopy(world)
    game.rng = random.Random(stream)
    game.deck = list(DECK)
    game.rng.shuffle(game.deck)
    return game


def stream_names(stream, seat, own, pool):
    """Rollout policy names per seat for ``stream``; the same for every candidate (common random numbers)."""
    pick = random.Random(f'opponents:{stream}')
    return [own if s == seat else pool[pick.randrange(len(pool))] for s in range(4)]


# ------------------------------------------------------------------ playouts (pool workers)
_EVAL = {}


def _evaluator():
    """The T9 value net (pinned) and a T9 planner for the chooser's card-counted world, cached per process."""
    if 'bot' not in _EVAL:
        from .bots import make_policy
        _EVAL['bot'] = make_policy(T9, 0)
    return _EVAL['bot']


def horizon_value(game, seat):
    """T9's P(win) for ``seat`` from its own observation of ``game`` (1/0 once the game is decided)."""
    if game.winner is not None:
        return float(game.winner == seat)
    from .encoding import encode_world
    from .observation import Observation
    bot = _evaluator()
    logit = float(bot.net.logits([encode_world(bot._world(Observation.from_game(game, seat)), seat)])[0])
    return 1.0 / (1.0 + math.exp(-logit)) if logit > -700 else 0.0


def playout(job):
    """One truncated playout: (score, domestic trade actions applied, offers blocked).

    ``actions`` are our seat's placements under evaluation (one settlement, or for back-to-back seats a
    settlement, its road and the second settlement), applied before the stream's play starts."""
    world, seat, actions, stream, horizon_rounds, own, pool = job
    from .observation import Observation
    game = stream_world(world, stream)
    names = stream_names(stream, seat, own, pool)
    bots = [rollout_policy(names[s], stream * 4 + s) for s in range(4)]
    for action in actions:
        game.apply(seat, action)
    domestic = 0
    end = 4 * horizon_rounds  # turn counts player turns; setup is turn 0
    while game.winner is None and (game.phase.startswith('setup') or game.turn < end):
        s = game.current
        chosen = bots[s].choose(Observation.for_policy(game, s, bots[s]), s)
        domestic += chosen['type'] in DOMESTIC
        game.apply(s, chosen)
    return horizon_value(game, seat), domestic, sum(b.blocked for b in bots)


_POOLS = {}


def _pool(workers):
    if workers not in _POOLS:
        _POOLS[workers] = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn'))
    return _POOLS[workers]


@atexit.register
def _shutdown_pools():
    for pool in _POOLS.values():
        pool.shutdown(wait=False, cancel_futures=True)
    _POOLS.clear()


def run_playouts(jobs, workers):
    if workers > 1:
        return list(_pool(workers).map(playout, jobs, chunksize=1))
    return [playout(job) for job in jobs]


# ------------------------------------------------------------------ the policy
def _int_env(name, default):
    value = os.environ.get(name)
    return default if value in (None, '') else int(value)


class OpeningSearchPlanner(ValueArmPlanner):
    """``planner_pv2_tiles_va_t9_os``: served T9 with its setup settlements chosen by truncated playouts under
    the OpenHex trade model (module docstring)."""

    ARM = 't9'
    needs_history = True
    candidates = 8          # K
    playouts = 40           # R per candidate (K * R = 320 playouts per decision)
    horizon_rounds = 12
    pool = (T9,)            # opponent styles in rollouts (each wrapped in NoDomesticTrade)
    pair_first = 4          # K1: back-to-back seat, first picks
    pair_second = 2         # K2: second picks per first pick (K1 * K2 = K plans)
    workers = 8             # operational only (CATAN_OS_WORKERS); results never depend on it
    require_p1 = True       # Codex HOLD @e651c6b: the admitted variant ranks by P1; no silent economic fallback
    _pair_plan = None

    def __init__(self, rng=None):
        super().__init__(rng)
        self.workers = _int_env('CATAN_OS_WORKERS', self.workers)
        try:
            self.setup_net = _load_pinned('p1', PLACEMENT_ARMS, 'p1')
            self.ranking = 'p1'
        except (OSError, ValueError, KeyError) as exc:
            if self.require_p1 or (CHECKPOINTS / 'value_tiles_va_p1.npz').exists():
                raise  # missing or not the gated export: fail closed rather than silently rank otherwise
            self.setup_net, self.ranking, self.ranking_error = None, 't9_economic', repr(exc)
        self.diagnostics = {'setup': [], 'identity': {
            'ranking': self.ranking, 'p1_pin': PLACEMENT_ARMS.get('p1') if self.ranking == 'p1' else None,
            'candidates': self.candidates, 'playouts': self.playouts, 'horizon_rounds': self.horizon_rounds,
            'pair_first': self.pair_first, 'pair_second': self.pair_second, 'pool': list(self.pool)}}

    # -------------------------------------------------------------- ranking
    def economic_ranking(self, view, seat):
        """The served T9's setup-settlement order (its choice first; stable, as its max() keeps the first)."""
        from .tactical import public_projection
        root = public_projection(view)
        if self.buy_after_root and sum(e['action']['type'] == 'buy_development' for e in view.events) < 25:
            root.deck = ['unknown']
        legal = view.legal_actions(seat)

        def placement(action):
            child = root.clone(copy_seats=(seat,))
            child.players[seat].settlements.add(action['vertex'])
            return self._value(child, seat)
        scores = [placement(a) for a in legal]
        return [legal[i] for i in sorted(range(len(legal)), key=lambda i: -scores[i])]

    def p1_ranking(self, view, seat):
        """P1's afterstate order (its choice first; stable)."""
        legal, rows = setup_afterstates(self, view, seat)
        logits = [float(v) for v in self.setup_net.logits(rows)]
        return [legal[i] for i in sorted(range(len(legal)), key=lambda i: -logits[i])]

    def ranked(self, view, seat):
        return self.p1_ranking(view, seat) if self.ranking == 'p1' else self.economic_ranking(view, seat)

    # -------------------------------------------------------------- search
    def _search(self, view, seat, plans, ranking):
        """Score each plan (our placements, applied in order before the streams play) by the mean of its
        ``playouts`` truncated playouts; stream ``r`` is the same for every plan. Returns (scores, record)."""
        started = time.perf_counter()
        world, ambiguous = setup_world(view)
        base = stream_seed(view, seat)
        own = P1 if self.ranking == 'p1' else T9
        jobs = [(world, seat, plan, base + r, self.horizon_rounds, own, tuple(self.pool))
                for plan in plans for r in range(self.playouts)]
        results = run_playouts(jobs, self.workers)
        n = self.playouts
        scores = [sum(v for v, _, _ in results[i * n:(i + 1) * n]) / n for i in range(len(plans))]
        record = {'setup_index': view.setup_index, 'ranking': self.ranking, 'ambiguous_orders': ambiguous,
                  'ranked': [a['vertex'] for a in ranking],
                  'plans': [[a.get('vertex', a.get('edge')) for a in plan] for plan in plans],
                  'scores': [round(x, 6) for x in scores],
                  'domestic_trades': sum(d for _, d, _ in results), 'offers_blocked': sum(b for _, _, b in results),
                  'base_stream': base, 'R': n, 'horizon_rounds': self.horizon_rounds,
                  'pool': list(self.pool), 'workers': self.workers, 'playouts_total': len(jobs)}
        if record['domestic_trades']:
            raise RuntimeError(f'{record["domestic_trades"]} domestic trade actions in OpenHex-model rollouts')
        record['seconds'] = round(time.perf_counter() - started, 3)
        return scores, record

    def placement_scores(self, view, seat):
        """[(action, mean score)] over the top-K candidates, plus the decision record."""
        ranked = self.ranked(view, seat)[:self.candidates]
        scores, record = self._search(view, seat, [[a] for a in ranked], ranked)
        record.update(mode='single', K=self.candidates)
        return list(zip(ranked, scores)), record

    def _served_road(self, view, seat):
        """The served T9's setup road on ``view`` (on a copy, so the served state is untouched)."""
        return ValueArmPlanner.choose(deepcopy(self), view, seat)

    def pair_plans(self, view, seat):
        """Back-to-back seat (our settlements are setup placements 4 and 5): the top-K1 first picks; for each,
        the served road and then the top-K2 second picks by the same ranking given that first settlement."""
        from .observation import Observation
        world, _ = setup_world(view)
        firsts = self.ranked(view, seat)[:self.pair_first]
        plans = []
        for first in firsts:
            child = deepcopy(world)
            child.apply(seat, first)
            road = self._served_road(Observation.from_game(child, seat), seat)
            child.apply(seat, road)
            for second in self.ranked(Observation.from_game(child, seat), seat)[:self.pair_second]:
                plans.append([first, road, second])
        return firsts, plans

    def pair_scores(self, view, seat):
        firsts, plans = self.pair_plans(view, seat)
        scores, record = self._search(view, seat, plans, firsts)
        record.update(mode='pair', K1=self.pair_first, K2=self.pair_second)
        return list(zip(plans, scores)), record

    def choose(self, view, seat):
        if view.phase == 'setup_road':
            action = super().choose(view, seat)
            self.diagnostics.setdefault('setup_roads', []).append(
                {'setup_index': view.setup_index, 'settlement': view.pending_setup_vertex,
                 'edge': sorted(action['edge'])})
            return action
        if view.phase != 'setup_settlement':
            return super().choose(view, seat)
        legal = view.legal_actions(seat)
        if len(legal) < 2:
            return legal[0]
        plan, self._pair_plan = self._pair_plan, None
        if plan is not None:  # the second half of a pair searched at our previous (back-to-back) placement
            first, road, second = plan
            if first['vertex'] in view.players[seat].settlements and second in legal:
                self.diagnostics['setup'].append({'setup_index': view.setup_index, 'mode': 'pair_second',
                                                  'chosen': second['vertex'],
                                                  'road_as_planned': road['edge'] in [sorted(e) for e in
                                                                                      view.players[seat].roads]})
                return second
        index = view.setup_index
        back_to_back = index + 1 < len(SETUP_ORDER) and SETUP_ORDER[index + 1] == seat
        try:
            if back_to_back:
                scored, record = self.pair_scores(view, seat)
            else:
                scored, record = self.placement_scores(view, seat)
        except ValueError as exc:  # an inconsistent public position: fail to the ranking's own choice
            choice = self.ranked(view, seat)[0]
            self.diagnostics['setup'].append({'setup_index': index, 'ranking': self.ranking,
                                              'fallback': str(exc), 'chosen': choice['vertex']})
            return choice
        best = max(range(len(scored)), key=lambda i: (scored[i][1], -i))
        if back_to_back:
            self._pair_plan = scored[best][0]
            choice = scored[best][0][0]
            record['chosen_pair'] = [scored[best][0][0]['vertex'], scored[best][0][2]['vertex']]
        else:
            choice = scored[best][0]
        record['chosen'] = choice['vertex']
        self.diagnostics['setup'].append(record)
        return choice
