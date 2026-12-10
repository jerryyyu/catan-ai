"""Candidate policy ``planner_pv2_tiles_t9_fix``: served ``planner_pv2_tiles_va_t9`` with six
audit-identified logic and strategy bugfixes (separate registry name per ``docs/POLICIES.md``):

1. ``setup_road``: targets legal distance-2 settlement sites and port access rather than the
   permanently unbuildable distance-1 neighbor of ``pending_setup_vertex``.
2. ``setup_settlement`` (pick 2, ``setup_index >= 4``): grants adjacent starting resources before
   scoring the candidate placement.
3. ``_world(view)``: populates ``game.deck = ['unknown']`` whenever fewer than 25 development cards
   have been publicly bought, reviving the dead ``buy_development`` branch in ``_plan_value``
   (discards, trade offers, trade responses, and recipient-help guards).
4. ``_replay_safe``: prevents floating-point card-counting bank overflow from silently dropping
   known-legal root ``bank_trade`` or ``year_of_plenty`` candidates.
5. ``trade_response``: adds a leader-denial guard (refuses trades from ``public_points >= 8`` seats)
   and evaluates the offerer with ``_plan_value`` so the bot refuses trades that give an opponent an
   immediate win or a large same-turn build jump.
6. ``_pick``: finishes any incomplete ``road_building`` ``free_roads`` prefix before feeding the
   afterstate to the end-of-turn value transformer.
"""
from copy import deepcopy
import math

from .encoding import encode_world
from .engine import Resource
from .observation import Observation
from .planner import WEIGHTS
from .purchase_scoring import purchase_variants
from .pv_search import REPLACEABLE, _replay, candidate_sequences
from .tactical import public_projection
from .unified_planner import LAMBDA, LEADER_POINTS, AcceptanceOfferPlanner
from .value_arms_serving import ValueArmPlanner

_RESOURCES = tuple(Resource)
_WIN_VALUE = 100000.0


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _ensure_root_bank_supply(world, seat, action):
    """If float card-counting estimates summed above 19 for a resource that is known-legal at the
    root (present in ``view.actions``), scale down opponents' float estimates on a temporary working
    world so ``world.bank[r] >= req`` holds strictly under IEEE-754 float arithmetic."""
    need: dict[Resource, int] = {}
    kind = action['type']
    if kind == 'bank_trade':
        need[Resource(action['receive'])] = 1
    elif kind == 'play_development' and action.get('card') == 'year_of_plenty':
        for rname in action['resources']:
            r = Resource(rname)
            need[r] = need.get(r, 0) + 1
    if not need:
        return False
    repaired = False
    for r, req in need.items():
        if world.bank[r] >= req:
            continue
        repaired = True
        opp_sum = sum(p.resources[r] for s, p in enumerate(world.players) if s != seat)
        own_r = world.players[seat].resources[r]
        target_opp = max(0.0, 19.0 - own_r - req)
        if opp_sum > 0.0:
            scale = target_opp / opp_sum
            for s, p in enumerate(world.players):
                if s != seat:
                    p.resources[r] *= scale
        # Guard against IEEE-754 rounding leaving bank[r] a few ULPs below req.
        while world.bank[r] < req:
            donors = [s for s, p in enumerate(world.players) if s != seat and p.resources[r] > 0.0]
            if not donors:
                break
            donor = max(donors, key=lambda s: world.players[s].resources[r])
            shortfall = max(req - world.bank[r], math.ulp(19.0) * 8)
            world.players[donor].resources[r] = max(0.0, world.players[donor].resources[r] - shortfall)
    return repaired


def _replay_safe(world, seat, seq, root_legal):
    """Like ``pv_search._replay``, but protects known-legal root bank/YoP actions from float
    opponent-estimate bank overflow without leaving mutated opponent hands in the encoded state."""
    if seq and seq[0] in root_legal:
        saved_opp = [(s, dict(world.players[s].resources)) for s in range(len(world.players)) if s != seat]
        repaired = _ensure_root_bank_supply(world, seat, seq[0])
        if repaired:
            step0 = _replay(world, seat, [seq[0]])
            if step0 is None:
                return None
            world, bought = step0
            for s, hand in saved_opp:
                world.players[s].resources = hand
            if bought:
                return world, True
            return _replay(world, seat, seq[1:])
    return _replay(world, seat, seq)


def _setup_road_score(view, seat, edge):
    """Score a setup road by the best legal distance-2 settlement site (and port access) reachable
    from its outer endpoint, avoiding the unbuildable distance-1 vertex."""
    board = view.board
    occupied = view.occupied()
    origin = view.pending_setup_vertex
    far = edge[1] if edge[0] == origin else edge[0]
    port_at = {v: kind for verts, kind in board.ports for v in verts}
    own_resources = {
        tile.resource
        for tile in board.tiles
        if tile.number is not None and isinstance(tile.resource, Resource)
        and any(v in view.players[seat].settlements for v in tile.vertices)
    }

    def site_value(v):
        adj = [t for t in board.tiles if v in t.vertices and t.number is not None and isinstance(t.resource, Resource)]
        prod = sum((6 - abs(7 - t.number)) * WEIGHTS[t.resource] for t in adj)
        div = len({t.resource for t in adj})
        port_kind = port_at.get(v, 'none')
        port_bonus = 0.0
        if port_kind is None:
            port_bonus = 2.0
        elif port_kind != 'none':
            port_bonus = 3.0 if port_kind in own_resources else 1.0
        return prod + 1.5 * div + port_bonus

    legal_d2 = [
        n for n in board.neighbors[far]
        if n != origin and n not in occupied and not any(m in occupied for m in board.neighbors[n])
    ]
    if legal_d2:
        best_d2 = max(site_value(n) for n in legal_d2)
        second_d2 = sorted((site_value(n) for n in legal_d2), reverse=True)
        secondary = second_d2[1] if len(second_d2) > 1 else 0.0
        return (1, best_d2 + 0.25 * secondary, len(legal_d2))
    # Fallback if every distance-2 neighbor is already blocked: prefer open distance-3 reach.
    open_d3 = [
        m for n in board.neighbors[far] if n != origin
        for m in board.neighbors[n]
        if m != far and m not in occupied and not any(k in occupied for k in board.neighbors[m])
    ]
    return (0, max((site_value(m) for m in open_d3), default=0.0), len(open_d3))


class StrategyFixValueArmT9Planner(ValueArmPlanner):
    """``planner_pv2_tiles_va_t9`` with the six audit strategy & correctness bugfixes."""

    ARM = 't9'

    def _world(self, view):
        game = super()._world(view)
        if sum(e['action']['type'] == 'buy_development' for e in view.events) < 25:
            game.deck = ['unknown']
        return game

    def _trade_accept_score(self, game, seat, offer):
        """Evaluate accepting ``offer`` accounting for both our build plan and the offerer's
        immediate build plan on their active turn (prevents kingmaking without blocking our own
        winning trades when we sit at 8+ points)."""
        owner = offer['owner']
        child = self._copy(game)
        me, opp = child.players[seat], child.players[owner]
        for r, n in offer['give'].items():
            opp.resources[Resource(r)] = max(opp.resources[Resource(r)] - n, 0)
            me.resources[Resource(r)] += n
        for r, n in offer['receive'].items():
            me.resources[Resource(r)] -= n
            opp.resources[Resource(r)] += n
        self._scoring = True
        try:
            my_before = self._plan_value(game, seat)
            my_after = self._plan_value(child, seat)
            owner_before = self._plan_value(game, owner)
            owner_after = self._plan_value(child, owner)
            if owner_after >= _WIN_VALUE and owner_before < _WIN_VALUE:
                return None  # never hand the offerer an immediate winning build
            my_wins = my_after >= _WIN_VALUE and my_before < _WIN_VALUE
            owner_is_opp_leader = (
                game.players[owner].public_points >= LEADER_POINTS
                and game.players[owner].public_points >= game.players[seat].public_points
            )
            if owner_is_opp_leader and not my_wins:
                return None
            threat_before = max(self._seat_value(game, s) for s in range(len(game.players)) if s != seat)
            threat_after = max(self._seat_value(child, s) for s in range(len(child.players)) if s != seat)
        finally:
            self._scoring = False
        my_gain = my_after - my_before
        opp_help = max(owner_after - owner_before, threat_after - threat_before)
        return my_gain - LAMBDA * opp_help

    def _finish_free_roads(self, world, seat):
        """Complete any remaining free roads from a ``road_building`` prefix using the same
        served free-roads search policy before value scoring."""
        saved_turn = self.last_offer_turn
        try:
            while world.phase == 'free_roads' and world.winner is None:
                roads = world.legal_actions(seat)
                if not roads:
                    break
                action = AcceptanceOfferPlanner.choose(self, Observation.from_game(world, seat, include_events=False), seat)
                if action not in roads:
                    action = roads[0]
                world.apply_trusted(seat, action)
        finally:
            self.last_offer_turn = saved_turn

    def _pick(self, view, seat, fixed=True):
        if not fixed:
            return super()._pick(view, seat, fixed=False)
        root_legal = view.legal_actions(seat)
        base_world = self._world(view)
        options, rows = [], []
        for seq in candidate_sequences(self, view, seat, self.K):
            replayed = _replay_safe(base_world.clone(), seat, seq, root_legal)
            if replayed is None:
                continue
            world, bought = replayed
            if world.phase == 'free_roads':
                self._finish_free_roads(world, seat)
            if world.winner == seat:
                options.append((seq, None))
                continue
            if not bought:
                options.append((seq, [(1.0, False, len(rows))]))
                rows.append(encode_world(world, seat))
                continue
            spec = []
            for weight, won, x in purchase_variants(world, seat, view):
                if won:
                    spec.append((weight, True, None))
                else:
                    spec.append((weight, False, len(rows)))
                    rows.append(x)
            options.append((seq, spec))
        logits = self._logits(rows) if rows else []
        best, pick = -math.inf, None
        for seq, spec in options:
            if spec is None:
                value = math.inf
            elif len(spec) == 1 and spec[0][0] == 1.0 and not spec[0][1]:
                value = logits[spec[0][2]]
            else:
                all_won = all(won for _, won, _ in spec)
                p = sum(w * (1.0 if won else _sigmoid(logits[i])) for w, won, i in spec)
                value = math.inf if all_won else math.log(max(p, 1e-12) / max(1.0 - p, 1e-12))
            if value > best:
                best, pick = value, seq
        return pick

    def choose(self, view, seat):
        if view.phase == 'setup_road':
            legal = view.legal_actions(seat)
            return max(legal, key=lambda a: _setup_road_score(view, seat, a['edge']))
        if view.phase == 'setup_settlement':
            legal = view.legal_actions(seat)
            root = public_projection(view)

            def placement(action):
                child = deepcopy(root, {id(root.board): root.board})
                v = action['vertex']
                child.players[seat].settlements.add(v)
                if view.setup_index >= 4:
                    child._grant_adjacent(v, seat)
                return self._value(child, seat)

            return max(legal, key=placement)
        if view.phase == 'trade_response' and view.trade_offer is not None:
            actions = list(view.actions)
            accept = next((a for a in actions if a['type'] == 'accept_trade'), None)
            reject = next((a for a in actions if a['type'] == 'reject_trade'), None)
            if reject is not None:
                if accept is not None:
                    game = self._world(view)
                    net_gain = self._trade_accept_score(game, seat, view.trade_offer)
                    if net_gain is not None and net_gain > 0.0:
                        return accept
                return reject
        before = self.last_offer_turn
        served = AcceptanceOfferPlanner.choose(self, view, seat)
        if (view.phase != 'actions' or served['type'] in ('offer_trade', 'play_development')
                or served['type'] not in REPLACEABLE or not any(a['type'] == 'end_turn' for a in view.actions)):
            return served
        pick = self._pick(view, seat)
        self.last_offer_turn = before
        if pick is None:
            return served
        if not pick:
            if served['type'] == 'end_turn':
                return served
            legal = view.legal_actions(seat)
            action = (self._fallback(view, seat) if any(a['type'] == 'play_development' for a in legal)
                      else {'type': 'end_turn'})
            return self._end_of_turn_offer(view, seat, action)
        return pick[0]
