"""The served P1 tuned for the OpenHex 4p ladder: expansion (E) and acceptance-weighted trading (T).

``planner_pv2_tiles_va_p1_oh_et`` (experiments/openhex-p1-et-dev.json) and the same planner on the t12s value net. Setup
settlements and every decision neither component covers are P1's.

* **E (expansion).** In the actions phase, every sequence that builds a settlement this turn (a legal
  settlement; a road then a settlement on the spot it opens; one or two bank/port trades that complete the
  settlement cost, then the settlement) is scored by the served PV comparison next to the served candidates.
  The best settlement sequence is played unless the best alternative's logit is higher by more than
  ``SETTLE_MARGIN``. Otherwise the PV comparison also scores every legal single road, and a sequence that
  builds roads but no settlement gains ``ROAD_WEIGHT`` logits per pip of race value it adds: the race value of
  a position is the best open settlement spot's pips (plus ``NEW_TYPE_PIPS`` per resource type we do not yet
  produce) times ``DISTANCE_DECAY`` per road still needed (at most ``MAX_DISTANCE``), times ``RACE_FACTOR`` by
  whether we need fewer, as many or more roads than the nearest opponent.
* **T (trading).** Offers are valued by the probability that an OpenHex offer of that shape executes
  (experiments/openhex-trade-acceptance.json, fitted from the public 4p archive), not by the in-game answer
  record with its optimistic prior. Shapes ``1:1``, ``2:1`` and ``1+1:1``; an offer is proposed when its
  acceptance-weighted gain clears ``OH_OFFER_MARGIN``, best first, at most ``OFFERS_PER_TURN`` distinct offers
  per turn.
Every decision reads the ``Observation`` only (the card-counted world of the served planner, the public board).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .engine import COSTS, RESOURCES, Resource
from .planner import _BIT, _board_planner_info
from .purchase_scoring import _sigmoid, deck_prior, purchase_variants
from .pv_search import _replay, candidate_sequences
from .turn_encoder import TurnRootEncoder
from .unified_planner import HELP_WEIGHT, LAMBDA, LEADER_POINTS
from .value_arms_serving import PlacementValuePlanner

ROOT = Path(__file__).resolve().parents[2]
ACCEPTANCE_TABLE = ROOT / 'experiments' / 'openhex-trade-acceptance.json'
# The bytes the DEV scored (receipts openhex-p1-et-dev-v1 record this digest); the served P1+E+T refuses any other.
ACCEPTANCE_TABLE_SHA256 = '55cee68d4a221a4139302aeafc9d6af8de677d788c7745750d6905f347a98fd8'

# Declared 2026-12-10 before any game (experiments/openhex-tuned-dev.json).
SETTLE_MARGIN = 0.25        # logits: a settlement is played unless an alternative is better by more than this
ROAD_WEIGHT = 0.05          # logits per pip of race value a road sequence adds
DISTANCE_DECAY = 0.6        # race value multiplier per road still needed
MAX_DISTANCE = 3            # spots further than this many roads do not count
NEW_TYPE_PIPS = 1.0         # race value of a spot: its pips plus this per resource type we do not produce
RACE_FACTOR = (1.0, 0.5, 0.2)   # we need fewer / as many / more roads than the nearest opponent
OH_OFFER_MARGIN = 0.05      # minimum acceptance-weighted gain of an offer
OFFERS_PER_TURN = 3
_SETTLEMENT = COSTS['settlement']


_SPOT_INFO_CACHE: dict[int, tuple] = {}


def _spot_board_info(board):
    key = id(board)
    hit = _SPOT_INFO_CACHE.get(key)
    if hit is not None and hit[0] is board:
        return hit[1]
    pips: dict[int, int] = {}
    kinds: dict[int, set] = {}
    for t in board.tiles:
        if t.number is None or not isinstance(t.resource, Resource):
            continue
        p = 6 - abs(7 - t.number)
        for v in t.vertices:
            pips[v] = pips.get(v, 0) + p
            kinds.setdefault(v, set()).add(t.resource)
    info = tuple((v, pips[v], frozenset(kinds[v])) for v in pips)
    if len(_SPOT_INFO_CACHE) > 256:
        _SPOT_INFO_CACHE.clear()
    _SPOT_INFO_CACHE[key] = (board, info)
    return info


def road_distances(state, seat, limit=MAX_DISTANCE):
    """{vertex: roads ``seat`` still needs so a road of its touches the vertex}, up to ``limit``.

    Works on an ``Observation`` or a ``Game`` (public pieces only). Roads owned by others are closed and a
    path cannot continue through a vertex with another seat's building."""
    info = _board_planner_info(state.board)
    adj, edge_index = info[1], info[3]
    n_verts = len(adj)
    own_roads = 0
    enemy_roads = 0
    blocked_mask = 0
    start_mask = 0
    for s, p in enumerate(state.players):
        if s == seat:
            for e in p.roads:
                u, v = (e[0], e[1]) if e[0] < e[1] else (e[1], e[0])
                own_roads |= _BIT[edge_index[(u, v)]]
                start_mask |= _BIT[u] | _BIT[v]
            for v in p.settlements:
                start_mask |= _BIT[v]
            for v in p.cities:
                start_mask |= _BIT[v]
        else:
            for e in p.roads:
                u, v = (e[0], e[1]) if e[0] < e[1] else (e[1], e[0])
                enemy_roads |= _BIT[edge_index[(u, v)]]
            for v in p.settlements:
                blocked_mask |= _BIT[v]
            for v in p.cities:
                blocked_mask |= _BIT[v]
    inf = limit + 1
    dist = [inf] * n_verts
    buckets: list[list[int]] = [[] for _ in range(limit + 1)]
    b0 = buckets[0]
    m = start_mask
    while m:
        lsb = m & -m
        v = lsb.bit_length() - 1
        dist[v] = 0
        b0.append(v)
        m ^= lsb
    for cost in range(limit + 1):
        q = buckets[cost]
        idx = 0
        while idx < len(q):
            u = q[idx]
            idx += 1
            if dist[u] != cost or (blocked_mask & _BIT[u]):
                continue
            for n, ebit in adj[u]:
                if enemy_roads & ebit:
                    continue
                cand = cost if (own_roads & ebit) else cost + 1
                if cand > limit or dist[n] <= cand:
                    continue
                dist[n] = cand
                buckets[cand].append(n)
    return {v: d for v, d in enumerate(dist) if d <= limit}


def open_spots(state):
    """Vertices where a settlement could ever stand: empty and no adjacent building (the distance rule)."""
    adj_mask = _board_planner_info(state.board)[2]
    forbidden = 0
    for p in state.players:
        for v in p.settlements:
            forbidden |= adj_mask[v]
        for v in p.cities:
            forbidden |= adj_mask[v]
    return [v for v in range(len(adj_mask)) if not (forbidden & _BIT[v])]


def spot_values(board, produced):
    """{vertex: pips + NEW_TYPE_PIPS per resource type not in ``produced``}."""
    return {v: p + NEW_TYPE_PIPS * len(ks - produced) for v, p, ks in _spot_board_info(board)}


def race_value(state, seat):
    """Best open spot's value x DISTANCE_DECAY**roads needed x RACE_FACTOR vs the nearest opponent (0 if none)."""
    me = state.players[seat]
    if len(me.settlements) >= 5:
        return 0.0
    produced = set()
    for t in state.board.tiles:
        if isinstance(t.resource, Resource) and any(v in me.settlements or v in me.cities for v in t.vertices):
            produced.add(t.resource)
    values = spot_values(state.board, produced)
    mine = road_distances(state, seat)
    roads_left = 15 - len(me.roads)
    theirs = [road_distances(state, s) for s in range(len(state.players)) if s != seat]
    best = 0.0
    for v in open_spots(state):
        d = mine.get(v)
        if d is None or d > roads_left or v not in values:
            continue
        if d == 0 and not any(v in e for e in me.roads):
            continue  # a building vertex's neighbour without our road is not reachable at zero roads
        other = min((t.get(v, math.inf) for t in theirs), default=math.inf)
        factor = RACE_FACTOR[0] if d < other else RACE_FACTOR[1] if d == other else RACE_FACTOR[2]
        best = max(best, values[v] * DISTANCE_DECAY ** d * factor)
    return best


# ------------------------------------------------------------------------------------------------ trade table
def load_acceptance(path=None):
    path = ACCEPTANCE_TABLE if path is None else path
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != ACCEPTANCE_TABLE_SHA256:
        raise ValueError(f'{Path(path).name}: bytes differ from the pinned acceptance table {ACCEPTANCE_TABLE_SHA256}')
    return json.loads(raw)['table']


def acceptance(table, shape, get):
    """P(an OpenHex offer of ``shape`` asking for one ``get`` executes), per the declared lookup."""
    cell = table.get(shape)
    if cell is None:
        return table['other']['p']
    by_get = cell.get('by_get') or {}
    key = get.value if isinstance(get, Resource) else get
    return by_get[key]['p'] if key in by_get else cell['p']


# ------------------------------------------------------------------------------------------------ planner
class OpenHexTunedP1Planner(PlacementValuePlanner):
    """``planner_pv2_tiles_va_p1`` with expansion (E) and acceptance-weighted trading (T); see the module docstring."""

    def __init__(self, rng=None, net=None):
        super().__init__(rng, net)
        # The accept_* counters belong to a retired answer head; they stay at 0 because sealed receipts carry them.
        self.stats = {'settle_forced': 0, 'settle_bank_completed': 0, 'road_bias_changed': 0,
                      'oh_offers': 0, 'accept_clone': 0, 'accept_fallback': 0}
        self._oh_turn, self._oh_made = None, []
        self.acceptance_table = load_acceptance()

    def admission_identity(self):
        """What this planner loaded, for the arena's DEV admission (keys are those of the sealed receipts)."""
        return {'switches': 'ET', 'clone_status': 'off',
                'acceptance_table_sha256': hashlib.sha256(ACCEPTANCE_TABLE.read_bytes()).hexdigest()}

    def choose(self, view, seat):
        if view.phase == 'actions' and any(a['type'] == 'end_turn' for a in view.actions):
            forced = self._expansion(view, seat)
            if forced is not None and forced in view.legal_actions(seat):
                return forced
        return super().choose(view, seat)

    # ----------------------------------------------------------------------------------- PV scoring
    def _score_sequences(self, view, seat, seqs, base_world=None):
        """[(seq, value, world)] by ``planner_pv2_tiles_buyfix``'s comparison (``PVSearchTilesBuyFixPlanner._pick``):
        raw logit, inf for an immediate win, purchases as the deck-prior mean win probability."""
        base_world = self._world(view) if base_world is None else base_world
        root_enc = TurnRootEncoder(base_world, seat)
        prior, options, rows = None, [], []
        for seq in seqs:
            replayed = _replay(base_world.clone() if seq else base_world, seat, seq)
            if replayed is None:
                continue
            world, bought = replayed
            if world.winner == seat:
                options.append((seq, None, world))
                continue
            if not bought:
                options.append((seq, [(1.0, False, len(rows))], world))
                rows.append(root_enc.encode_afterstate(world))
                continue
            if prior is None:
                prior = deck_prior(view, seat)
            spec = []
            for weight, won, x in purchase_variants(world, seat, view, prior=prior, _root_encoder=root_enc):
                spec.append((weight, True, None) if won else (weight, False, len(rows)))
                if not won:
                    rows.append(x)
            options.append((seq, spec, world))
        logits = self._logits(rows) if rows else []
        out = []
        for seq, spec, world in options:
            if spec is None:
                value = math.inf
            elif len(spec) == 1 and spec[0][0] == 1.0 and not spec[0][1]:
                value = logits[spec[0][2]]
            else:
                all_won = all(won for _, won, _ in spec)
                p = sum(w * (1.0 if won else _sigmoid(logits[i])) for w, won, i in spec)
                value = math.inf if all_won else math.log(max(p, 1e-12) / max(1.0 - p, 1e-12))
            out.append((seq, value, world))
        return out

    @staticmethod
    def _argmax(scored):
        best, pick = -math.inf, None
        for seq, value, _ in scored:
            if value > best:
                best, pick = value, seq
        return pick, best

    # ----------------------------------------------------------------------------------- E: expansion
    def settlement_sequences(self, view, seat):
        """Every sequence that builds a settlement this turn: direct, road then settlement, or one or two
        bank/port trades completing the cost then the settlement. Legality is checked by the replay."""
        legal = view.legal_actions(seat)
        me = view.players[seat]
        if len(me.settlements) >= 5:
            return []
        world = self._world(view)
        spots = world._legal_settlements(seat)
        hand = me.resources
        seqs = [[a] for a in legal if a['type'] == 'build_settlement']
        road_cost = COSTS['road']
        if all(hand[r] >= _SETTLEMENT[r] + road_cost.get(r, 0) for r in _SETTLEMENT):
            for a in legal:
                if a['type'] != 'build_road':
                    continue
                child = world.clone()
                child.apply_trusted(seat, a)
                for v in child._legal_settlements(seat):
                    if v not in spots:
                        seqs.append([a, {'type': 'build_settlement', 'vertex': v}])
        missing = [r for r in _SETTLEMENT for _ in range(max(0, _SETTLEMENT[r] - hand[r]))]
        if spots and 1 <= len(missing) <= 2:
            for trades in self._completions(view, hand, missing):
                for v in spots:
                    seqs.append(list(trades) + [{'type': 'build_settlement', 'vertex': v}])
        # The replay runs on the card-counted world, whose bank is 19 minus *estimated* hands: a trade for a
        # resource the real bank has run out of can look legal there (seed 5151598: 0 brick in the bank, 0.76
        # in the estimate). Keep only sequences whose executed first step is legal in the real position.
        return [seq for seq in seqs if seq[0] in legal]

    @staticmethod
    def _completions(view, hand, missing):
        """Bank/port trade lists that turn ``hand`` into one affording a settlement (surplus cards only)."""
        out = []

        def rec(h, need, done):
            if not need:
                out.append(done)
                return
            want = need[0]
            for give in RESOURCES:
                rate = view.rates[give]
                if give == want or h[give] - _SETTLEMENT.get(give, 0) < rate:
                    continue
                h2 = dict(h)
                h2[give] -= rate
                h2[want] += 1
                rec(h2, need[1:], done + [{'type': 'bank_trade', 'give': give.value, 'receive': want.value}])
        rec(dict(hand), list(missing), [])
        seen, unique = set(), []
        for trades in out:
            key = json.dumps(trades, sort_keys=True)
            if key not in seen:
                seen.add(key)
                unique.append(trades)
        return unique

    def _expansion(self, view, seat):
        settle = self.settlement_sequences(view, seat)
        if not settle:
            return None
        self._served_tree = None  # never reuse a tree searched for another view
        others = candidate_sequences(self, view, seat, self.K)
        keys = {json.dumps(s, sort_keys=True) for s in settle}
        scored = self._score_sequences(view, seat, settle + [s for s in others if json.dumps(s, sort_keys=True) not in keys])
        mine = [row for row in scored if any(a['type'] == 'build_settlement' for a in row[0])]
        rest = [row for row in scored if not any(a['type'] == 'build_settlement' for a in row[0])]
        pick, value = self._argmax(mine)
        _, alternative = self._argmax(rest)
        if pick is None or alternative - value > SETTLE_MARGIN:
            return None
        self.stats['settle_forced'] += 1
        if pick[0]['type'] == 'bank_trade':
            self.stats['settle_bank_completed'] += 1
        return pick[0]

    def _openhex_sequences(self, view, seat):
        seqs = candidate_sequences(self, view, seat, self.K)
        keys = {json.dumps(s, sort_keys=True) for s in seqs}
        for a in view.legal_actions(seat):
            if a['type'] == 'build_road' and json.dumps([a], sort_keys=True) not in keys:
                seqs.append([a])
        return seqs

    def _pick(self, view, seat):
        seqs = self._openhex_sequences(view, seat)
        base_world = self._world(view)
        before = race_value(base_world, seat)
        scored = self._score_sequences(view, seat, seqs, base_world)
        plain, _ = self._argmax(scored)
        biased = []
        for seq, value, world in scored:
            kinds = {a['type'] for a in seq}
            if 'build_road' in kinds and 'build_settlement' not in kinds and math.isfinite(value):
                value += ROAD_WEIGHT * (race_value(world, seat) - before)
            biased.append((seq, value, world))
        pick, _ = self._argmax(biased)
        if pick != plain:
            self.stats['road_bias_changed'] += 1
        return pick

    # ----------------------------------------------------------------------------------- T: offers
    def _end_of_turn_offer(self, view, seat, action):
        if view.phase != 'actions' or action.get('type') != 'end_turn':
            return action
        if self._oh_turn != view.turn:
            self._oh_turn, self._oh_made = view.turn, []
        if len(self._oh_made) >= OFFERS_PER_TURN:
            return action
        offers = self.ranked_offers(view, seat)
        for _gain, offer in offers:
            key = json.dumps([offer['give'], offer['receive']], sort_keys=True)
            if key in self._oh_made:
                continue
            self._oh_made.append(key)
            self.stats['oh_offers'] += 1
            return offer
        return action

    def ranked_offers(self, view, seat):
        """[(acceptance-weighted gain, offer)] over the shapes in ``OFFER_SHAPES``, best first, gain above the
        margin. Gain = P(shape, get executes) x (my plan-value gain - LAMBDA x the threat change - HELP_WEIGHT x
        the recipient's own plan gain), each recipient weighted by the card-counted chance it holds the card;
        the best recipient is named (OpenHex shows the offer to every seat)."""
        game = self._world(view)
        n = len(game.players)
        hand = game.players[seat].resources
        self._scoring = True
        try:
            node = self._make_plan_node(game, seat)
            base_mine = self._plan_value(game, seat, _plan_node=node)
            parts = {s: self._seat_hand_parts(game, s) for s in range(n) if s != seat}
            opp = {s: self._eval_hand_parts(parts[s][0], parts[s][1], game.players[s].resources) for s in parts}
            base = base_mine - LAMBDA * max(opp.values())
            rec_nodes, rec_base = {}, {}
            out = []
            for give in self._gives(hand):
                for get in RESOURCES:
                    if get in give:
                        continue
                    shape = self._shape(give)
                    p = acceptance(self.acceptance_table, shape, get)
                    after = dict(hand)
                    for r, k in give.items():
                        after[r] -= k
                    after[get] += 1
                    mine = self._eval_plan_node(node, seat, after[Resource.BRICK], after[Resource.LUMBER],
                                                after[Resource.WOOL], after[Resource.GRAIN], after[Resource.ORE], 0)
                    best = None
                    for rec in range(n):
                        if rec == seat or game.players[rec].public_points >= LEADER_POINTS:
                            continue
                        held = game.players[rec].resources[get]
                        chance = min(1.0, held)
                        if chance <= 0:
                            continue
                        rh = dict(game.players[rec].resources)
                        rh[get] = max(held - 1, 0)
                        for r, k in give.items():
                            rh[r] += k
                        rec_val = self._eval_hand_parts(parts[rec][0], parts[rec][1], rh)
                        threat = max([rec_val] + [opp[s] for s in opp if s != rec])
                        gain = chance * ((mine - LAMBDA * threat) - base)
                        if gain <= 0:
                            continue
                        if rec not in rec_nodes:
                            rec_nodes[rec] = self._make_plan_node(game, rec)
                            rec_base[rec] = self._plan_value(game, rec, _plan_node=rec_nodes[rec])
                        child = game.clone(copy_seats=(seat, rec))
                        child.players[rec].resources = rh
                        help_ = self._plan_value(child, rec, _plan_node=rec_nodes[rec]) - rec_base[rec]
                        gain -= chance * HELP_WEIGHT * max(help_, 0.0)
                        if best is None or gain > best[0]:
                            best = (gain, rec)
                    if best is None:
                        continue
                    weighted = p * best[0]
                    if weighted > OH_OFFER_MARGIN:
                        out.append((weighted, {'type': 'offer_trade', 'recipient': best[1],
                                               'give': {r.value: k for r, k in give.items()},
                                               'receive': {get.value: 1}}))
        finally:
            self._scoring = False
        out.sort(key=lambda t: -t[0])
        return out

    @staticmethod
    def _gives(hand):
        gives = []
        for r in RESOURCES:
            if hand[r] >= 1:
                gives.append({r: 1})
            if hand[r] >= 2:
                gives.append({r: 2})
        for i, a in enumerate(RESOURCES):
            for b in RESOURCES[i + 1:]:
                if hand[a] >= 1 and hand[b] >= 1:
                    gives.append({a: 1, b: 1})
        return gives

    @staticmethod
    def _shape(give):
        counts = sorted(give.values(), reverse=True)
        return '+'.join(map(str, counts)) + ':1'


class OpenHexTunedP1T12sPlanner(OpenHexTunedP1Planner):
    """``planner_pv2_tiles_va_p1_oh_et_t12s`` (served since release row 12): ``OpenHexTunedP1Planner`` whose
    actions-phase value net is the released t12s export instead of T9."""

    ARM = 't12s'

    def admission_identity(self):
        ident = super().admission_identity()
        ident.update(value_arm=self.ARM, value_npz_sha256=self.net.meta['npz_sha256'])
        return ident
