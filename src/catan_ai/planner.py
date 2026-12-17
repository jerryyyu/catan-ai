"""Bounded public-information turn search with an economic leaf evaluation."""
import math

from .bots import HeuristicBot
from .engine import Resource
from .numeric import csum
from .tactical import public_projection


_RESOURCES = tuple(Resource)
_R_BRICK = Resource.BRICK
_R_LUMBER = Resource.LUMBER
_R_WOOL = Resource.WOOL
_R_GRAIN = Resource.GRAIN
_R_ORE = Resource.ORE
WEIGHTS = {_R_BRICK: 1.0, _R_LUMBER: 1.0, _R_WOOL: .8,
           _R_GRAIN: 1.3, _R_ORE: 1.5}
_BIT = tuple(int(1) << i for i in range(128))
_BOARD_INFO_CACHE: dict[int, tuple] = {}


def _board_planner_info(board):
    """Per-board static geometry, vertex production, income, and port bitmasks (immutable per board)."""
    key = id(board)
    hit = _BOARD_INFO_CACHE.get(key)
    if hit is not None and hit[0] is board:
        return hit[1]
    n_verts = len(board.vertices)
    vprod = [0.0] * n_verts
    v_res_pips: list[list[tuple[Resource, int]]] = [[] for _ in range(n_verts)]
    for tile in board.tiles:
        if tile.number is not None:
            pips = 6 - abs(7 - tile.number)
            val = pips * WEIGHTS[tile.resource]
            for v in tile.vertices:
                vprod[v] += val
                v_res_pips[v].append((tile.resource, pips))
    edge_index = {edge: idx for idx, edge in enumerate(board.edges)}
    adj = []
    adj_mask = [0] * n_verts
    for v, nbrs in enumerate(board.neighbors):
        row = []
        m = _BIT[v]
        for n in nbrs:
            m |= _BIT[n]
            e = (v, n) if v < n else (n, v)
            row.append((n, _BIT[edge_index[e]]))
        adj.append(tuple(row))
        adj_mask[v] = m
    port_masks = {None: 0, _R_BRICK: 0, _R_LUMBER: 0, _R_WOOL: 0, _R_GRAIN: 0, _R_ORE: 0}
    for verts, kind in board.ports:
        m = 0
        for v in verts:
            m |= _BIT[v]
        port_masks[kind] = port_masks.get(kind, 0) | m
    info = (
        tuple(vprod),
        tuple(adj),
        tuple(adj_mask),
        edge_index,
        tuple(tuple(r) for r in v_res_pips),
        port_masks,
    )
    if len(_BOARD_INFO_CACHE) > 256:
        _BOARD_INFO_CACHE.clear()
    _BOARD_INFO_CACHE[key] = (board, info)
    return info


def _action_key(action):
    kind = action['type']
    if kind == 'build_road':
        e = action['edge']
        return (kind, e[0], e[1])
    if kind in ('build_settlement', 'build_city'):
        return (kind, action['vertex'])
    if kind == 'bank_trade':
        return (kind, action['give'], action['receive'])
    if kind == 'play_development':
        res = action.get('resources')
        return (kind, action['card'], action.get('resource'), tuple(res) if res is not None else None)
    return (kind,)


class EconomicPlanner(HeuristicBot):
    purchase_value = 5.5
    buy_after_root = False

    def _income_cached(self, game, seat):
        player = game.players[seat]
        s_mask = 0
        for v in player.settlements:
            s_mask |= _BIT[v]
        c_mask = 0
        for v in player.cities:
            c_mask |= _BIT[v]
        key = (id(game.board), s_mask, c_mask)
        memo = self.__dict__.setdefault('_income_memo', {})
        hit = memo.get(key)
        if hit is not None and hit[0] is game.board:
            return hit[1]
        v_res_pips = _board_planner_info(game.board)[4]
        income = {_R_BRICK: 0.0, _R_LUMBER: 0.0, _R_WOOL: 0.0, _R_GRAIN: 0.0, _R_ORE: 0.0}
        for v in player.settlements:
            for r, pips in v_res_pips[v]:
                income[r] += pips
        for v in player.cities:
            for r, pips in v_res_pips[v]:
                income[r] += 2 * pips
        if len(memo) > 20000:
            memo.clear()
        memo[key] = (game.board, income)
        return income

    def _income(self, game, seat):
        return dict(self._income_cached(game, seat))

    def __getstate__(self):
        # The geometry memo is a derived cache: copies and pickles start without it.
        state = dict(self.__dict__)
        state.pop('_geometry_memo', None)
        state.pop('_income_memo', None)
        state.pop('_vertex_prod_memo', None)
        return state

    def _vertex_prod(self, board):
        return _board_planner_info(board)[0]

    def _geometry(self, game, seat):
        # Performance only: a pure function of the board and every player's buildings
        # and roads, memoized per planner (bounded); search nodes that differ only in
        # cards reuse it.
        board = game.board
        info = _board_planner_info(board)
        edge_index = info[3]
        occ_mask = 0
        own_occ = 0
        own_roads = 0
        enemy_roads = 0
        for s, p in enumerate(game.players):
            pm = 0
            for v in p.settlements:
                pm |= _BIT[v]
            for v in p.cities:
                pm |= _BIT[v]
            occ_mask |= pm
            if s == seat:
                own_occ = pm
                for e in p.roads:
                    own_roads |= _BIT[edge_index[e]]
            else:
                for e in p.roads:
                    enemy_roads |= _BIT[edge_index[e]]
        key = (id(board), seat, occ_mask, own_occ, own_roads, enemy_roads)
        memo = self.__dict__.setdefault('_geometry_memo', {})
        hit = memo.get(key)
        if hit is not None and hit[0] is board:  # guard against a reused id
            return hit[1]
        if len(memo) > 20000:
            memo.clear()
        value = self._geometry_bitmask(info, game.players[seat], occ_mask, own_occ, own_roads, enemy_roads)
        memo[key] = (board, value)
        return value

    @staticmethod
    def _geometry_bitmask(info, player, occ_mask, own_occ, own_roads, enemy_roads):
        """Exact 0-1 BFS equivalent of ``_geometry_uncached`` over bitmasks (max distance 3)."""
        vprod, adj, adj_mask = info[0], info[1], info[2]
        enemy_occ = occ_mask & ~own_occ
        n_verts = len(vprod)
        dist = [4] * n_verts
        b0: list[int] = []
        starts_mask = own_occ
        for a, b in player.roads:
            if not (enemy_occ & _BIT[a]):
                starts_mask |= _BIT[a]
            if not (enemy_occ & _BIT[b]):
                starts_mask |= _BIT[b]
        m = starts_mask
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            dist[v] = 0
            b0.append(v)
            m ^= lsb
        buckets: list[list[int]] = [b0, [], [], []]
        reached: list[int] = []
        for cost in range(4):
            q = buckets[cost]
            idx = 0
            while idx < len(q):
                v = q[idx]
                idx += 1
                if dist[v] != cost:
                    continue
                reached.append(v)
                if cost >= 3 or (enemy_occ & _BIT[v]):
                    continue
                for nbr, ebit in adj[v]:
                    if enemy_roads & ebit:
                        continue
                    cand = cost if (own_roads & ebit) else cost + 1
                    if cand < dist[nbr]:
                        dist[nbr] = cand
                        buckets[cand].append(nbr)
        top0 = top1 = top2 = -1.0
        for v in reached:
            if occ_mask & adj_mask[v]:
                continue
            val = (5 + .3 * vprod[v]) / (1 + dist[v])
            if val >= top0:
                top2, top1, top0 = top1, top0, val
            elif val >= top1:
                top2, top1 = top1, val
            elif val > top2:
                top2 = val
        if top0 < 0.0:
            return 0
        if top1 < 0.0:
            return csum((top0 * 1,))
        if top2 < 0.0:
            return csum((top0 * 1, top1 * .4))
        # builtin sum() is compensated since Python 3.12; an unrolled ``+`` chain drifts in the
        # last bit and flipped a T9 discard (seed 2690003, decision 203).
        return csum((top0 * 1, top1 * .4, top2 * .15))

    def _geometry_uncached(self, game, seat):
        board = game.board
        info = _board_planner_info(board)
        edge_index = info[3]
        occ_mask = 0
        own_occ = 0
        own_roads = 0
        enemy_roads = 0
        for s, p in enumerate(game.players):
            pm = 0
            for v in p.settlements:
                pm |= _BIT[v]
            for v in p.cities:
                pm |= _BIT[v]
            occ_mask |= pm
            if s == seat:
                own_occ = pm
                for e in p.roads:
                    own_roads |= _BIT[edge_index[e]]
            else:
                for e in p.roads:
                    enemy_roads |= _BIT[edge_index[e]]
        return self._geometry_bitmask(info, game.players[seat], occ_mask, own_occ, own_roads, enemy_roads)

    def _value(self, game, seat):
        player = game.players[seat]
        if player.points >= 10:
            return 100000.0
        income = self._income(game, seat)
        production = sum(WEIGHTS[r] * (n + 2 * math.sqrt(n)) for r, n in income.items())
        hand = sum(WEIGHTS[r] * (1.6 * min(n, 3) + .45 * max(n - 3, 0))
                   for r, n in player.resources.items())
        discard = .5 * max(sum(player.resources.values()) - 7, 0)
        ports = sum((income[r] - 5) * (4 / game.trade_rate(seat, r) - 1) for r in _RESOURCES if income[r] > 5)
        development = sum(6 if card == 'victory_point' else 3 for card, _ in player.development)
        return (12 * player.points + .55 * production + hand - discard
                + self._geometry(game, seat) + .5 * ports + development)

    def _fallback(self, view, seat):
        """Inherited fixed rules for every decision the turn search does not make."""
        return super().choose(view, seat)

    def _leaf(self, game, seat):
        """The turn search's leaf score; the fitted own-position value by default."""
        return self._value(game, seat)

    def choose(self, view, seat):
        self._served_tree = None
        legal = view.legal_actions(seat)
        root = public_projection(view)
        if self.buy_after_root and sum(e['action']['type'] == 'buy_development'
                                       for e in view.events) < 25:
            # Purchases are terminal pay-only leaves; no placeholder card is drawn.
            root.deck = ['unknown']
        if view.phase == 'setup_settlement':
            def placement(action):
                child = root.clone(copy_seats=(seat,))
                child.players[seat].settlements.add(action['vertex'])
                return self._value(child, seat)
            return max(legal, key=placement)
        if view.phase not in {'actions', 'free_roads'}:
            return self._fallback(view, seat)
        base = self._leaf(root, seat)
        best_action = next((a for a in legal if a['type'] == 'end_turn'), None)
        best_score = base if best_action else -math.inf
        frontier = [(root, None, legal, [])]
        best_by_first = {}  # the best sequence per first move, as pv_search.served_sequences keeps it
        nodes = 0
        for depth in range(3):
            successors = []
            for game, first, actions, path in frontier:
                for action in actions:
                    kind = action['type']
                    build = kind in {'build_city', 'build_settlement', 'build_road'}
                    acquire = kind == 'bank_trade' or kind == 'play_development' and action['card'] in {'year_of_plenty', 'road_building'}
                    buy = kind == 'buy_development'
                    if not (build or buy and (depth == 0 or self.buy_after_root)
                            or depth == 0 and acquire):
                        continue
                    if nodes >= 128:
                        break
                    nodes += 1
                    child = game.clone(copy_seats=(seat,)) if buy else game.clone()
                    if buy:
                        child.players[seat].pay('development')
                    else:
                        child.apply_trusted(seat, action)  # action is from this state's legal set
                    score = self._leaf(child, seat) + (self.purchase_value if buy else 0) - .01 * (depth + 1)
                    first_action = first or action
                    if score > best_score:
                        best_action, best_score = first_action, score
                    seq = path + [action]
                    key = _action_key(seq[0])
                    if key not in best_by_first or score > best_by_first[key][0]:
                        best_by_first[key] = (score, seq)
                    if not buy and child.winner is None:
                        successors.append((score, child, first_action, seq))
            successors.sort(key=lambda row: row[0], reverse=True)
            frontier = [(game, first, game.legal_actions(seat), seq) for _, game, first, seq in successors[:8]]
        # The same tree pv_search.served_sequences would grow from this view (same root, cap, order and
        # tie-breaking); it reuses it instead of searching again (perf report item 4).
        self._served_tree = (id(view), seat, best_by_first)
        if best_action is not None and best_action['type'] != 'end_turn':
            return best_action
        # Special development effects and bilateral negotiation retain the
        # baseline's legal handling until their economic model is measured.
        if any(a['type'] == 'play_development' for a in legal):
            return self._fallback(view, seat)
        return best_action or self._fallback(view, seat)


class DevelopmentPlanner(EconomicPlanner):
    # The DEV arm tests whether charging the full hand cost while giving little
    # credit for army progress suppresses useful development-card purchases.
    purchase_value = 8.0


class CoveragePlanner(DevelopmentPlanner):
    def choose(self, view, seat):
        if view.phase != 'setup_settlement':
            return super().choose(view, seat)
        root = public_projection(view)
        def opening(action):
            child = root.clone(copy_seats=(seat,))
            child.players[seat].settlements.add(action['vertex'])
            income = self._income(child, seat)
            return (sum(income.values()) + 4 * sum(value > 0 for value in income.values()),
                    self._geometry(child, seat))
        return max(view.actions, key=opening)


class ProductionRobberPlanner(DevelopmentPlanner):
    @staticmethod
    def _robber_score(view, seat, tile_index):
        tile = view.board.tiles[tile_index]
        pips = 0 if tile.number is None else 6 - abs(7 - tile.number)
        score = 0.0
        for owner, player in enumerate(view.players):
            buildings = sum((v in player.settlements) + 2 * (v in player.cities) for v in tile.vertices)
            weight = -2.0 if owner == seat else .5 + .1 * player.public_points
            score += pips * buildings * weight
        return score


class DevelopmentSequencePlanner(ProductionRobberPlanner):
    buy_after_root = True
    needs_history = True


class OfferPlanner(ProductionRobberPlanner):
    """ProductionRobberPlanner plus one economically-priced player offer per turn.

    Board row 6, first test. When the turn search finds nothing better than
    ending the turn, try every one-for-one exchange the hand allows, value the
    hypothetical accepted state with the same economic leaf, and send the best
    offer if it improves on the current position by more than ``offer_margin``.
    The recipient is the opponent with the fewest public points, so an accepted
    trade helps the trailing player rather than the leader. Acceptance is the
    partner's choice; a rejected offer costs nothing but the one offer per turn.
    Only the public projection and the planner's own hand are used.
    """

    offer_margin = .25

    def choose(self, view, seat):
        action = super().choose(view, seat)
        if (action.get('type') != 'end_turn' or view.phase != 'actions'
                or self.last_offer_turn == view.turn):
            return action
        offer = self._best_offer(view, seat)
        if offer is None:
            return action
        self.last_offer_turn = view.turn
        return offer

    def _best_offer(self, view, seat):
        root = public_projection(view)
        hand = root.players[seat].resources
        base = self._value(root, seat)
        best, best_gain = None, self.offer_margin
        for give in Resource:
            if hand[give] < 1:
                continue
            for receive in Resource:
                if receive == give:
                    continue
                child = root.clone(copy_seats=(seat,))
                child.players[seat].resources[give] -= 1
                child.players[seat].resources[receive] += 1
                gain = self._value(child, seat) - base
                if gain > best_gain:
                    best, best_gain = (give, receive), gain
        if best is None:
            return None
        others = [p for p in view.players if p.seat != seat] if hasattr(view.players[0], 'seat') else None
        if others is None:
            points = [(view.players[s].public_points, s) for s in range(4) if s != seat]
        else:
            points = [(p.public_points, p.seat) for p in others]
        lowest = min(points)[0]
        recipient = self.rng.choice([s for score, s in points if score == lowest])
        return {'type': 'offer_trade', 'recipient': recipient,
                'give': {best[0].value: 1}, 'receive': {best[1].value: 1}}
