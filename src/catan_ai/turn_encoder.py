"""Incremental root-prefix encoder for own-turn afterstate search (Shengji HistoryPrefix analog).

During own-turn search (``pv_search``, ``exact_search``), all candidate afterstates share
the same turn root: tile terrains/numbers/robber, board ports, turn number, and all three
opponents' settlements, cities, roads, hands, incomes, knights, and development cards are
unchanged. Only the acting seat's buildings, roads, hand, development cards, longest-road
holder, and (if a new own settlement sits on an opponent's road or adjacent to an
opponent's road endpoint) affected opponents' longest-road length / open-settlement count
can change.

``TurnRootEncoder(root_world, seat)`` computes the full 1,324-float root vector and static
board/opponent tables once per decision, then patches only the delta per afterstate —
bitwise identical to ``encoding.encode_world(after_world, seat)``.
"""
from __future__ import annotations

from .encoding import (
    CARDS,
    RESOURCES,
    _CARD_INDEX,
    _G0_OWN_CARDS,
    _P0_OWN_DEV_COUNT,
    _pips,
    encode_world,
)
from .engine import Resource, longest_road

_R_BRICK = Resource.BRICK
_R_LUMBER = Resource.LUMBER
_R_WOOL = Resource.WOOL
_R_GRAIN = Resource.GRAIN
_R_ORE = Resource.ORE
_RES_INDEX = {r: i for i, r in enumerate(RESOURCES)}
_BIT = tuple(int(1) << i for i in range(128))

_OFF_VERTS = 19 * 8
_OFF_EDGES = _OFF_VERTS + 54 * 14
_OFF_PLAYERS = _OFF_EDGES + 72 * 4
_BOARD_TABLES_CACHE: dict[int, tuple] = {}


def _board_tables(board):
    key = id(board)
    hit = _BOARD_TABLES_CACHE.get(key)
    if hit is not None and hit[0] is board:
        return hit[1]
    n_verts = len(board.vertices)
    vertex_tiles: list[list[tuple[int, int, int]]] = [[] for _ in range(n_verts)]
    for i, tile in enumerate(board.tiles):
        if tile.number is not None and isinstance(tile.resource, Resource):
            ri = _RES_INDEX[tile.resource]
            pips = _pips(tile.number)
            for v in tile.vertices:
                vertex_tiles[v].append((i, ri, pips))
    edge_idx = {}
    for i, edge in enumerate(board.edges):
        e = edge if edge[0] <= edge[1] else (edge[1], edge[0])
        edge_idx[e] = i
    port_masks = {None: 0, _R_BRICK: 0, _R_LUMBER: 0, _R_WOOL: 0, _R_GRAIN: 0, _R_ORE: 0}
    for verts, kind in board.ports:
        m = 0
        for v in verts:
            m |= _BIT[v]
        port_masks[kind] = port_masks.get(kind, 0) | m
    adj_mask = []
    for v, nbrs in enumerate(board.neighbors):
        m = _BIT[v]
        for n in nbrs:
            m |= _BIT[n]
        adj_mask.append(m)
    tables = (
        tuple(tuple(vt) for vt in vertex_tiles),
        edge_idx,
        port_masks,
        tuple(adj_mask),
    )
    if len(_BOARD_TABLES_CACHE) > 256:
        _BOARD_TABLES_CACHE.clear()
    _BOARD_TABLES_CACHE[key] = (board, tables)
    return tables


class TurnRootEncoder:
    """Bitwise-exact incremental encoder anchored at one own-turn root world."""

    __slots__ = (
        'board',
        'seat',
        'robber_tile',
        'base',
        '_vertex_tiles',
        '_edge_idx',
        '_port_masks',
        '_adj_mask',
        '_root_setts',
        '_root_cits',
        '_root_roads',
        '_root_forbidden_mask',
        '_opp_occ_sets',
        '_opp_road_vert_masks',
        '_opp_order',
        '_opp_hands',
        '_all_opp_occ',
    )

    def __init__(self, root_world, seat: int):
        self.board = root_world.board
        self.seat = seat
        self.robber_tile = root_world.robber_tile
        self.base = encode_world(root_world, seat)
        vt, eidx, pmasks, amask = _board_tables(self.board)
        self._vertex_tiles = vt
        self._edge_idx = eidx
        self._port_masks = pmasks
        self._adj_mask = amask

        me = root_world.players[seat]
        self._root_setts = frozenset(me.settlements)
        self._root_cits = frozenset(me.cities)
        self._root_roads = frozenset(me.roads)

        forbidden = 0
        opp_occ_sets: dict[int, set[int]] = {}
        opp_road_vert_masks: dict[int, int] = {}
        opp_order: list[tuple[int, int]] = []
        all_opp_occ: set[int] = set()
        for k in range(4):
            s = (seat + k) & 3
            p = root_world.players[s]
            for v in p.settlements:
                forbidden |= amask[v]
            for v in p.cities:
                forbidden |= amask[v]
            if k > 0:
                occ_s = set(p.settlements) | set(p.cities)
                opp_occ_sets[s] = occ_s
                all_opp_occ |= occ_s
                rv = 0
                for u, v in p.roads:
                    rv |= _BIT[u] | _BIT[v]
                opp_road_vert_masks[s] = rv
                opp_order.append((k, s))

        self._root_forbidden_mask = forbidden
        self._opp_occ_sets = opp_occ_sets
        self._opp_road_vert_masks = opp_road_vert_masks
        self._opp_order = tuple(opp_order)
        self._all_opp_occ = all_opp_occ
        # Snapshot opponent hands in seat order 0..3 (for exact sum() parity on bank supply).
        self._opp_hands = tuple(dict(root_world.players[s].resources) for s in range(4))

    def encode_afterstate(self, world) -> list[float]:
        """Return an encoding bitwise identical to ``encode_world(world, self.seat)``."""
        seat = self.seat
        if world.board is not self.board or world.robber_tile != self.robber_tile:
            return encode_world(world, seat)
        for _, s in self._opp_order:
            if world.players[s].resources != self._opp_hands[s]:
                return encode_world(world, seat)
        x = self.base.copy()
        me = world.players[seat]
        sett = me.settlements
        cits = me.cities
        roads = me.roads

        added_setts = sett - self._root_setts
        added_cits = cits - self._root_cits
        added_roads = roads - self._root_roads

        # Patch vertex flags for own seat (relative seat 0 -> offsets +0 for settlement, +1 for city).
        new_sett_mask = 0
        new_forbidden = self._root_forbidden_mask
        amask = self._adj_mask
        if added_setts:
            for v in added_setts:
                x[_OFF_VERTS + v * 14] = 1.0
                new_sett_mask |= _BIT[v]
                new_forbidden |= amask[v]
        if added_cits:
            for v in added_cits:
                # Upgraded from settlement -> clear settlement bit, set city bit.
                x[_OFF_VERTS + v * 14] = 0.0
                x[_OFF_VERTS + v * 14 + 1] = 1.0
                new_forbidden |= amask[v]

        # Patch edge flags for own seat (relative seat 0 -> offset +0).
        if added_roads:
            eidx = self._edge_idx
            for edge in added_roads:
                e = edge if edge[0] <= edge[1] else (edge[1], edge[0])
                x[_OFF_EDGES + eidx[e] * 4] = 1.0

        # Own player block (k = 0 -> offset _OFF_PLAYERS).
        hand = me.resources
        hb = hand[_R_BRICK]
        hl = hand[_R_LUMBER]
        hw = hand[_R_WOOL]
        hg = hand[_R_GRAIN]
        ho = hand[_R_ORE]

        # Recompute own income, port rates, longest road, and open sites.
        vt = self._vertex_tiles
        robber = self.robber_tile
        inc0 = inc1 = inc2 = inc3 = inc4 = 0.0
        bmask = 0
        for v in sett:
            bmask |= _BIT[v]
            for ti, ri, pips in vt[v]:
                if ti != robber:
                    if ri == 0:
                        inc0 += pips
                    elif ri == 1:
                        inc1 += pips
                    elif ri == 2:
                        inc2 += pips
                    elif ri == 3:
                        inc3 += pips
                    else:
                        inc4 += pips
        for v in cits:
            bmask |= _BIT[v]
            for ti, ri, pips in vt[v]:
                if ti != robber:
                    p2 = pips + pips
                    if ri == 0:
                        inc0 += p2
                    elif ri == 1:
                        inc1 += p2
                    elif ri == 2:
                        inc2 += p2
                    elif ri == 3:
                        inc3 += p2
                    else:
                        inc4 += p2

        n_roads = len(roads)
        if added_roads:
            lr_feat = n_roads / 15 if n_roads <= 1 else longest_road(roads, self._all_opp_occ) / 15
        else:
            lr_feat = self.base[_OFF_PLAYERS + 4]

        pm = self._port_masks
        gen = 3 if (bmask & pm[None]) else 4
        rb_rate = 2 if (bmask & pm[_R_BRICK]) else gen
        rl_rate = 2 if (bmask & pm[_R_LUMBER]) else gen
        rw_rate = 2 if (bmask & pm[_R_WOOL]) else gen
        rg_rate = 2 if (bmask & pm[_R_GRAIN]) else gen
        ro_rate = 2 if (bmask & pm[_R_ORE]) else gen

        if len(sett) >= 5 or not roads:
            open_sites = 0
        else:
            rv = 0
            for u, v in roads:
                rv |= _BIT[u] | _BIT[v]
            open_sites = (rv & ~new_forbidden).bit_count()

        lr_holder = world.longest_road_holder
        la_holder = world.largest_army_holder
        pb = _OFF_PLAYERS
        x[pb] = me.public_points / 10
        x[pb + 1] = len(sett) / 5
        x[pb + 2] = len(cits) / 4
        x[pb + 3] = n_roads / 15
        x[pb + 4] = lr_feat
        x[pb + 5] = 1.0 if lr_holder == seat else 0.0
        x[pb + 6] = 1.0 if la_holder == seat else 0.0
        x[pb + 7] = me.knights / 14
        x[pb + 8] = len(me.development) / 25
        x[pb + 9] = (hb + hl + hw + hg + ho) / 19
        x[pb + 10] = hb / 19
        x[pb + 11] = hl / 19
        x[pb + 12] = hw / 19
        x[pb + 13] = hg / 19
        x[pb + 14] = ho / 19
        x[pb + 15] = inc0 / 30
        x[pb + 16] = inc1 / 30
        x[pb + 17] = inc2 / 30
        x[pb + 18] = inc3 / 30
        x[pb + 19] = inc4 / 30
        x[pb + 20] = 1.0 if (rb_rate == 3 or rl_rate == 3 or rw_rate == 3 or rg_rate == 3 or ro_rate == 3) else 0.0
        x[pb + 21] = 1.0 if rb_rate == 2 else 0.0
        x[pb + 22] = 1.0 if rl_rate == 2 else 0.0
        x[pb + 23] = 1.0 if rw_rate == 2 else 0.0
        x[pb + 24] = 1.0 if rg_rate == 2 else 0.0
        x[pb + 25] = 1.0 if ro_rate == 2 else 0.0
        x[pb + 26] = open_sites / 10

        # Patch opponent award flags (if longest_road_holder/largest_army_holder changed) and
        # only recompute opponent longest_road / open_sites if an own settlement touched them.
        own_occ = None
        for k, s in self._opp_order:
            opb = _OFF_PLAYERS + k * 27
            op = world.players[s]
            x[opb] = op.public_points / 10
            x[opb + 5] = 1.0 if lr_holder == s else 0.0
            x[opb + 6] = 1.0 if la_holder == s else 0.0
            if added_setts:
                opp_rv = self._opp_road_vert_masks[s]
                if opp_rv:
                    if new_sett_mask & opp_rv:
                        if own_occ is None:
                            own_occ = set(sett) | set(cits)
                        blocked = (self._all_opp_occ - self._opp_occ_sets[s]) | own_occ
                        x[opb + 4] = longest_road(op.roads, blocked) / 15
                    if len(op.settlements) < 5:
                        x[opb + 26] = (opp_rv & ~new_forbidden).bit_count() / 10

        # Global block: own dev cards, own trade rates, bank supply.
        gb = _G0_OWN_CARDS
        c0 = c1 = c2 = c3 = c4 = 0
        for card, _ in me.development:
            idx = _CARD_INDEX[card]
            if idx == 0:
                c0 += 1
            elif idx == 1:
                c1 += 1
            elif idx == 2:
                c2 += 1
            elif idx == 3:
                c3 += 1
            else:
                c4 += 1
        x[gb] = c0
        x[gb + 1] = c1
        x[gb + 2] = c2
        x[gb + 3] = c3
        x[gb + 4] = c4
        x[gb + 5] = rb_rate / 4
        x[gb + 6] = rl_rate / 4
        x[gb + 7] = rw_rate / 4
        x[gb + 8] = rg_rate / 4
        x[gb + 9] = ro_rate / 4
        # Exact sum() order over seats 0..3 matching encode_world.
        hands = tuple(hand if s == seat else self._opp_hands[s] for s in range(4))
        h0, h1, h2, h3 = hands
        est0 = sum((h0[_R_BRICK], h1[_R_BRICK], h2[_R_BRICK], h3[_R_BRICK]))
        est1 = sum((h0[_R_LUMBER], h1[_R_LUMBER], h2[_R_LUMBER], h3[_R_LUMBER]))
        est2 = sum((h0[_R_WOOL], h1[_R_WOOL], h2[_R_WOOL], h3[_R_WOOL]))
        est3 = sum((h0[_R_GRAIN], h1[_R_GRAIN], h2[_R_GRAIN], h3[_R_GRAIN]))
        est4 = sum((h0[_R_ORE], h1[_R_ORE], h2[_R_ORE], h3[_R_ORE]))
        x[gb + 15] = (19 - est0) / 19 if est0 < 19 else 0.0
        x[gb + 16] = (19 - est1) / 19 if est1 < 19 else 0.0
        x[gb + 17] = (19 - est2) / 19 if est2 < 19 else 0.0
        x[gb + 18] = (19 - est3) / 19 if est3 < 19 else 0.0
        x[gb + 19] = (19 - est4) / 19 if est4 < 19 else 0.0
        return x

    def encode_purchase_variants(self, world, cards=CARDS) -> list[list[float]]:
        """Exact equivalent of ``encode_world_purchase_variants(world, self.seat, cards)``."""
        base = self.encode_afterstate(world)
        new_dev_count = (len(world.players[self.seat].development) + 1) / 25
        out = []
        for card in cards:
            row = base.copy()
            row[_P0_OWN_DEV_COUNT] = new_dev_count
            row[_G0_OWN_CARDS + _CARD_INDEX[card]] += 1
            out.append(row)
        return out
