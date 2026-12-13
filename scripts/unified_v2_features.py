"""Typed graph features, factorized history, and 12-fold board symmetries for Unified v2.

Torch-free so pure-Python and CI environments without PyTorch can validate feature parity,
hidden-information boundaries, and board symmetry equivariance directly.
"""
from __future__ import annotations

import math

import numpy as np

from catan_ai.engine import RESOURCES, Resource, longest_road
from catan_ai.numeric import csum
from catan_ai.unified_graph_features import (
    CARDS,
    EDGE_START,
    EDGES,
    GLOBAL,
    HEXES,
    PHASES,
    PLAYER_START,
    PLAYERS,
    RESOURCE_ID,
    VERTEX_START,
    VERTICES,
)

# Number one-hot buckets (excluding desert/7): 2,3,4,5,6,8,9,10,11,12.
ROLL_NUMBERS = (2, 3, 4, 5, 6, 8, 9, 10, 11, 12)
_ROLL_IDX = {n: i for i, n in enumerate(ROLL_NUMBERS)}
_RES_LIST = tuple(RESOURCES)
_RES_IDX = {r: i for i, r in enumerate(_RES_LIST)}
_RES_STR_IDX = {r.value: i for i, r in enumerate(_RES_LIST)}
_PORTS = (None,) + _RES_LIST
_PORT_IDX = {p: i for i, p in enumerate(_PORTS)}
_SETUP_PHASES = frozenset({'setup_settlement', 'setup_road'})

# Separate per-node-type dimensions eliminate cross-type feature aliasing.
HEX_DIM = 18       # terrain(6) + pips/5(1) + roll_onehot(10) + robber(1)
VERTEX_DIM = 16    # owner(4) + is_sett(1) + is_city(1) + port(6) + open_for_seat(4)
EDGE_DIM = 4       # road_owner(4)
PLAYER_DIM = 46    # offset(4) + counts/awards(10) + inc(5) + blocked(5) + ports(6) + open(1) + hand(5) + dev(5) + playable_dev(5)
GLOBAL_DIM = 43    # phase(10) + turn/roll/setup/dev/free/offer/disc(7) + rates(5) + offer_give/recv/own(11) + bank(5) + seat(4) + actor_total_vp(1)

HISTORY_V2_LEN = 48
HISTORY_V2_FIELDS = 5  # (rel_seat, kind_id, node_id, res_id, aux_id)

HISTORY_KINDS = (
    'pad', 'roll', 'end_turn', 'build_settlement', 'build_city', 'build_road',
    'buy_development', 'play_development', 'bank_trade', 'discard',
    'move_robber', 'steal', 'offer_trade', 'accept_trade', 'reject_trade',
    'settle', 'other',
)
_HIST_KIND_ID = {k: i for i, k in enumerate(HISTORY_KINDS)}
_CARD_ID = {c: i + 1 for i, c in enumerate(CARDS)}
_PHASE_IDX = {p: i for i, p in enumerate(PHASES)}
_BIT = tuple(1 << i for i in range(128))
_BOARD_META_CACHE: dict[int, tuple] = {}
_UNSET = object()


def _validate_seat_opt(value, name: str, *, allow_none: bool) -> int | None:
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not (0 <= value < PLAYERS):
        raise ValueError(f'{name} must be an integer seat in 0..{PLAYERS - 1}' + (' or None' if allow_none else ''))
    return value


def _pips(number: int | None) -> int:
    return 0 if not number else max(0, 6 - abs(7 - int(number)))


def _board_meta(board):
    key = id(board)
    hit = _BOARD_META_CACHE.get(key)
    if hit is not None and hit[0] is board:
        return hit
    vertex_tiles: list[list[tuple[int, int, int]]] = [[] for _ in range(VERTICES)]
    hex_static = np.zeros((HEXES, HEX_DIM), dtype=np.float32)
    for i, tile in enumerate(board.tiles):
        r_idx = RESOURCE_ID.get(tile.resource, 0)
        hex_static[i, r_idx] = 1.0
        pips = _pips(tile.number)
        hex_static[i, 6] = pips / 5.0
        if tile.number in _ROLL_IDX:
            hex_static[i, 7 + _ROLL_IDX[tile.number]] = 1.0
        if tile.number and isinstance(tile.resource, Resource):
            ri = _RES_IDX[tile.resource]
            for v in tile.vertices:
                vertex_tiles[v].append((i, ri, pips))

    vertex_static = np.zeros((VERTICES, VERTEX_DIM), dtype=np.float32)
    port_masks = {p: 0 for p in _PORTS}
    for verts, kind in board.ports:
        p_idx = _PORT_IDX.get(kind, 0)
        mask = 0
        for v in verts:
            vertex_static[v, 6 + p_idx] = 1.0
            mask |= _BIT[v]
        port_masks[kind] = port_masks.get(kind, 0) | mask

    edge_idx = {}
    for i, edge in enumerate(board.edges):
        e = edge if edge[0] <= edge[1] else (edge[1], edge[0])
        edge_idx[e] = i

    adj_mask = []
    for v, nbrs in enumerate(board.neighbors):
        m = _BIT[v]
        for n in nbrs:
            m |= _BIT[n]
        adj_mask.append(m)

    if len(_BOARD_META_CACHE) > 256:
        _BOARD_META_CACHE.clear()
    entry = (
        board,
        hex_static,
        vertex_static,
        tuple(tuple(vt) for vt in vertex_tiles),
        edge_idx,
        port_masks,
        tuple(adj_mask),
    )
    _BOARD_META_CACHE[key] = entry
    return entry


def graph_features_v2(view, *, opp_hands=None, cache_compatible: bool = False) -> dict[str, np.ndarray]:
    """Build typed, leak-free v2 graph features from a player's ``Observation``.

    Private opponent hands are never read from ``view``. Optional ``opp_hands`` must come
    strictly from public card-counting estimates (``dict[Resource, float]`` per seat).
    Post-setup ``setup_index`` is canonicalized to ``0.0`` across native and OpenHex views.

    When ``cache_compatible=True``, the fields absent from ``joint-cache-v1`` tensors
    (absolute seat ``global[38:42]``, opponent LR/LA holders ``player[1:, 9:11]``, and
    playable-this-turn dev cards ``player[0, 41:45]``) are zeroed so live inference matches
    ``upgrade_cached_graph_v2(..., cache_compatible=True)`` bit-for-bit.
    """
    if cache_compatible and opp_hands is not None:
        raise ValueError('opp_hands cannot be combined with cache_compatible=True')
    _, hex_static, vertex_static, vertex_tiles, edge_idx, port_masks, adj_mask = _board_meta(view.board)
    hex_f = hex_static.copy()
    hex_f[view.robber_tile, 17] = 1.0

    vert_f = vertex_static.copy()
    edge_f = np.zeros((EDGES, EDGE_DIM), dtype=np.float32)
    player_f = np.zeros((PLAYERS, PLAYER_DIM), dtype=np.float32)
    global_f = np.zeros((GLOBAL_DIM,), dtype=np.float32)

    seat = view.seat
    forbidden_mask = 0
    occ_by_seat = [set(), set(), set(), set()]
    for offset in range(PLAYERS):
        s = (seat + offset) % PLAYERS
        p = view.players[s]
        occ_s = occ_by_seat[s]
        for v in p.settlements:
            vert_f[v, offset] = 1.0
            vert_f[v, 4] = 1.0
            forbidden_mask |= adj_mask[v]
            occ_s.add(v)
        for v in p.cities:
            vert_f[v, offset] = 1.0
            vert_f[v, 5] = 1.0
            forbidden_mask |= adj_mask[v]
            occ_s.add(v)
        for edge in p.roads:
            e = edge if edge[0] <= edge[1] else (edge[1], edge[0])
            edge_f[edge_idx[e], offset] = 1.0

    all_occ = occ_by_seat[0] | occ_by_seat[1] | occ_by_seat[2] | occ_by_seat[3]
    robber = view.robber_tile
    est_totals = [0.0] * 5
    actor_hidden_vp = 0

    for offset in range(PLAYERS):
        s = (seat + offset) % PLAYERS
        p = view.players[s]
        inc = [0.0] * 5
        blk = [0.0] * 5
        bmask = 0
        for v in p.settlements:
            bmask |= _BIT[v]
            for ti, ri, pips in vertex_tiles[v]:
                if ti == robber:
                    blk[ri] += pips
                else:
                    inc[ri] += pips
        for v in p.cities:
            bmask |= _BIT[v]
            for ti, ri, pips in vertex_tiles[v]:
                if ti == robber:
                    blk[ri] += 2 * pips
                else:
                    inc[ri] += 2 * pips

        n_roads = len(p.roads)
        if n_roads <= 1:
            lr_len = n_roads
        else:
            lr_len = longest_road(p.roads if isinstance(p.roads, set) else set(p.roads), all_occ - occ_by_seat[s])

        open_mask = 0
        if len(p.settlements) < 5 and p.roads:
            rv = 0
            for u, v in p.roads:
                rv |= _BIT[u] | _BIT[v]
            open_mask = rv & ~forbidden_mask
            tmp = open_mask
            while tmp:
                lsb = tmp & -tmp
                vert_f[lsb.bit_length() - 1, 12 + offset] = 1.0
                tmp ^= lsb
        open_sites = open_mask.bit_count()

        row = player_f[offset]
        row[offset] = 1.0
        row[4] = p.public_points / 10.0
        row[5] = len(p.settlements) / 5.0
        row[6] = len(p.cities) / 4.0
        row[7] = n_roads / 15.0
        row[8] = lr_len / 15.0
        if not cache_compatible or offset == 0:
            row[9] = 1.0 if view.longest_road_holder == s else 0.0
            row[10] = 1.0 if view.largest_army_holder == s else 0.0
        row[11] = p.knights / 14.0
        row[12] = p.development_count / 25.0
        row[13] = p.resource_count / 19.0
        for ri in range(5):
            row[14 + ri] = inc[ri] / 30.0
            row[19 + ri] = blk[ri] / 30.0
        for pi, pkind in enumerate(_PORTS):
            row[24 + pi] = 1.0 if (bmask & port_masks[pkind]) else 0.0
        row[30] = open_sites / 10.0

        # Hand per resource: exact for actor, public card-counted estimate for opponents if supplied.
        if offset == 0:
            hand = p.resources or {}
            for ri, res in enumerate(_RES_LIST):
                val = float(hand.get(res, 0))
                row[31 + ri] = val / 19.0
                est_totals[ri] += val
            dev_cards = p.development or ()
            dev_turns = getattr(p, 'development_turns', None)
            for ci, card in enumerate(CARDS):
                cnt = dev_cards.count(card)
                row[36 + ci] = cnt / 5.0
                if card == 'victory_point':
                    actor_hidden_vp = cnt
            if not cache_compatible:
                playable_counts = [0, 0, 0, 0]
                if dev_turns is not None and len(dev_turns) == len(dev_cards):
                    for card, bought_turn in zip(dev_cards, dev_turns, strict=True):
                        if card != 'victory_point' and bought_turn < view.turn:
                            playable_counts[CARDS.index(card)] += 1
                else:
                    for ci, card in enumerate(CARDS[:4]):
                        playable_counts[ci] = dev_cards.count(card)
                for ci in range(4):
                    row[41 + ci] = playable_counts[ci] / 5.0
        elif opp_hands is not None:
            est = opp_hands[s]
            for ri, res in enumerate(_RES_LIST):
                val = float(est.get(res, 0.0))
                row[31 + ri] = val / 19.0
                est_totals[ri] += val
        else:
            # Uniform public fallback solely for the bank supply aggregate when no tracker is attached.
            per_res = p.resource_count / 5.0
            for ri in range(5):
                est_totals[ri] += per_res

    if view.phase == 'finished':
        global_f[9] = 1.0
    else:
        global_f[_PHASE_IDX[view.phase]] = 1.0
    global_f[10] = min(view.turn, 400) / 400.0
    global_f[11] = (view.rolled or 0) / 12.0
    # Canonicalize post-setup setup_index to 0.0 across native and OpenHex inputs.
    global_f[12] = (view.setup_index / 8.0) if view.phase in _SETUP_PHASES else 0.0
    global_f[13] = float(view.played_development)
    global_f[14] = view.free_roads / 2.0
    global_f[15] = float(view.trade_offer is not None)
    global_f[16] = sum(view.discard_remaining.values()) / 20.0
    for ri, res in enumerate(_RES_LIST):
        global_f[17 + ri] = view.rates[res] / 4.0
    if view.trade_offer is not None:
        offer = view.trade_offer
        for ri, res in enumerate(_RES_LIST):
            global_f[22 + ri] = offer['give'].get(res.value, 0) / 5.0
            global_f[27 + ri] = offer['receive'].get(res.value, 0) / 5.0
        global_f[32] = ((offer['owner'] - seat) % PLAYERS) / (PLAYERS - 1)
    for ri in range(5):
        global_f[33 + ri] = max(0.0, 19.0 - est_totals[ri]) / 19.0
    if not cache_compatible:
        global_f[38 + seat] = 1.0
    global_f[42] = (view.players[seat].public_points + actor_hidden_vp) / 10.0

    return {
        'hex': hex_f,
        'vertex': vert_f,
        'edge': edge_f,
        'player': player_f,
        'global': global_f,
    }


def upgrade_cached_graph_v2(
    graph: np.ndarray,
    board,
    *,
    cache_compatible: bool = False,
    seat: int | None = _UNSET,
    longest_road_holder: int | None = _UNSET,
    largest_army_holder: int | None = _UNSET,
    playable_dev=_UNSET,
) -> dict[str, np.ndarray]:
    """Upgrade a cached ``joint-cache-v1`` ``(150, 35)`` array into typed v2 features.

    ``joint-cache-v1`` tensors do not store absolute seat (``global[38:42]``), opponent
    Longest Road / Largest Army holders (``player[1:, 9:11]``), or same-turn development
    card playability (``player[0, 41:45]``), and v1 history tokens are irreversible hashes.
    Therefore v1 shards cannot serve full v2 without re-extraction unless callers either:

    1. Supply explicit side metadata (``seat``, ``longest_road_holder``,
       ``largest_army_holder``, and 4-element ``playable_dev`` counts), matching full
       ``graph_features_v2(view)`` bit-for-bit, or
    2. Set ``cache_compatible=True`` on both ``upgrade_cached_graph_v2`` and live
       ``graph_features_v2`` so the omitted fields are zeroed identically on both paths.

    Calling this function without ``cache_compatible=True`` or complete side metadata
    fails closed with ``ValueError``.
    """
    if graph.shape != (GLOBAL + 1, 35):
        raise ValueError(f'expected shape ({GLOBAL + 1}, 35), got {graph.shape}')
    side_args = (seat, longest_road_holder, largest_army_holder, playable_dev)
    if cache_compatible:
        if any(a is not _UNSET for a in side_args):
            raise ValueError('side metadata must not be supplied when cache_compatible=True')
        seat_val = None
        lr_holder = None
        la_holder = None
        playable_counts = None
    else:
        if any(a is _UNSET for a in side_args):
            raise ValueError(
                'joint-cache-v1 graphs omit seat, opponent awards, and playable_dev; '
                'supply seat, longest_road_holder, largest_army_holder, and playable_dev, '
                'or opt both training and live inference into cache_compatible=True'
            )
        seat_val = _validate_seat_opt(seat, 'seat', allow_none=False)
        lr_holder = _validate_seat_opt(longest_road_holder, 'longest_road_holder', allow_none=True)
        la_holder = _validate_seat_opt(largest_army_holder, 'largest_army_holder', allow_none=True)
        try:
            playable_seq = tuple(playable_dev)
        except TypeError as exc:
            raise ValueError('playable_dev must be a 4-element sequence of non-negative ints') from exc
        if len(playable_seq) != 4:
            raise ValueError(f'playable_dev must have length 4, got {len(playable_seq)}')
        playable_counts = []
        for cnt in playable_seq:
            if isinstance(cnt, bool) or not isinstance(cnt, (int, np.integer)) or int(cnt) < 0:
                raise ValueError(f'playable_dev entries must be non-negative integers, got {cnt!r}')
            playable_counts.append(int(cnt))

    _, _, _, _, edge_idx, port_masks, adj_mask = _board_meta(board)
    edges_list = board.edges

    hex_raw = graph[:HEXES]
    vert_raw = graph[VERTEX_START:EDGE_START]
    edge_raw = graph[EDGE_START:PLAYER_START]
    player_raw = graph[PLAYER_START:GLOBAL]
    glob_raw = graph[GLOBAL]

    if not cache_compatible:
        if (lr_holder == seat_val) != bool(glob_raw[16] > 0.5):
            raise ValueError('longest_road_holder disagrees with cached actor longest-road flag')
        if (la_holder == seat_val) != bool(glob_raw[17] > 0.5):
            raise ValueError('largest_army_holder disagrees with cached actor largest-army flag')

    hex_f = np.zeros((HEXES, HEX_DIM), dtype=np.float32)
    hex_f[:, :6] = hex_raw[:, :6]
    nums = np.rint(hex_raw[:, 6] * 12.0).astype(np.int32)
    hex_pips = np.zeros(HEXES, dtype=np.float32)
    for i in range(HEXES):
        n = int(nums[i])
        pips = _pips(n)
        hex_pips[i] = float(pips)
        hex_f[i, 6] = pips / 5.0
        if n in _ROLL_IDX:
            hex_f[i, 7 + _ROLL_IDX[n]] = 1.0
    hex_f[:, 17] = hex_raw[:, 7]

    vert_f = np.zeros((VERTICES, VERTEX_DIM), dtype=np.float32)
    vert_f[:, :12] = vert_raw[:, :12]
    edge_f = edge_raw[:, :4].astype(np.float32, copy=True)
    player_f = np.zeros((PLAYERS, PLAYER_DIM), dtype=np.float32)
    global_f = np.zeros((GLOBAL_DIM,), dtype=np.float32)

    tile_res = hex_raw[:, 1:6].argmax(axis=1)
    tile_has_res = hex_raw[:, 1:6].sum(axis=1) > 0.5
    robber_flags = hex_raw[:, 7] > 0.5
    vertex_tiles: list[list[tuple[int, int, float]]] = [[] for _ in range(VERTICES)]
    for ti, tile in enumerate(board.tiles):
        if tile_has_res[ti] and hex_pips[ti] > 0:
            ri = int(tile_res[ti])
            for v in tile.vertices:
                vertex_tiles[v].append((ti, ri, float(hex_pips[ti])))

    forbidden_mask = 0
    occ_by_off = [set(), set(), set(), set()]
    setts_by_off = [[], [], [], []]
    cits_by_off = [[], [], [], []]
    roads_by_off = [set(), set(), set(), set()]
    for v in range(VERTICES):
        if vert_raw[v, 4] > 0.5 or vert_raw[v, 5] > 0.5:
            off = int(vert_raw[v, :4].argmax())
            occ_by_off[off].add(v)
            forbidden_mask |= adj_mask[v]
            if vert_raw[v, 5] > 0.5:
                cits_by_off[off].append(v)
            else:
                setts_by_off[off].append(v)
    for ei in range(EDGES):
        if edge_raw[ei, :4].sum() > 0.5:
            off = int(edge_raw[ei, :4].argmax())
            roads_by_off[off].add(edges_list[ei])

    all_occ = occ_by_off[0] | occ_by_off[1] | occ_by_off[2] | occ_by_off[3]
    est_totals = [0.0] * 5
    actor_pub = 0
    actor_vp = 0
    for off in range(PLAYERS):
        inc = [0.0] * 5
        blk = [0.0] * 5
        bmask = 0
        for v in setts_by_off[off]:
            bmask |= _BIT[v]
            for ti, ri, pips in vertex_tiles[v]:
                if robber_flags[ti]:
                    blk[ri] += pips
                else:
                    inc[ri] += pips
        for v in cits_by_off[off]:
            bmask |= _BIT[v]
            for ti, ri, pips in vertex_tiles[v]:
                if robber_flags[ti]:
                    blk[ri] += 2.0 * pips
                else:
                    inc[ri] += 2.0 * pips
        roads = roads_by_off[off]
        n_roads = len(roads)
        lr_len = n_roads if n_roads <= 1 else longest_road(roads, all_occ - occ_by_off[off])

        open_mask = 0
        if len(setts_by_off[off]) < 5 and roads:
            rv = 0
            for u, v in roads:
                rv |= _BIT[u] | _BIT[v]
            open_mask = rv & ~forbidden_mask
            tmp = open_mask
            while tmp:
                lsb = tmp & -tmp
                vert_f[lsb.bit_length() - 1, 12 + off] = 1.0
                tmp ^= lsb

        # Recover exact integer counts from v1 float32 divisions before re-normalizing to v2 scales.
        pub_pts = int(np.rint(float(player_raw[off, 6]) * 10.0))
        knights = int(np.rint(float(player_raw[off, 7]) * 5.0))
        dev_count = int(np.rint(float(player_raw[off, 5]) * 8.0))
        res_count = int(np.rint(float(player_raw[off, 4]) * 20.0))

        row = player_f[off]
        row[off] = 1.0
        row[4] = pub_pts / 10.0
        row[5] = len(setts_by_off[off]) / 5.0
        row[6] = len(cits_by_off[off]) / 4.0
        row[7] = n_roads / 15.0
        row[8] = lr_len / 15.0
        if cache_compatible:
            if off == 0:
                row[9] = 1.0 if glob_raw[16] > 0.5 else 0.0
                row[10] = 1.0 if glob_raw[17] > 0.5 else 0.0
        else:
            s = (seat_val + off) % PLAYERS
            row[9] = 1.0 if lr_holder == s else 0.0
            row[10] = 1.0 if la_holder == s else 0.0
        row[11] = knights / 14.0
        row[12] = dev_count / 25.0
        row[13] = res_count / 19.0
        for ri in range(5):
            row[14 + ri] = inc[ri] / 30.0
            row[19 + ri] = blk[ri] / 30.0
        for pi, pkind in enumerate(_PORTS):
            row[24 + pi] = 1.0 if (bmask & port_masks[pkind]) else 0.0
        row[30] = open_mask.bit_count() / 10.0
        if off == 0:
            actor_pub = pub_pts
            for ri in range(5):
                cnt = int(np.rint(float(player_raw[0, 8 + ri]) * 10.0))
                row[31 + ri] = cnt / 19.0
                est_totals[ri] += float(cnt)
            held_dev = [int(np.rint(float(player_raw[0, 13 + ci]) * 5.0)) for ci in range(5)]
            actor_vp = held_dev[4]
            for ci in range(5):
                row[36 + ci] = held_dev[ci] / 5.0
            if not cache_compatible:
                for ci in range(4):
                    if playable_counts[ci] > held_dev[ci]:
                        raise ValueError(
                            f'playable_dev[{ci}]={playable_counts[ci]} exceeds held count {held_dev[ci]}'
                        )
                    row[41 + ci] = playable_counts[ci] / 5.0
        else:
            per_res = res_count / 5.0
            for ri in range(5):
                est_totals[ri] += per_res

    global_f[:9] = glob_raw[:9]
    global_f[9] = glob_raw[34]
    turn = int(np.rint(float(glob_raw[9]) * 100.0))
    global_f[10] = min(turn, 400) / 400.0
    rolled = int(np.rint(float(glob_raw[10]) * 12.0))
    global_f[11] = rolled / 12.0
    in_setup = bool(glob_raw[_PHASE_IDX['setup_settlement']] > 0.5 or glob_raw[_PHASE_IDX['setup_road']] > 0.5)
    global_f[12] = glob_raw[11] if in_setup else 0.0
    global_f[13:16] = glob_raw[12:15]
    disc = int(np.rint(float(glob_raw[15]) * 20.0))
    global_f[16] = disc / 20.0
    global_f[17:22] = glob_raw[18:23]
    global_f[22:33] = glob_raw[23:34]
    for ri in range(5):
        global_f[33 + ri] = max(0.0, 19.0 - est_totals[ri]) / 19.0
    if not cache_compatible:
        global_f[38 + seat_val] = 1.0
    global_f[42] = (actor_pub + actor_vp) / 10.0

    return {
        'hex': hex_f,
        'vertex': vert_f,
        'edge': edge_f,
        'player': player_f,
        'global': global_f,
    }


def history_tokens_v2(events, seat: int, board=None, length: int = HISTORY_V2_LEN) -> np.ndarray:
    """Encode public events into compact, actor-relative factorized tuples ``[length, 5]``.

    Columns: ``(rel_seat 1..4 [0=pad], kind_id 0..16, node_id 0..149 [150=none], res_id 0..5, aux_id 0..15)``.
    All opponent references (``victim``, ``partner``, ``recipient``) are relativized to ``seat``
    and consecutive single-card discards from the same seat are collapsed into one event so
    native and OpenHex streams match.
    """
    edge_idx = None
    if board is not None:
        _, _, _, _, edge_idx, _, _ = _board_meta(board)

    collapsed = []
    for ev in events:
        if not isinstance(ev, dict):
            continue
        act = ev.get('action') or {}
        if (collapsed and act.get('type') == 'discard'
                and collapsed[-1].get('seat') == ev.get('seat')
                and (collapsed[-1].get('action') or {}).get('type') == 'discard'):
            continue
        collapsed.append(ev)

    tail = collapsed[-length:]
    out = np.zeros((length, HISTORY_V2_FIELDS), dtype=np.int64)
    out[:, 2] = GLOBAL + 1  # none/pad sentinel for node_id
    pad = length - len(tail)
    for idx, ev in enumerate(tail):
        row = out[pad + idx]
        ev_seat = ev.get('seat')
        row[0] = 0 if ev_seat is None else 1 + ((int(ev_seat) - seat) % PLAYERS)
        act = ev.get('action') or {}
        kind = act.get('type', 'other')
        row[1] = _HIST_KIND_ID.get(kind, _HIST_KIND_ID['other'])

        node = GLOBAL + 1
        if 'vertex' in act and act['vertex'] is not None:
            node = VERTEX_START + int(act['vertex'])
        elif 'tile' in act and act['tile'] is not None:
            node = int(act['tile'])
        elif 'edge' in act and act['edge'] is not None and edge_idx is not None:
            e = tuple(act['edge'])
            e = e if e[0] <= e[1] else (e[1], e[0])
            node = EDGE_START + edge_idx[e]
        elif 'victim' in act and act['victim'] is not None:
            node = PLAYER_START + ((int(act['victim']) - seat) % PLAYERS)
        elif 'partner' in act and act['partner'] is not None:
            node = PLAYER_START + ((int(act['partner']) - seat) % PLAYERS)
        elif 'recipient' in act and act['recipient'] is not None:
            node = PLAYER_START + ((int(act['recipient']) - seat) % PLAYERS)
        row[2] = node

        res_id = 0
        for rkey in ('resource', 'give', 'receive'):
            val = act.get(rkey)
            if isinstance(val, Resource):
                res_id = _RES_IDX[val] + 1
                break
            if isinstance(val, str) and val in _RES_STR_IDX:
                res_id = _RES_STR_IDX[val] + 1
                break
        row[3] = res_id

        aux = 0
        if ev.get('rolled') is not None:
            aux = min(12, max(0, int(ev['rolled'])))
        elif 'card' in act and act['card'] in _CARD_ID:
            aux = _CARD_ID[act['card']]
        elif 'victim' in act and act['victim'] is not None:
            aux = 1 + ((int(act['victim']) - seat) % PLAYERS)
        elif 'partner' in act and act['partner'] is not None:
            aux = 1 + ((int(act['partner']) - seat) % PLAYERS)
        elif 'recipient' in act and act['recipient'] is not None:
            aux = 1 + ((int(act['recipient']) - seat) % PLAYERS)
        row[4] = aux
    return out


def board_symmetries_v2(board) -> list[dict[str, np.ndarray]]:
    """Compute the exact 12 dihedral hex-board symmetries (6 rotations x optional reflection).

    Each entry maps old index -> new index:
    ``hex_map[old_t] = new_t``, ``vertex_map[old_v] = new_v``, ``edge_map[old_e] = new_e``,
    and ``node_map`` maps all 150 graph nodes (+ sentinel 150) consistently.
    """
    def key(x: float, y: float) -> tuple[float, float]:
        return (round(x, 3) + 0.0, round(y, 3) + 0.0)

    vindex = {key(x, y): i for i, (x, y) in enumerate(board.vertices)}
    centres = [
        (csum(board.vertices[v][0] for v in t.vertices) / len(t.vertices),
         csum(board.vertices[v][1] for v in t.vertices) / len(t.vertices))
        for t in board.tiles
    ]
    tindex = {key(x, y): i for i, (x, y) in enumerate(centres)}
    eindex = {tuple(sorted(e)): i for i, e in enumerate(board.edges)}

    symmetries = []
    for reflect in (False, True):
        for k in range(6):
            c, s = math.cos(math.pi / 3.0 * k), math.sin(math.pi / 3.0 * k)

            def move(x: float, y: float, reflect=reflect, c=c, s=s):
                if reflect:
                    y = -y
                return key(c * x - s * y, s * x + c * y)

            tmap = np.array([tindex[move(*centres[t])] for t in range(HEXES)], dtype=np.int64)
            vmap = np.array([vindex[move(*board.vertices[v])] for v in range(VERTICES)], dtype=np.int64)
            emap = np.array(
                [eindex[tuple(sorted((int(vmap[a]), int(vmap[b]))))] for a, b in board.edges],
                dtype=np.int64,
            )
            inv_t = np.argsort(tmap)
            inv_v = np.argsort(vmap)
            inv_e = np.argsort(emap)
            node_map = np.arange(GLOBAL + 2, dtype=np.int64)
            node_map[:HEXES] = tmap
            node_map[VERTEX_START:EDGE_START] = VERTEX_START + vmap
            node_map[EDGE_START:PLAYER_START] = EDGE_START + emap
            symmetries.append({
                'hex_map': tmap,
                'vertex_map': vmap,
                'edge_map': emap,
                'inv_hex': inv_t,
                'inv_vertex': inv_v,
                'inv_edge': inv_e,
                'node_map': node_map,
            })
    return symmetries


def apply_symmetry_v2(
    feats: dict[str, np.ndarray],
    sym: dict[str, np.ndarray],
    *,
    history: np.ndarray | None = None,
    actions: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray | None, np.ndarray | None]:
    """Apply a board symmetry permutation consistently across features, history, and action nodes."""
    new_feats = {
        'hex': feats['hex'][sym['inv_hex']],
        'vertex': feats['vertex'][sym['inv_vertex']],
        'edge': feats['edge'][sym['inv_edge']],
        'player': feats['player'].copy(),
        'global': feats['global'].copy(),
    }
    node_map = sym['node_map']
    new_hist = None
    if history is not None:
        new_hist = history.copy()
        new_hist[..., 2] = node_map[new_hist[..., 2]]
    new_actions = None
    if actions is not None:
        new_actions = actions.copy()
        if new_actions.size:
            new_actions[..., 0] = node_map[new_actions[..., 0]]
    return new_feats, new_hist, new_actions
