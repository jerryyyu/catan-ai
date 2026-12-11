"""Observation encoder v2 for learned value models (model audit, 2026-11-04).

Replaces the 40 hand-made aggregates with the full public picture from the
seat's point of view, on the fixed board topology (19 tiles, 54 vertices, 72
edges; only terrain, numbers and port types are shuffled per game):

- board: per tile resource one-hot (6), pips/5, robber flag; per vertex a
  seat-relative settlement/city flag for each player (8) and its port type (6);
  per edge a seat-relative road owner (4);
- per player, in seat-relative order (me, next, ...): public points, settlements,
  cities, roads, longest-road length, award flags, knights played, development
  cards held, resource cards held, hand per resource (own exact, opponents from
  public card counting), robber-adjusted income per resource, ports (generic and
  each 2:1), open settlement sites;
- own development cards by type, own trade rates; turn, absolute seat (setup
  order), and the bank estimated from public counts.

Uses only the seat's observation and the card-counted world built from it:
hidden opponent hands enter only as public-history estimates, never directly.
"""
import math

from .engine import Resource, longest_road
from .numeric import csum

RESOURCES = tuple(Resource)
TERRAIN = RESOURCES + ('desert',)
CARDS = ('victory_point', 'knight', 'monopoly', 'year_of_plenty', 'road_building')
PORTS = (None,) + RESOURCES
_CARD_INDEX = {c: i for i, c in enumerate(CARDS)}
_RES_INDEX = {r: i for i, r in enumerate(RESOURCES)}
_R_BRICK = Resource.BRICK
_R_LUMBER = Resource.LUMBER
_R_WOOL = Resource.WOOL
_R_GRAIN = Resource.GRAIN
_R_ORE = Resource.ORE
_BIT = tuple(int(1) << i for i in range(128))
_OFF_VERTS = 19 * 8
_OFF_EDGES = _OFF_VERTS + 54 * 14
_OFF_PLAYERS = _OFF_EDGES + 72 * 4
_P0_OWN_DEV_COUNT = _OFF_PLAYERS + 8
_G0_OWN_CARDS = _OFF_PLAYERS + 4 * 27
_TOTAL_SIZE = _G0_OWN_CARDS + 20
_BOARD_CACHE: dict[int, tuple] = {}


def _board_static(board):
    key = id(board)
    hit = _BOARD_CACHE.get(key)
    if hit is not None and hit[0] is board:
        return hit
    template = [0.0] * _TOTAL_SIZE
    vertex_tiles: list[list[tuple[int, int, int]]] = [[] for _ in range(len(board.vertices))]
    for i, tile in enumerate(board.tiles):
        kind = tile.resource if isinstance(tile.resource, Resource) else 'desert'
        pips = _pips(tile.number)
        base = i * 8
        for j, t in enumerate(TERRAIN):
            if kind == t:
                template[base + j] = 1.0
        template[base + 6] = pips / 5
        if tile.number is not None and isinstance(tile.resource, Resource):
            ri = _RES_INDEX[tile.resource]
            for v in tile.vertices:
                vertex_tiles[v].append((i, ri, pips))
    port_at = {}
    port_masks = {None: 0, _R_BRICK: 0, _R_LUMBER: 0, _R_WOOL: 0, _R_GRAIN: 0, _R_ORE: 0}
    for vertices, kind in board.ports:
        m = 0
        for v in vertices:
            port_at[v] = kind
            m |= _BIT[v]
        port_masks[kind] = port_masks.get(kind, 0) | m
    for v in range(len(board.vertices)):
        kind = port_at.get(v, 'none')
        if kind != 'none':
            vbase = _OFF_VERTS + v * 14 + 8
            for j, p in enumerate(PORTS):
                if kind == p:
                    template[vbase + j] = 1.0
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
    if len(_BOARD_CACHE) > 256:
        _BOARD_CACHE.clear()
    entry = (
        board,
        template,
        tuple(tuple(vt) for vt in vertex_tiles),
        edge_idx,
        port_masks,
        tuple(adj_mask),
    )
    _BOARD_CACHE[key] = entry
    return entry


def _pips(number):
    return 0 if number is None else 6 - abs(7 - number)


def _encode_core(board, players, seat, robber_tile, turn, lr_holder, la_holder,
                 hands, res_counts, dev_counts, own_dev_iter):
    _, template, vertex_tiles, edge_idx, port_masks, adj_mask = _board_static(board)
    x = template.copy()
    x[robber_tile * 8 + 7] = 1.0

    rel = ((0 - seat) & 3, (1 - seat) & 3, (2 - seat) & 3, (3 - seat) & 3)
    forbidden_mask = 0
    occ_by_seat = [set(), set(), set(), set()]
    for s in range(4):
        p = players[s]
        rk = rel[s]
        bs = _OFF_VERTS + 2 * rk
        bc = bs + 1
        occ_s = occ_by_seat[s]
        for v in p.settlements:
            x[bs + v * 14] = 1.0
            forbidden_mask |= adj_mask[v]
            occ_s.add(v)
        for v in p.cities:
            x[bc + v * 14] = 1.0
            forbidden_mask |= adj_mask[v]
            occ_s.add(v)
        ebase = _OFF_EDGES + rk
        for edge in p.roads:
            e = edge if edge[0] <= edge[1] else (edge[1], edge[0])
            x[ebase + edge_idx[e] * 4] = 1.0

    all_occ = occ_by_seat[0] | occ_by_seat[1] | occ_by_seat[2] | occ_by_seat[3]
    pm_gen = port_masks[None]
    pm_b = port_masks[_R_BRICK]
    pm_l = port_masks[_R_LUMBER]
    pm_w = port_masks[_R_WOOL]
    pm_g = port_masks[_R_GRAIN]
    pm_o = port_masks[_R_ORE]
    own_rates = None

    for k in range(4):
        s = (seat + k) & 3
        p = players[s]
        sett = p.settlements
        cits = p.cities
        roads = p.roads
        hand = hands[s]
        hb = hand[_R_BRICK]
        hl = hand[_R_LUMBER]
        hw = hand[_R_WOOL]
        hg = hand[_R_GRAIN]
        ho = hand[_R_ORE]

        inc0 = inc1 = inc2 = inc3 = inc4 = 0.0
        bmask = 0
        for v in sett:
            bmask |= _BIT[v]
            for ti, ri, pips in vertex_tiles[v]:
                if ti != robber_tile:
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
            for ti, ri, pips in vertex_tiles[v]:
                if ti != robber_tile:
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
        if n_roads <= 1:
            lr_len = n_roads
        else:
            blocked = all_occ - occ_by_seat[s]
            lr_len = longest_road(roads if isinstance(roads, set) else set(roads), blocked)

        has_gen = bool(bmask & pm_gen)
        gen = 3 if has_gen else 4
        rb_rate = 2 if (bmask & pm_b) else gen
        rl_rate = 2 if (bmask & pm_l) else gen
        rw_rate = 2 if (bmask & pm_w) else gen
        rg_rate = 2 if (bmask & pm_g) else gen
        ro_rate = 2 if (bmask & pm_o) else gen
        if s == seat:
            own_rates = (rb_rate, rl_rate, rw_rate, rg_rate, ro_rate)

        if len(sett) >= 5 or not roads:
            open_sites = 0
        else:
            rv = 0
            for u, v in roads:
                rv |= _BIT[u] | _BIT[v]
            open_sites = (rv & ~forbidden_mask).bit_count()

        pb = _OFF_PLAYERS + k * 27
        x[pb] = p.public_points / 10
        x[pb + 1] = len(sett) / 5
        x[pb + 2] = len(cits) / 4
        x[pb + 3] = n_roads / 15
        x[pb + 4] = lr_len / 15
        x[pb + 5] = 1.0 if lr_holder == s else 0.0
        x[pb + 6] = 1.0 if la_holder == s else 0.0
        x[pb + 7] = p.knights / 14
        x[pb + 8] = dev_counts[s] / 25
        x[pb + 9] = res_counts[s] / 19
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

    gb = _G0_OWN_CARDS
    c0 = c1 = c2 = c3 = c4 = 0
    for card in own_dev_iter:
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
    x[gb + 5] = own_rates[0] / 4
    x[gb + 6] = own_rates[1] / 4
    x[gb + 7] = own_rates[2] / 4
    x[gb + 8] = own_rates[3] / 4
    x[gb + 9] = own_rates[4] / 4
    x[gb + 10] = (turn if turn < 400 else 400) / 400
    x[gb + 11 + seat] = 1.0
    h0, h1, h2, h3 = hands
    est0 = csum((h0[_R_BRICK], h1[_R_BRICK], h2[_R_BRICK], h3[_R_BRICK]))
    est1 = csum((h0[_R_LUMBER], h1[_R_LUMBER], h2[_R_LUMBER], h3[_R_LUMBER]))
    est2 = csum((h0[_R_WOOL], h1[_R_WOOL], h2[_R_WOOL], h3[_R_WOOL]))
    est3 = csum((h0[_R_GRAIN], h1[_R_GRAIN], h2[_R_GRAIN], h3[_R_GRAIN]))
    est4 = csum((h0[_R_ORE], h1[_R_ORE], h2[_R_ORE], h3[_R_ORE]))
    x[gb + 15] = (19 - est0) / 19 if est0 < 19 else 0.0
    x[gb + 16] = (19 - est1) / 19 if est1 < 19 else 0.0
    x[gb + 17] = (19 - est2) / 19 if est2 < 19 else 0.0
    x[gb + 18] = (19 - est3) / 19 if est3 < 19 else 0.0
    x[gb + 19] = (19 - est4) / 19 if est4 < 19 else 0.0
    return x


def encode(view, world):
    """Feature vector for ``view.seat``; ``world`` is the planner's card-counted world for this view."""
    seat = view.seat
    vp = view.players
    wp = world.players
    hands = tuple(vp[s].resources if vp[s].resources is not None else wp[s].resources for s in range(4))
    res_counts = tuple(vp[s].resource_count for s in range(4))
    dev_counts = tuple(vp[s].development_count for s in range(4))
    return _encode_core(
        view.board, vp, seat, view.robber_tile, view.turn,
        view.longest_road_holder, view.largest_army_holder,
        hands, res_counts, dev_counts, vp[seat].development or (),
    )


def encode_world(world, seat, opp_hands=None):
    """Exact equivalent of ``encode(Observation.from_game(world, seat, include_events=False), world)``
    without building an ``Observation`` or enumerating unused legal actions.

    When ``opp_hands`` is given, opponents' per-resource hand slots use ``opp_hands[s]`` while
    their public ``resource_count`` still comes from ``world.players[s]``, matching
    ``encode(view, belief)``.
    """
    wp = world.players
    if opp_hands is None:
        hands = (wp[0].resources, wp[1].resources, wp[2].resources, wp[3].resources)
    else:
        hands = tuple(wp[s].resources if s == seat else opp_hands[s] for s in range(4))
    res_counts = tuple(csum(wp[s].resources.values()) for s in range(4))
    dev_counts = tuple(len(wp[s].development) for s in range(4))
    return _encode_core(
        world.board, wp, seat, world.robber_tile, world.turn,
        world.longest_road_holder, world.largest_army_holder,
        hands, res_counts, dev_counts, (card for card, _ in wp[seat].development),
    )


def encode_world_purchase_variants(world, seat, cards):
    """Exact equivalent of encoding ``world`` after appending each card in ``cards`` to ``seat``."""
    base = encode_world(world, seat)
    new_dev_count = (len(world.players[seat].development) + 1) / 25
    out = []
    for card in cards:
        row = base.copy()
        row[_P0_OWN_DEV_COUNT] = new_dev_count
        row[_G0_OWN_CARDS + _CARD_INDEX[card]] += 1
        out.append(row)
    return out


def size():
    return 19 * 8 + 54 * 14 + 72 * 4 + 4 * 27 + 5 + 5 + 1 + 4 + 5


# ----------------------------------------------------------- board symmetries
TILE_BLOCK, VERTEX_BLOCK, EDGE_BLOCK = 8, 14, 4


def symmetry_permutations(board):
    """The 12 symmetries of the hex board (6 rotations x optional reflection) as index
    permutations of the encoding: ``x_sym = [x[p[i]] for i in range(len(x))]``.

    The board topology is identical in every game (only contents are shuffled) and
    centred on the origin, so each symmetry maps tiles, vertices and edges to tiles,
    vertices and edges. Only the board block moves; per-player and global features
    are orientation-free. Used for training-time augmentation (AlphaGo-style).
    """
    def key(x, y):
        return (round(x, 3) + 0., round(y, 3) + 0.)
    vindex = {key(x, y): i for i, (x, y) in enumerate(board.vertices)}
    centres = [(sum(board.vertices[v][0] for v in t.vertices) / len(t.vertices),
                sum(board.vertices[v][1] for v in t.vertices) / len(t.vertices)) for t in board.tiles]
    tindex = {key(x, y): i for i, (x, y) in enumerate(centres)}
    eindex = {tuple(sorted(e)): i for i, e in enumerate(board.edges)}
    n_tiles, n_vertices = len(board.tiles), len(board.vertices)
    v0 = n_tiles * TILE_BLOCK
    e0 = v0 + n_vertices * VERTEX_BLOCK
    total = size()
    perms = []
    for reflect in (False, True):
        for k in range(6):
            c, s = math.cos(math.pi / 3 * k), math.sin(math.pi / 3 * k)

            def move(x, y, reflect=reflect, c=c, s=s):
                if reflect:
                    y = -y
                return key(c * x - s * y, s * x + c * y)
            vmap = [vindex[move(*board.vertices[v])] for v in range(n_vertices)]
            tmap = [tindex[move(*centres[t])] for t in range(n_tiles)]
            emap = [eindex[tuple(sorted((vmap[a], vmap[b])))] for a, b in board.edges]
            perm = list(range(total))
            # x_sym[new position] = x[old position]: new index of old item i is map[i]
            for t in range(n_tiles):
                for j in range(TILE_BLOCK):
                    perm[tmap[t] * TILE_BLOCK + j] = t * TILE_BLOCK + j
            for v in range(n_vertices):
                for j in range(VERTEX_BLOCK):
                    perm[v0 + vmap[v] * VERTEX_BLOCK + j] = v0 + v * VERTEX_BLOCK + j
            for e in range(len(board.edges)):
                for j in range(EDGE_BLOCK):
                    perm[e0 + emap[e] * EDGE_BLOCK + j] = e0 + e * EDGE_BLOCK + j
            perms.append(perm)
    return perms
