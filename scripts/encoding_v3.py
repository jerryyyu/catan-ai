"""Observation encoder v3 (``ENCODER = 'v3'``): encoder v2 unchanged, then 473 public-information columns.

Approved by Jerry 2026-12-14 ("yea those additional features seem to help for encoder v3"). This module (and ``tiles_value_v3``) lives in
``scripts/``, outside the source-bound ``src/catan_ai`` tree: ``checkpoints/planner_parameter.json`` pins the hash of
every file there, so a new module would need a checkpoint rebind. It moves into the package, with that rebind, only if
encoder v3 is promoted. The first 1,324 columns
of every v3 row are exactly ``encoding.encode`` (encoder v2, untouched); the extension is a function of that v2 row
and a small public context (``Context``) taken from the seat's ``Observation``:

- per vertex (54 x 6, ``XV0``): ``open`` (the distance rule allows a settlement), ``buildable`` (open and on our road
  network; any open vertex in the setup phases), and for each seat-relative player the road-hop distance from that
  player's network (buildings and road ends), ``min(hops, 5) / 5`` (1 without a path). A path never runs along
  another player's road nor out of a vertex another player has built on (catanrl's ``graph_encoder`` features,
  with the rules' blocking made explicit; cost and piece limits aside);
- per edge (72 x 1, ``XE0``): ``buildable`` road for us (empty and touching our building, or our road at a vertex no
  other player has built on; in ``setup_road`` only at the settlement just placed);
- per seat-relative player (4 x 9, ``XP0``): played monopoly / 2, year of plenty / 2, road building / 2 (knights
  played are v2's ``knights / 14``); then the development-card belief (``P_HELD``, ``P_VP``, added 2026-12-15 before
  any v3 training, so they are part of v3 rather than a v3.1): held cards by type (victory point, knight, monopoly,
  year of plenty, road building), each / its standard deck count (5, 14, 2, 2, 2), ours exact and an opponent's
  expected, its public held count x that type's share of the unseen pool; and P(holds >= 1 victory-point card),
  ours 0/1 and an opponent's hypergeometric: 1 - C(U - K, h) / C(U, h) for h held cards drawn from the U unseen
  cards of which K are victory points. "Unseen" is the standard deck minus our own hand and every publicly played
  card (the pool below); it ignores what the opponent bought when (simple deck math, no history weighting);
- global (41, ``XG0``): the unknown development pool by type / the standard deck count (25 minus our held cards
  minus every publicly played card, as ``purchase_scoring.deck_prior``), the deck size / 25 (25 minus every
  held and played card), has rolled, a development card already played this turn, our cards bought this turn
  (count) and our playable cards by type (knight, monopoly, year of plenty, road building; raw counts, scaled as
  v2's own-card block), the decision phase one-hot (``PHASES``), free roads / 2, and the pending trade offer:
  proposer and recipient seat-relative one-hots, give and want per resource / 19.

Trade slots: our engine's offers have one recipient whose answer resolves the offer at once, so "answers so far" is
the recipient slot itself (pending). Every slot of the offer, the free roads and every phase but ``actions`` are zero
in end_turn rows, the rows the value net trains on; they inform the net only once trade-answer (or other pending
decision) rows are added. That is a proposed follow-on, not implemented here.

Hidden information: the extension reads the v2 row (public board, public counts, own cards), the phase fields of the
observation, and the observation's public history (``play_development`` events; card types bought by others are
never read). ``tests/test_encoding_v3.py`` redeals opponents' hands and hidden development cards and asserts the v3
row is unchanged.

Search placeholders (not changed here): ``devcard_planner`` plans on a card-counted world whose opponent development
cards are placeholders. A follow-up could sample them from this same belief instead: per determinization, deal each
opponent's public held count without replacement from the unseen pool (deck minus our hand minus every publicly
played card; ``belief_share`` / ``p_any_vp`` are its first moments), return the rest to the deck in a seeded shuffle,
and average the leaf values over K such worlds (K small, e.g. 4-8, sharing one batched value-net call). That changes
search, so it needs its own declaration and screen.

Serving (``V3Rows``): a planner scores afterstates of its card-counted world as v2 rows (``encode_world`` and its
fast paths); ``extend`` maps them to v3 rows with the root's context. Cards our line plays or buys are read off the
row (own-card counts and knights against the root's), so played counts, the pool and the turn flags follow the line;
the phase, offer and free-roads slots are projected to an end_turn row (``end_turn_context``), the position an
actions-phase afterstate stands for and the only phase in the training rows.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

from catan_ai.encoding import encode, size as v2_size
from catan_ai.engine import Resource

ENCODER = 'v3'
V2_WIDTH = 1324
N_TILES, N_VERTICES, N_EDGES, N_PLAYERS = 19, 54, 72, 4
V0, E0, P0, G0 = 152, 908, 1196, 1304          # encoder-v2 blocks (verified in ``_topology``)
VX, EX, PX, GX = 6, 1, 9, 41                   # new columns per vertex, edge, player; global
XV0 = V2_WIDTH
XE0 = XV0 + N_VERTICES * VX                    # 1648
XP0 = XE0 + N_EDGES * EX                       # 1720
XG0 = XP0 + N_PLAYERS * PX                     # 1756
WIDTH = XG0 + GX                               # 1797
DIST_CAP = 5
CARDS = ('victory_point', 'knight', 'monopoly', 'year_of_plenty', 'road_building')   # encoder-v2 own-card order
DECK = (5, 14, 2, 2, 2)
HISTORY_CARDS = ('monopoly', 'year_of_plenty', 'road_building')
# player-block offsets: played (3), held by ``CARDS`` type (5), P(holds >= 1 victory-point card)
P_PLAYED, P_HELD, P_VP = 0, 3, 8
PHASES = ('setup_settlement', 'setup_road', 'roll', 'actions', 'discard', 'robber', 'steal', 'trade_response',
          'free_roads')
RESOURCES = tuple(Resource)
# global offsets inside the 41-column block
G_POOL, G_DECK, G_ROLLED, G_PLAYED, G_BOUGHT, G_PLAYABLE, G_PHASE, G_FREE = 0, 5, 6, 7, 8, 9, 13, 22
G_PROPOSER, G_RECIPIENT, G_GIVE, G_WANT = 23, 27, 31, 36


def size():
    return WIDTH


@dataclass(frozen=True)
class Context:
    """The public, non-board part of one decision, seat-relative where it names players."""
    played: tuple          # [4 relative seats][monopoly, year_of_plenty, road_building] played so far
    phase: str
    rolled: bool
    played_development: bool
    free_roads: int
    offer: tuple | None    # (proposer rel, recipient rel, give[5], want[5])
    pending_vertex: int | None
    bought: tuple          # our cards bought this turn, per ``CARDS`` type
    root_own: tuple | None = None   # our held cards per ``CARDS`` type at the root (serving); None: the row's own
    root_knights: int | None = None


def context(view) -> Context:
    """``Context`` of ``view`` from public history and the seat's own cards only."""
    seat = view.seat
    played = [[0, 0, 0] for _ in range(4)]
    for event in view.events:
        action = event.get('action') or {}
        if action.get('type') == 'play_development' and action.get('card') in HISTORY_CARDS:
            played[(event['seat'] - seat) & 3][HISTORY_CARDS.index(action['card'])] += 1
    me = view.players[seat]
    bought = [0] * 5
    for card, turn in zip(me.development or (), me.development_turns or ()):
        if turn == view.turn:
            bought[CARDS.index(card)] += 1
    offer = None
    if view.trade_offer is not None:
        t = view.trade_offer
        offer = ((t['owner'] - seat) & 3, (t['recipient'] - seat) & 3,
                 tuple(int(t['give'].get(r.value, t['give'].get(r, 0))) for r in RESOURCES),
                 tuple(int(t['receive'].get(r.value, t['receive'].get(r, 0))) for r in RESOURCES))
    return Context(tuple(tuple(p) for p in played), view.phase, view.rolled is not None, bool(view.played_development),
                   int(view.free_roads), offer, view.pending_setup_vertex, tuple(bought))


def end_turn_context(ctx: Context, root_own, root_knights) -> Context:
    """``ctx`` projected to an end_turn row (actions phase, rolled, no offer or free roads), bound to the root's own
    cards and knights so ``extend`` reads what the scored line played or bought."""
    return replace(ctx, phase='actions', rolled=True, free_roads=0, offer=None, pending_vertex=None,
                   root_own=tuple(int(c) for c in root_own), root_knights=int(root_knights))


@lru_cache(maxsize=1)
def _topology():
    """(neighbour table [54, 3] padded with 54, its edge ids padded with 72, edge ends [72, 2], incidence [72, 54])."""
    import numpy as np
    from catan_ai.engine import Game
    if v2_size() != V2_WIDTH:
        raise ValueError('encoder-v2 width moved; re-derive encoder v3')
    board = Game.new(list('abcd'), 0).board
    if (len(board.tiles), len(board.vertices), len(board.edges)) != (N_TILES, N_VERTICES, N_EDGES):
        raise ValueError('board topology differs from the encoder layout')
    edges = np.asarray([sorted(e) for e in board.edges], dtype=np.int64)
    eid = {tuple(e): i for i, e in enumerate(edges.tolist())}
    nbr = np.full((N_VERTICES, 3), N_VERTICES, dtype=np.int64)
    nbe = np.full((N_VERTICES, 3), N_EDGES, dtype=np.int64)
    for v, ns in enumerate(board.neighbors):
        for j, w in enumerate(sorted(ns)):
            nbr[v, j], nbe[v, j] = w, eid[tuple(sorted((v, w)))]
    inc = np.zeros((N_EDGES, N_VERTICES))
    inc[np.arange(N_EDGES), edges[:, 0]] = 1
    inc[np.arange(N_EDGES), edges[:, 1]] = 1
    return nbr, nbe, edges, inc, tuple(tuple(e) for e in edges.tolist())


def _check_board(board):
    if tuple(tuple(sorted(e)) for e in board.edges) != _topology()[4]:
        raise ValueError('board topology differs from the encoder-v3 layout')


def extend(rows, ctx: Context):
    """[n, 1324] encoder-v2 rows (float, from one decision) -> [n, 1797] encoder-v3 rows (float64)."""
    import numpy as np
    x = np.asarray(rows, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != V2_WIDTH:
        raise ValueError('extend takes [n, 1324] encoder-v2 rows')
    n = len(x)
    nbr, nbe, edges, inc, _ = _topology()
    out = np.zeros((n, WIDTH))
    out[:, :V2_WIDTH] = x
    vb = x[:, V0:E0].reshape(n, N_VERTICES, 14)
    build = (vb[:, :, 0:8:2] + vb[:, :, 1:8:2]) > 0                          # [n, 54, 4] by relative seat
    road = x[:, E0:P0].reshape(n, N_EDGES, 4) > 0                            # [n, 72, 4]
    occ = build.any(-1)
    pad_v = np.zeros((n, 1), dtype=bool)
    occ_p = np.concatenate([occ, pad_v], 1)
    open_ = ~occ & ~occ_p[:, nbr].any(-1)
    touch = np.einsum('nek,ev->nvk', road.astype(np.float64), inc) > 0       # a road of seat k ends at v
    setup = ctx.phase in ('setup_settlement', 'setup_road')
    buildable = open_ & (True if setup else touch[:, :, 0])
    vx = out[:, XV0:XE0].reshape(n, N_VERTICES, VX)
    vx[:, :, 0] = open_
    vx[:, :, 1] = buildable
    any_road = road.any(-1)
    for k in range(4):
        other_occ = occ & ~build[:, :, k]
        other_road = any_road & ~road[:, :, k]
        ok_edge = np.concatenate([~other_road, np.zeros((n, 1), dtype=bool)], 1)[:, nbe]   # [n, 54, 3]
        d = np.where(build[:, :, k] | touch[:, :, k], 0, DIST_CAP).astype(np.int64)
        for _ in range(DIST_CAP):
            src = np.concatenate([np.where(other_occ, DIST_CAP, d), np.full((n, 1), DIST_CAP)], 1)
            cand = np.where(ok_edge, src[:, nbr] + 1, DIST_CAP).min(-1)
            d = np.minimum(d, np.minimum(cand, DIST_CAP))
        vx[:, :, 2 + k] = d / DIST_CAP
    if ctx.phase == 'setup_road':
        pv = ctx.pending_vertex
        eb = ~any_road & ((edges[:, 0] == pv) | (edges[:, 1] == pv))[None, :]
    elif ctx.phase == 'setup_settlement':
        eb = np.zeros((n, N_EDGES), dtype=bool)
    else:
        mine_ok = build[:, :, 0] | (touch[:, :, 0] & ~(occ & ~build[:, :, 0]))
        eb = ~any_road & (mine_ok[:, edges[:, 0]] | mine_ok[:, edges[:, 1]])
    out[:, XE0:XP0] = eb

    pcols = P0 + np.arange(4) * 27
    dev_counts = np.rint(x[:, pcols + 8] * 25)                                # [n, 4]
    knights = np.rint(x[:, pcols + 7] * 14)                                   # [n, 4]
    own = np.rint(x[:, G0:G0 + 5])                                            # [n, 5] CARDS order
    root_own = own if ctx.root_own is None else np.asarray(ctx.root_own, dtype=np.float64)[None, :]
    root_knights = knights[:, 0] if ctx.root_knights is None else float(ctx.root_knights)
    delta = own - root_own
    bought_line = np.clip(delta, 0, None)
    played_line = np.clip(-delta[:, 2:5], 0, None)                            # monopoly, yop, road building
    knights_line = np.clip(knights[:, 0] - root_knights, 0, None)
    played = np.broadcast_to(np.asarray(ctx.played, dtype=np.float64), (n, 4, 3)).copy()
    played[:, 0, :] += played_line
    px = out[:, XP0:XG0].reshape(n, 4, PX)
    px[:, :, P_PLAYED:P_PLAYED + 3] = played / 2
    pool = np.empty((n, 5))
    pool[:, 0] = DECK[0] - own[:, 0]
    pool[:, 1] = DECK[1] - own[:, 1] - knights.sum(1)
    pool[:, 2:5] = np.asarray(DECK[2:5])[None, :] - own[:, 2:5] - played.sum(1)
    pool = np.clip(pool, 0, None)
    deck = np.asarray(DECK, dtype=np.float64)
    held = np.empty((n, 4, 5))
    held[:, 0, :] = own
    held[:, 1:, :] = dev_counts[:, 1:, None] * belief_share(pool)[:, None, :]
    px[:, :, P_HELD:P_HELD + 5] = held / deck
    px[:, 0, P_VP] = own[:, 0] > 0
    px[:, 1:, P_VP] = p_any_vp(pool, dev_counts[:, 1:])
    g = out[:, XG0:WIDTH]
    g[:, G_POOL:G_POOL + 5] = pool / deck[None, :]
    g[:, G_DECK] = np.clip(25 - dev_counts.sum(1) - knights.sum(1) - played.sum((1, 2)), 0, None) / 25
    g[:, G_ROLLED] = float(ctx.rolled)
    g[:, G_PLAYED] = np.where(ctx.played_development | (played_line.sum(1) > 0) | (knights_line > 0), 1.0, 0.0)
    bought = np.asarray(ctx.bought, dtype=np.float64)[None, :] + bought_line
    g[:, G_BOUGHT] = bought.sum(1)
    g[:, G_PLAYABLE:G_PLAYABLE + 4] = np.clip(own[:, 1:5] - bought[:, 1:5], 0, None)
    if ctx.phase in PHASES:
        g[:, G_PHASE + PHASES.index(ctx.phase)] = 1.0
    g[:, G_FREE] = ctx.free_roads / 2
    if ctx.offer is not None:
        proposer, recipient, give, want = ctx.offer
        g[:, G_PROPOSER + proposer] = 1.0
        g[:, G_RECIPIENT + recipient] = 1.0
        g[:, G_GIVE:G_GIVE + 5] = np.asarray(give, dtype=np.float64) / 19
        g[:, G_WANT:G_WANT + 5] = np.asarray(want, dtype=np.float64) / 19
    return out


def belief_share(pool):
    """[n, 5] share of each ``CARDS`` type in the unseen pool [n, 5] (zeros for an empty pool)."""
    import numpy as np
    pool = np.asarray(pool, dtype=np.float64)
    total = pool.sum(1, keepdims=True)
    return np.divide(pool, total, out=np.zeros_like(pool), where=total > 0)


def p_any_vp(pool, held):
    """[n, k] P(at least one victory-point card among ``held`` [n, k] cards drawn without replacement from the
    unseen pool [n, 5]): 1 - prod_{i < h} (U - K - i) / (U - i), U the pool size and K its victory points. A count
    above U - K forces a victory point (probability 1); no held cards or no unseen victory points give 0."""
    import numpy as np
    pool = np.asarray(pool, dtype=np.float64)
    held = np.asarray(held, dtype=np.float64)
    u = pool.sum(1)[:, None]
    k = pool[:, 0][:, None]
    none = np.ones_like(held)
    for i in range(int(held.max(initial=0))):
        step = np.divide(np.clip(u - k - i, 0, None), u - i, out=np.zeros_like(none), where=u - i > 0)
        none = np.where(held > i, none * step, none)
    return np.where(k > 0, 1.0 - none, 0.0)


def encode_v3(view, world):
    """Encoder-v3 row (list of floats) for ``view.seat``; ``world`` is the planner's card-counted world, as v2."""
    _check_board(view.board)
    return extend([encode(view, world)], context(view))[0].tolist()


class V3Rows:
    """Root-bound v2 -> v3 row mapping for a planner that scores v2 afterstate rows of one decision.

    ``seat`` None (or the view's seat): rows from our own perspective, bound to our root cards (``end_turn_context``).
    Another ``seat``: rows the planner encoded from that seat's perspective (``encode_world(world, seat)``, its hand
    our counted estimate and its development cards placeholders); the public card history is rotated to that seat,
    and its own-card columns are read off each row as they stand (no root to diff against, nothing bought this turn
    as far as public information goes)."""

    def __init__(self, view, seat=None):
        ctx = context(view)
        if seat is None or seat == view.seat:
            me = view.players[view.seat]
            own = [0] * 5
            for card in me.development or ():
                own[CARDS.index(card)] += 1
            self.ctx = end_turn_context(ctx, own, me.knights)
            return
        shift = (seat - view.seat) & 3
        played = tuple(ctx.played[(k + shift) & 3] for k in range(4))
        self.ctx = replace(ctx, played=played, phase='actions', rolled=True, free_roads=0, offer=None,
                           pending_vertex=None, bought=(0,) * 5, root_own=None, root_knights=None)

    def __call__(self, rows):
        return extend(rows, self.ctx)


# ----------------------------------------------------------------------------------------------- symmetries
def symmetry_permutations(board):
    """The 12 hex symmetries as index permutations of a v3 row: v2's permutations on the first 1,324 columns, and
    the same vertex and edge maps (read off v2's permutation) on the new vertex and edge blocks."""
    from catan_ai.encoding import EDGE_BLOCK, VERTEX_BLOCK, symmetry_permutations as v2_perms
    out = []
    for p2 in v2_perms(board):
        perm = list(p2) + list(range(V2_WIDTH, WIDTH))
        for w in range(N_VERTICES):
            old = (p2[V0 + w * VERTEX_BLOCK] - V0) // VERTEX_BLOCK
            for j in range(VX):
                perm[XV0 + w * VX + j] = XV0 + old * VX + j
        for w in range(N_EDGES):
            old = (p2[E0 + w * EDGE_BLOCK] - E0) // EDGE_BLOCK
            for j in range(EX):
                perm[XE0 + w * EX + j] = XE0 + old * EX + j
        out.append(perm)
    return out


# ----------------------------------------------------------------------------------------------- tokenization
def token_index(board=None):
    """(tile [19][158], player [4][36], global [61]) flat v3 column indices of each tiles-transformer token.

    Tile token = the v2 tile token (tile block, its 6 corner vertex blocks, its 6 side edge blocks; corners
    counterclockwise from the tile centre as ``tiles_value.tile_geometry``) + the 6 corners' new vertex columns +
    the 6 sides' new edge columns. Player token k = v2 player block k + new player block k. Global = v2 global +
    new global."""
    from catan_ai.tiles_value import tile_geometry, tile_index as v2_tile_index
    from catan_ai.engine import Game
    board = board if board is not None else Game.new(list('abcd'), 0).board
    tiles = []
    for row, (corners, sides) in zip(v2_tile_index(board), tile_geometry(board)):
        row = list(row)
        for v in corners:
            row += range(XV0 + v * VX, XV0 + (v + 1) * VX)
        for e in sides:
            row += range(XE0 + e * EX, XE0 + (e + 1) * EX)
        tiles.append(row)
    players = [list(range(P0 + k * 27, P0 + (k + 1) * 27)) + list(range(XP0 + k * PX, XP0 + (k + 1) * PX))
               for k in range(N_PLAYERS)]
    glob = list(range(G0, V2_WIDTH)) + list(range(XG0, WIDTH))
    return tiles, players, glob
