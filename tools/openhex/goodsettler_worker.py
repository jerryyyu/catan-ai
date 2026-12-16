"""GoodSettler worker: runs in the isolated GoodSettler environment (``runs/external/good-settler/.venv``).

Protocol: one JSON request per stdin line, one JSON reply per stdout line (``{"result": ...}`` or ``{"error"}``).

* ``{"op": "probe"}`` -> the pinned identity (weights and native library hashes, library versions, threads).
* ``{"op": "decide", "id", "color", "view", "board", "mode", "trade_id"}`` -> ``{"action", "gs", "fallbacks",
  "forced", "upstream_ms"}``: the seat's next OpenHex action, carrying the GRU of game ``id``.
* ``{"op": "replay", "id", "color", "view", "board", "mode", "trade_id", "logged"}`` -> the prediction from a
  copy of the GRU, then the GRU advanced along the logged action (teacher forcing). Fidelity only.
* ``{"op": "close", "id"}`` forgets a game.

``board`` is required on a game's first request only (the worker keeps the board map per ``id``); the seat sends it
once. Speed changes are decision-identical: tests/test_openhex_gs_speed.py pins pre-change action-log hashes.

The view is the seat's filtered ``GET /state`` (``filter_state_for_player``) and the board the static
``GET /board``; nothing else is read. The view is mirrored into GoodSettler's own engine state (its C++ ``GameState``
through ``goodsettler.engine.Game.from_bytes``), so the legal mask and the 1084-float observation come from
GoodSettler's code. Opponent hands are placeholders that only respect the public hand sizes (the observation never
reads them; the mask reads only hand sizes), opponent development cards are counts only, and the development deck by
type is the public expectation (standard deck minus public plays and our own cards, spread over the deck and the
opponents' unseen cards).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from goodsettler import topology as T
from goodsettler.engine import _library_path
from goodsettler.engine import (FLAG_DISCARD, FLAG_MOVE_ROBBER, FLAG_NONE, FLAG_PLACE_ROAD, FLAG_STEAL,
                                FLAG_TRADE_PENDING, NO_PLAYER, PHASE_MAIN, PHASE_SETUP_1, PHASE_SETUP_2, Game)
from goodsettler.model import load_model
from goodsettler.rules import OnlineRules

torch.set_num_threads(1)

RES = ('brick', 'wood', 'sheep', 'wheat', 'ore')                     # GoodSettler resource order, OpenHex names
DEV = ('knight', 'victoryPoint', 'roadBuilding', 'yearOfPlenty', 'monopoly')
STANDARD_DEV = (14, 5, 2, 2, 2)
TERRAIN = {'hills': 0, 'forest': 1, 'pasture': 2, 'fields': 3, 'mountains': 4, 'desert': 5}
S3 = math.sqrt(3)

SETTLE, CITY, ROAD, ROLL, END, DISCARD, ROBBER, STEAL, BANK = 0, 54, 108, 180, 181, 182, 187, 206, 210
BUY, KNIGHT, RB, YOP, MONO, GIVE, WANT, OPEN, ACCEPT, DECLINE, CONFIRM, CANCEL = (
    235, 236, 237, 238, 263, 268, 273, 278, 279, 280, 281, 285)


# ------------------------------------------------------------------------------------------------ board geometry
def _key(p):
    return (round(p[0], 3) + 0.0, round(p[1], 3) + 0.0)


def _gs_geometry():
    """GoodSettler's hex centres and node positions (pointy-top, rows 3-4-5-4-3, y down)."""
    hexes = [(S3 * (c - (n - 1) / 2), 1.5 * (r - 2)) for r, n in enumerate((3, 4, 5, 4, 3)) for c in range(n)]
    offsets = [(-S3 / 2, -.5), (0, -1), (S3 / 2, -.5), (-S3 / 2, .5), (0, 1), (S3 / 2, .5)]
    nodes = {}
    for h, ns in enumerate(T.HEX_TO_NODE):        # HEX_TO_NODE order: upper-left, top, upper-right, lower-left, ...
        for n, (dx, dy) in zip(ns, offsets):
            nodes[n] = (hexes[h][0] + dx, hexes[h][1] + dy)
    return {_key(p): h for h, p in enumerate(hexes)}, {_key(p): n for n, p in nodes.items()}


GS_HEX, GS_NODE = _gs_geometry()
GS_EDGE = {frozenset(e): i for i, e in enumerate(T.EDGE_TO_NODE)}
GS_PORT = {frozenset(p): i for i, p in enumerate(T.PORT_TO_NODE)}


def cube(p):
    return int(p['x']), int(p['y']), int(p['z'])


def hex_xy(h):
    return S3 * (h[0] + h[1] / 2), 1.5 * h[1]


def vertex_xy(v):
    x, y, z = v
    hs = ([(x - 1, y, z), (x, y - 1, z), (x, y, z - 1)] if sum(v) == 1
          else [(x - 1, y, z - 1), (x - 1, y - 1, z), (x, y - 1, z - 1)])
    pts = [hex_xy(h) for h in hs]
    return sum(p[0] for p in pts) / 3, sum(p[1] for p in pts) / 3


class BoardMap:
    """OpenHex cube coordinates <-> GoodSettler indices (identity orientation: OpenHex rows are GoodSettler rows)."""

    def __init__(self, board):
        tiles = board['tiles']
        self.hex = {}
        layout = np.zeros(47, dtype=np.uint8)
        for t in tiles:
            c = cube(t.get('hex') or t.get('location'))
            h = GS_HEX[_key(hex_xy(c))]
            self.hex[c] = h
            layout[h] = TERRAIN[t['terrain']]
            layout[19 + h] = int(t.get('number') or 0)
        if len(self.hex) != 19:
            raise ValueError('not a 19-hex base board')
        self.node = {}
        for c in self.hex:
            x, y, z = c
            for v in [(x + 1, y, z + 1), (x + 1, y, z), (x + 1, y + 1, z), (x, y + 1, z), (x, y + 1, z + 1),
                      (x, y, z + 1)]:
                self.node[v] = GS_NODE[_key(vertex_xy(v))]
        if len(set(self.node.values())) != 54:
            raise ValueError('vertex mapping is not 1:1')
        self.node_cube = {n: v for v, n in self.node.items()}
        self.edge_cube = {i: (self.node_cube[a], self.node_cube[b]) for i, (a, b) in enumerate(T.EDGE_TO_NODE)}
        self.port_nodes = {}
        for p in board['ports']:
            vs = p.get('edge') or p.get('vertices')
            nodes = frozenset(self.node[cube(v)] for v in vs)
            slot = GS_PORT[nodes]
            kind = 5 if int(p.get('rate', 3)) == 3 or not p.get('resource') else RES.index(p['resource'])
            layout[38 + slot] = kind
            for n in nodes:
                self.port_nodes[n] = kind
        if len({GS_PORT[frozenset(self.node[cube(v)] for v in (p.get('edge') or p.get('vertices')))]
                for p in board['ports']}) != 9:
            raise ValueError('ports do not land on the 9 GoodSettler harbours')
        self.layout = layout.tobytes()

    def edge(self, pair):
        return GS_EDGE[frozenset(self.node[cube(v)] for v in pair)]

    def vpoint(self, n):
        x, y, z = self.node_cube[n]
        return {'x': x, 'y': y, 'z': z}

    def epoints(self, e):
        return [self.vpoint(n) for n in T.EDGE_TO_NODE[e]]

    def hpoint(self, h):
        c = next(k for k, v in self.hex.items() if v == h)
        return {'x': c[0], 'y': c[1], 'z': c[2]}


# ------------------------------------------------------------------------------------------------ mirror
def _counts(m):
    return [int((m or {}).get(r, 0)) for r in RES]


def _apportion(weights, total):
    """Integers summing to ``total`` proportional to ``weights`` (largest remainder, ties by index)."""
    s = sum(weights)
    if total <= 0 or s <= 0:
        return [0] * len(weights)
    raw = [w * total / s for w in weights]
    out = [int(math.floor(x)) for x in raw]
    for i in sorted(range(len(raw)), key=lambda i: (-(raw[i] - out[i]), i))[:total - sum(out)]:
        out[i] += 1
    return out


def public_vp(view, color):
    b = view['board']
    vp = sum(1 for s in b.get('settlements') or [] if s['player'] == color)
    vp += 2 * sum(1 for c in b.get('cities') or [] if c['player'] == color)
    vp += 2 * (view.get('longestRoadPlayer') == color) + 2 * (view.get('largestArmyPlayer') == color)
    return vp


def mirror(view, bmap: BoardMap, me: str, *, mode='turn', trade=None, compose_count=0):
    """GoodSettler ``Game`` equal to the seat-visible OpenHex view, with ``me`` to act."""
    order = list(view['turnOrder'])
    seat = {c: i for i, c in enumerate(order)}
    i_me = seat[me]
    g = Game.from_bytes(bytes(384), bmap.layout)
    st, O = g._state, g.O

    def put(field, values, at=0):
        o = O[field] + at
        st[o:o + len(values)] = values

    players = {p['color']: p for p in view['players']}
    board = view['board']
    node = [0] * 54
    for kind, lvl in (('settlements', 1), ('cities', 2)):
        for b in board.get(kind) or []:
            node[bmap.node[cube(b['vertex'])]] = lvl | (seat[b['player']] << 2)
    edge = [NO_PLAYER] * 72
    for r in board.get('roads') or []:
        edge[bmap.edge(r['edge'])] = seat[r['player']]
    put('node', node)
    put('edge', edge)
    put('robber_hex', [bmap.hex[cube(board['robberHex'])]])
    dice = view.get('dice')
    put('dice_roll', [int(dice['die1']) + int(dice['die2']) if dice else 0])
    setup = bool(view.get('isSetupPhase'))
    turn = 0 if setup else max(int(view.get('turnNumber') or 1) - 1, 0)
    st[O['turn_count']:O['turn_count'] + 2] = np.frombuffer(np.uint16(min(turn, 65535)).tobytes(), dtype=np.uint8)
    put('trade_compose_count', [min(int(compose_count), 255)])
    pending = view.get('pendingAction') or {}
    kind = pending.get('type')
    current = view['currentPlayer']
    n_settle = {c: sum(1 for s in board.get('settlements') or [] if s['player'] == c) for c in order}
    n_city = {c: sum(1 for s in board.get('cities') or [] if s['player'] == c) for c in order}
    n_road = {c: sum(1 for r in board.get('roads') or [] if r['player'] == c) for c in order}
    if setup:
        placed = sum(n_settle.values())
        if kind == 'placeInitialRoad':
            phase = PHASE_SETUP_1 if n_settle[current] == 1 else PHASE_SETUP_2
        else:
            phase = PHASE_SETUP_1 if placed < 4 else PHASE_SETUP_2
    else:
        phase = PHASE_MAIN
    flag = {'discardResources': FLAG_DISCARD, 'moveRobber': FLAG_MOVE_ROBBER, 'stealFromPlayer': FLAG_STEAL,
            'placeFreeRoad': FLAG_PLACE_ROAD}.get(kind, FLAG_NONE)
    if mode in ('respond', 'confirm'):
        flag = FLAG_TRADE_PENDING
    put('phase', [phase])
    put('flag', [flag])
    put('start_player', [0])
    mine = players[me]
    hand_me = _counts(mine.get('hand'))
    dev_held = [int((mine.get('devCards') or {}).get(d, 0)) for d in DEV]
    dev_new = [int((mine.get('devCardsBoughtThisTurn') or {}).get(d, 0)) for d in DEV]
    handsize = {c: (sum(hand_me) if c == me else int(players[c].get('handSize', 0))) for c in order}
    for c in order:
        i = seat[c]
        if c == me:
            res = hand_me
        else:   # placeholder cards: only the public hand size is real (unread by the observation)
            res = _apportion([1] * 5, handsize[c])
            if trade is not None and mode == 'confirm' and c in (trade.get('accepting') or []):
                want = _counts(trade['requesting'])
                if sum(want) <= handsize[c]:
                    res = [w + x for w, x in zip(want, _apportion([1] * 5, handsize[c] - sum(want)))]
        put('player_resources', res, 5 * i)
    playable = [dev_held[k] - (dev_new[k] if k != 1 else 0) for k in range(5)]
    put('player_dev', playable, 5 * i_me)
    put('player_dev_bought_this_turn', [dev_new[k] if k != 1 else 0 for k in range(5)], 5 * i_me)
    pvp = {c: public_vp(view, c) for c in order}
    put('player_vp', [pvp[c] + (dev_held[1] if c == me else 0) for c in order])
    ports = [0] * 4
    for kind_name in ('settlements', 'cities'):
        for b in board.get(kind_name) or []:
            n = bmap.node[cube(b['vertex'])]
            if n in bmap.port_nodes:
                ports[seat[b['player']]] |= 1 << bmap.port_nodes[n]
    put('player_ports', ports)
    put('player_knights_played', [int(players[c].get('knightsPlayed', 0)) for c in order])
    put('player_road_length', [int(players[c].get('longestRoadLength', 0)) for c in order])
    put('player_settlement_count', [5 - n_settle[c] for c in order])
    put('player_city_count', [4 - n_city[c] for c in order])
    put('player_road_count', [15 - n_road[c] for c in order])
    put('longest_road_owner', [seat.get(view.get('longestRoadPlayer'), NO_PLAYER)])
    put('largest_army_owner', [seat.get(view.get('largestArmyPlayer'), NO_PLAYER)])
    put('dev_card_played', [int(bool(view.get('playedDevCardThisTurn')))])
    actor = current
    if mode == 'respond':
        actor = me
    put('current_player', [seat[actor]])
    put('discarding_player', [i_me if kind == 'discardResources' else 0])
    put('free_roads_remaining', [int(pending.get('remaining') or 0) if kind == 'placeFreeRoad' else 0])
    put('player_handsize', [min(handsize[c], 255) for c in order])
    put('player_total_dev', [(sum(dev_held) if c == me else int(players[c].get('devCardCount', 0))) for c in order])
    put('player_vp_without_dev', [pvp[c] for c in order])
    owed = pending.get('players') or {} if kind == 'discardResources' else {}
    put('player_discard_remaining', [int(owed.get(c, 0)) for c in order])
    put('bank', _counts(view.get('bank')))
    remaining = int((view.get('devCardDeck') or {}).get('remaining', 0))
    played = [sum(int((players[c].get('playedDevCards') or {}).get(d, 0)) for c in order) for d in DEV]
    unseen = [max(STANDARD_DEV[k] - played[k] - dev_held[k], 0) for k in range(5)]
    put('dev_deck', _apportion(unseen, remaining) if sum(unseen) else [0] * 5)
    if trade is not None:
        put('trade_give', _counts(trade['offering']))
        put('trade_want', _counts(trade['requesting']))
        proposer = seat[trade['proposer']]
        resp = 0
        for c in order:
            v = 3 if seat[c] == proposer else (1 if c in (trade.get('accepting') or []) else
                                              2 if c in (trade.get('rejected') or []) or mode == 'confirm' else 0)
            resp |= v << (2 * seat[c])
        put('trade_response', [resp])
        put('trade_proposer', [proposer])
        put('trade_turn_owner', [seat[current]])
    else:
        put('trade_proposer', [NO_PLAYER])
        put('trade_turn_owner', [NO_PLAYER])
    # road component per player (OpenHex semantics: own buildings, and own road ends not under an enemy building)
    member = [0] * 4
    for n in range(54):
        if node[n]:
            member[node[n] >> 2] |= 1 << n
    for e, p in enumerate(edge):
        if p == NO_PLAYER:
            continue
        for n in T.EDGE_TO_NODE[e]:
            if not node[n] or (node[n] >> 2) == p:
                member[p] |= 1 << n
    st[O['road_node_member']:O['road_node_member'] + 32] = np.frombuffer(
        np.array(member, dtype=np.uint64).tobytes(), dtype=np.uint8)
    refresh_mask(g)
    return g, i_me, seat


def refresh_mask(g):
    words = np.zeros(5, dtype=np.uint64)
    g._lib.lib.gs_mask(g._state.ctypes.data, g._board.ctypes.data, words.ctypes.data)
    o = g.O['action_mask']
    g._state[o:o + 40] = np.frombuffer(words.tobytes(), dtype=np.uint8)


# ------------------------------------------------------------------------------------------------ policy
class _BoardAttention(torch.overrides.TorchFunctionMode):
    """Trace the pinned, finite batch-one board attention without safe-softmax scans.

    The learned relative bias never masks a token. Match CPU math SDPA's split
    scale and operation order. Changing the mask layout on SDPA itself can
    dispatch a different kernel and change logits. Only intercept during trace.
    """
    calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is not torch.nn.functional.scaled_dot_product_attention:
            return func(*args, **(kwargs or {}))
        if len(args) != 3 or set(kwargs or {}) != {'attn_mask'}:
            raise RuntimeError('unexpected GoodSettler attention signature')
        q, k, v = args
        bias = kwargs['attn_mask']
        if (any(tuple(t.shape) != (1, 6, 78, 32) for t in args)
                or tuple(bias.shape) != (1, 6, 78, 78)
                or any(t.dtype != torch.float32 or t.device.type != 'cpu' for t in (*args, bias))
                or not torch.isfinite(bias).all()):
            raise RuntimeError('unexpected GoodSettler attention inputs')
        self.calls += 1
        scale = 32 ** -0.25
        scores = (q * scale) @ (k.transpose(-2, -1) * scale)
        return torch.softmax(scores.add_(bias.contiguous()), dim=-1) @ v


class Policy:
    """The pinned network. By default its batch-1 forward runs as a TorchScript trace of the same module: the same
    aten kernels in the same order without per-module Python dispatch. The forward has no data-dependent control
    flow (its branches read only shapes and the fixed config), and start-up refuses a trace whose outputs differ
    bitwise from eager on seeded probe inputs carried through the GRU. ``GOODSETTLER_TRACE=0`` runs eager.
    ``GOODSETTLER_BOARD_ATTENTION=1`` opts into a frozen trace with explicit CPU attention for offline use."""

    def __init__(self, weights: Path, traced: bool | None = None):
        self.net = load_model(str(weights)).eval()
        self.forward = self.net
        if traced is None:
            traced = os.environ.get('GOODSETTLER_TRACE', '1') != '0'
        flag = os.environ.get('GOODSETTLER_BOARD_ATTENTION', '0')
        if flag not in ('0', '1'):
            raise ValueError('GOODSETTLER_BOARD_ATTENTION must be 0 or 1')
        self.board_attention = flag == '1'
        if self.board_attention and not traced:
            raise RuntimeError('board attention requires traced GoodSettler')
        self.traced = False
        if traced:
            self.forward = self._trace()
            self.traced = True

    @torch.inference_mode()
    def _trace(self):
        import warnings
        h0 = self.net.initial_hidden(1)
        gen = torch.Generator().manual_seed(20261216)
        probes = [torch.rand(1, 1084, generator=gen) * 2 for _ in range(16)]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            if self.board_attention:
                with _BoardAttention() as mode:
                    traced = torch.jit.trace(self.net, (probes[0], h0), check_trace=False)
                if mode.calls != 4:
                    raise RuntimeError('expected four GoodSettler attention layers')
                traced = torch.jit.freeze(traced, optimize_numerics=False)
            else:
                traced = torch.jit.trace(self.net, (probes[0], h0), check_trace=False)
        for _ in range(2):          # past the profiling executor's warm-up runs
            he = ht = h0
            for x in probes:
                le, ve, he = self.net(x, he)
                lt, vt, ht = traced(x, ht)
                if not (torch.equal(le, lt) and torch.equal(ve, vt) and torch.equal(he, ht)):
                    raise RuntimeError('traced GoodSettler forward differs from eager')
        return traced

    @torch.inference_mode()
    def logits(self, obs, hidden):
        x = torch.as_tensor(obs, dtype=torch.float32)[None]
        logits, _, h = self.forward(x, hidden)
        return logits[0].numpy().astype(np.float64), h

    def initial(self):
        return self.net.initial_hidden(1)


def openhex_filter(g, view, me, legal, mode, trade):
    """Narrow GoodSettler's mask to moves the OpenHex reference engine accepts (fail closed)."""
    legal = legal.copy()
    flag = int(g._state[g.O['flag']])
    if flag == FLAG_STEAL:
        targets = set((view.get('pendingAction') or {}).get('targets') or [])
        order = view['turnOrder']
        cur = order.index(view['currentPlayer'])
        for k in range(3):
            if order[(cur + k + 1) % 4] not in targets:
                legal[STEAL + k] = False
    if legal[OPEN]:
        give = g._u8('trade_give', 5)
        want = g._u8('trade_want', 5)
        if any(give[r] and want[r] for r in range(5)):
            legal[OPEN] = False
        offer = (dict(zip(RES, give.tolist())), dict(zip(RES, want.tolist())))
        for t in view.get('trades') or []:
            if t['proposer'] == me and t.get('counterTo') is None:
                if ({r: n for r, n in offer[0].items() if n} == {r: n for r, n in t['offering'].items() if n}
                        and {r: n for r, n in offer[1].items() if n} == {r: n for r, n in t['requesting'].items() if n}):
                    legal[OPEN] = False
    if mode == 'turn' and (view.get('trades') or []):
        # our own offer still stands: no new composition until it is settled
        if any(t['proposer'] == me for t in view['trades']):
            legal[GIVE:OPEN + 1] = False
    return legal


def choose(logits, legal):
    idx = np.flatnonzero(legal)
    if idx.size == 0:
        raise ValueError('no legal action')
    return int(idx[int(np.argmax(logits[idx]))])


def translate(g, a, view, bmap, me, seat, mode, trade):
    """OpenHex action of one terminal GoodSettler action (None: the action continues inside the mirror)."""
    phase = int(g._state[g.O['phase']])
    flag = int(g._state[g.O['flag']])
    if a < CITY:
        return {'type': 'placeInitialSettlement' if phase != PHASE_MAIN else 'buildSettlement',
                'vertex': bmap.vpoint(a)}
    if a < ROAD:
        return {'type': 'buildCity', 'vertex': bmap.vpoint(a - CITY)}
    if a < ROLL:
        kind = ('placeInitialRoad' if phase != PHASE_MAIN else 'placeFreeRoad' if flag == FLAG_PLACE_ROAD
                else 'buildRoad')
        return {'type': kind, 'vertices': bmap.epoints(a - ROAD)}
    if a == ROLL:
        return {'type': 'rollDice'}
    if a == END:
        return {'type': 'endTurn'}
    if ROBBER <= a < STEAL:
        return {'type': 'moveRobber', 'location': bmap.hpoint(a - ROBBER)}
    if STEAL <= a < BANK:
        order = view['turnOrder']
        return {'type': 'stealFromPlayer', 'target': order[(seat[view['currentPlayer']] + a - STEAL + 1) % 4]}
    if BANK <= a < BUY:
        give, get = divmod(a - BANK, 5)
        ports = int(g._state[g.O['player_ports'] + seat[me]])
        rate = 2 if ports & (1 << give) else 3 if ports & 32 else 4
        return {'type': 'tradeWithBank', 'offering': {RES[give]: rate}, 'requesting': {RES[get]: 1}}
    if a == BUY:
        return {'type': 'buyDevCard'}
    if a == RB:
        return {'type': 'playRoadBuilding'}
    if YOP <= a < MONO:
        r1, r2 = divmod(a - YOP, 5)
        return {'type': 'playYearOfPlenty', 'resources': [RES[r1], RES[r2]]}
    if MONO <= a < GIVE:
        return {'type': 'playMonopoly', 'resource': RES[a - MONO]}
    if a == OPEN:
        give, want = g._u8('trade_give', 5).tolist(), g._u8('trade_want', 5).tolist()
        return {'type': 'proposeTrade', 'offering': {RES[r]: n for r, n in enumerate(give) if n},
                'requesting': {RES[r]: n for r, n in enumerate(want) if n}}
    if a == ACCEPT:
        if trade.get('counterTo') is not None:
            return {'type': 'confirmTrade', 'tradeId': trade['tradeId']}
        return {'type': 'acceptTrade', 'tradeId': trade['tradeId']}
    if a == DECLINE:
        return {'type': 'rejectTrade', 'tradeId': trade['tradeId']}
    if CONFIRM <= a < CANCEL:
        return {'type': 'confirmTrade', 'tradeId': trade['tradeId'], 'partner': view['turnOrder'][a - CONFIRM]}
    if a == CANCEL and flag == FLAG_TRADE_PENDING:
        return {'type': 'cancelTrade', 'tradeId': trade['tradeId']}
    return None


def build_counter(trade, view, me):
    """Counter a declined offer if one more card would newly fund a city or settlement.

    OpenHex allows requests even if the other seat cannot currently pay.
    Never query the proposer's cards. A counter is addressed only to the original proposer.
    """
    if trade.get('counterTo') is not None or public_vp(view, trade['proposer']) >= 8:
        return None
    mine = [t for t in view.get('trades') or [] if t['proposer'] == me]
    if len(mine) >= 2:
        return None
    hand = next(p['hand'] for p in view['players'] if p['color'] == me)
    give = trade['requesting']
    if any(hand.get(r, 0) < n for r, n in give.items()):
        return None
    for cost in ({'wheat': 2, 'ore': 3}, {'wood': 1, 'brick': 1, 'sheep': 1, 'wheat': 1}):
        if all(hand.get(r, 0) >= n for r, n in cost.items()):
            continue
        for extra in RES:
            if give.get(extra):
                continue
            want = dict(trade['offering'])
            want[extra] = want.get(extra, 0) + 1
            if any(hand.get(r, 0) - give.get(r, 0) + want.get(r, 0) < n for r, n in cost.items()):
                continue
            if any(t['offering'] == give and t['requesting'] == want for t in mine):
                continue
            return dict(type='proposeTrade', counterTo=trade['tradeId'], offering=give, requesting=want)
    return None


def counter(policy, g, hidden, trade, view, me, seat):
    """Ask for one extra card if that would make declined terms acceptable.

    Probe alternative terms from the same pre-response GRU, in resource order.
    Use only the proposer's public hand size. Never counter a counter.
    """
    if trade.get('counterTo') is not None or not g.compute_mask()[ACCEPT]:
        return None
    original = trade['offering']
    if sum(original.values()) >= int(g.handsize[seat[trade['proposer']]]):
        return None
    for i, resource in enumerate(RES):
        if trade['requesting'].get(resource):
            continue
        requested = dict(original)
        requested[resource] = requested.get(resource, 0) + 1
        if any(t['proposer'] == me and t['offering'] == trade['requesting'] and t['requesting'] == requested
               for t in view.get('trades') or []):
            continue
        trial = g.copy()
        trial._state[trial.O['trade_give'] + i] += 1
        logits, _ = policy.logits(trial.observation(seat[me]), hidden)
        if logits[ACCEPT] > logits[DECLINE]:
            return dict(type='proposeTrade', counterTo=trade['tradeId'], offering=trade['requesting'],
                        requesting=requested)
    return None


def network_observation(g, seat, rules):
    obs = g.observation(seat)
    if rules is not None and rules.variant == 'uniform':
        # Upstream docs/observation.md, slots 1037..1041, normalized by 25.
        # Keep the public total and remove all type-specific information.
        # g.observation returns a copy, so the engine and mask are untouched.
        deck = obs[1037:1042]
        deck[:] = deck.mean()
    return obs


def rollout(policy, g, hidden, view, bmap, me, seat, mode, trade, pick, rules=None):
    """Play GoodSettler sub-steps in the mirror until one OpenHex action results.

    ``pick(step, logits, legal, gs_legal)`` returns the sub-action (argmax for play, a constrained choice for
    teacher forcing). Returns (OpenHex action, [(sub-action, argmax, n_legal)], hidden, fallbacks)."""
    steps, fallbacks, discard = [], 0, [0] * 5
    i_me = seat[me]
    initial = hidden
    for _ in range(120):
        gs_legal = g.compute_mask()
        legal = openhex_filter(g, view, me, gs_legal, mode, trade)
        obs = network_observation(g, i_me, rules)
        logits, hidden = policy.logits(obs, hidden)
        raw = int(np.argmax(np.where(gs_legal, logits, -np.inf))) if gs_legal.any() else None
        if raw is not None and not legal[raw]:
            fallbacks += 1
        if rules is not None and pick is argmax_pick:
            legal = rules.filter(g, i_me, legal)
            if rules.variant in ('build', 'uniform') and mode == 'respond' and public_vp(view, trade['proposer']) >= 8:
                legal[ACCEPT] = False
        a = pick(len(steps), logits, legal, gs_legal)
        if rules is not None:
            if pick is argmax_pick and not rules.admit(g, i_me, a)[0]:
                legal[a] = False
                a = choose(logits, legal)
            rules.observe(g, i_me, a)
            if a == DECLINE and pick is argmax_pick and rules.variant in ('online', 'build', 'uniform'):
                proposal = (build_counter(trade, view, me) if rules.variant in ('build', 'uniform')
                            else counter(policy, g, initial, trade, view, me, seat))
                if proposal:
                    return proposal, [(a, a, int(legal.sum()))], hidden, fallbacks
        steps.append((a, choose(logits, legal), int(legal.sum())))
        if DISCARD <= a < ROBBER:
            discard[a - DISCARD] += 1
            g.step(a)
            if int(g._state[g.O['player_discard_remaining'] + i_me]) == 0:
                return {'type': 'discardResources',
                        'resources': {RES[r]: n for r, n in enumerate(discard) if n}}, steps, hidden, fallbacks
            continue
        if a == KNIGHT:
            if g.step(a):
                # Taking Largest Army can end the upstream game immediately.
                # OpenHex still needs the robber hex in this atomic action.
                g._state[g.O['phase']] = PHASE_MAIN
                refresh_mask(g)
            continue
        if ROBBER <= a < STEAL and steps[:-1] and steps[-2][0] == KNIGHT:
            return {'type': 'playKnight', 'location': bmap.hpoint(a - ROBBER)}, steps, hidden, fallbacks
        if GIVE <= a < OPEN or (a == CANCEL and int(g._state[g.O['flag']]) == FLAG_NONE):
            g.step(a)
            continue
        return translate(g, a, view, bmap, me, seat, mode, trade), steps, hidden, fallbacks
    raise RuntimeError('GoodSettler did not reach an OpenHex action within 120 sub-steps')


def argmax_pick(step, logits, legal, gs_legal):
    return choose(logits, legal)


def forcing_pick(logged, bmap, seat, view, me):
    """Sub-action choice consistent with the logged OpenHex action (highest-scoring consistent legal sub-action)."""
    t = logged['type']
    state = {'discard': _counts(logged.get('resources')) if t == 'discardResources' else None,
             'give': _counts(logged.get('offering')) if t == 'proposeTrade' else None,
             'want': _counts(logged.get('requesting')) if t == 'proposeTrade' else None,
             'knight': t == 'playKnight'}
    target = logged_gs(logged, bmap, seat, view, me)

    def pick(step, logits, legal, gs_legal):
        cands = []
        if state['discard'] is not None:
            cands = [DISCARD + r for r in range(5) if state['discard'][r]]
        elif state['give'] is not None:
            cands = [GIVE + r for r in range(5) if state['give'][r]] + [WANT + r for r in range(5) if state['want'][r]]
            if not cands:
                cands = [OPEN]
        elif state['knight']:
            cands = [KNIGHT] if step == 0 else [target]
        else:
            cands = [target]
        ok = [a for a in cands if a is not None and gs_legal[a]]
        if not ok:
            raise ForceError(f'logged {t} is not legal in the mirror ({cands})')
        a = max(ok, key=lambda a: logits[a])
        if state['discard'] is not None:
            state['discard'][a - DISCARD] -= 1
        elif state['give'] is not None and a != OPEN:
            side = 'give' if a < WANT else 'want'
            state[side][(a - GIVE) % 5] -= 1
        return a
    return pick


class ForceError(ValueError):
    pass


def logged_gs(logged, bmap, seat, view, me):
    """GoodSettler action id of a single-step logged OpenHex action (None for multi-step ones)."""
    t = logged['type']
    if t in ('placeInitialSettlement', 'buildSettlement'):
        return SETTLE + bmap.node[cube(logged['vertex'])]
    if t == 'buildCity':
        return CITY + bmap.node[cube(logged['vertex'])]
    if t in ('placeInitialRoad', 'buildRoad', 'placeFreeRoad'):
        return ROAD + bmap.edge(logged['vertices'])
    if t == 'rollDice':
        return ROLL
    if t == 'endTurn':
        return END
    if t in ('moveRobber', 'playKnight'):
        return ROBBER + bmap.hex[cube(logged['location'])]
    if t == 'stealFromPlayer':
        return STEAL + (seat[logged['target']] - seat[view['currentPlayer']]) % 4 - 1
    if t == 'tradeWithBank':
        give = next(RES.index(r) for r, n in logged['offering'].items() if n)
        get = next(RES.index(r) for r, n in logged['requesting'].items() if n)
        return BANK + 5 * give + get
    if t == 'buyDevCard':
        return BUY
    if t == 'playRoadBuilding':
        return RB
    if t == 'playYearOfPlenty':
        r = [RES.index(x) for x in logged['resources']]
        return YOP + 5 * r[0] + r[1] if len(r) == 2 else None
    if t == 'playMonopoly':
        return MONO + RES.index(logged['resource'])
    if t == 'acceptTrade':
        return ACCEPT
    if t == 'rejectTrade':
        return DECLINE
    if t == 'confirmTrade':
        return ACCEPT if logged.get('partner') is None else CONFIRM + seat[logged['partner']]
    if t == 'cancelTrade':
        return CANCEL
    return None


def same_action(a, b):
    if a is None or b is None or a['type'] != b['type']:
        return False
    keys = (set(a) | set(b)) - {'type', 'player'}
    norm = {}
    for k in keys:
        va, vb = a.get(k), b.get(k)
        if k in ('offering', 'requesting', 'resources') and (isinstance(va, dict) or isinstance(vb, dict)):
            va = {r: n for r, n in (va or {}).items() if n}
            vb = {r: n for r, n in (vb or {}).items() if n}
        if k == 'resources' and a['type'] == 'discardResources' and isinstance(va, list):
            va, vb = sorted(va), sorted(vb or [])
        if k == 'vertices':
            va = sorted(json.dumps(v, sort_keys=True) for v in va or [])
            vb = sorted(json.dumps(v, sort_keys=True) for v in vb or [])
        norm[k] = va == vb
    return all(norm.values())


# ------------------------------------------------------------------------------------------------ service
class Service:
    def __init__(self, weights: Path, expected_sha: str):
        if hashlib.sha256((weights / 'config.json').read_bytes()).hexdigest() != (
                'f1ebb4b77bf265d2b076b63fabc534e8421b8701242641ded4c5330a8bc9e220'):
            raise RuntimeError('unexpected model config')
        got = hashlib.sha256((weights / 'model.safetensors').read_bytes()).hexdigest()
        if got != expected_sha:
            raise RuntimeError(f'GoodSettler weights sha256 {got} differs from the pin')
        src = weights.parent / 'src/src/goodsettler'
        for file in src.glob('*.py'):
            if file.read_bytes() != (Path(T.__file__).parent / file.name).read_bytes():
                raise RuntimeError(f'installed GoodSettler differs from pin in {file.name}')
        self.sha = got
        self.policy = Policy(weights)
        self.games = {}

    def game(self, gid, board):
        g = self.games.get(gid)
        if g is None:
            if board is None:
                raise ValueError(f'game {gid}: the first request must carry the board')
            g = self.games[gid] = {'map': BoardMap(board), 'hidden': self.policy.initial(), 'turn': None,
                                   'compose': 0}
        return g

    def _setup(self, req):
        st = self.game(req['id'], req.get('board'))
        if req.get('online') and 'rules' not in st:
            st['rules'] = OnlineRules()
            st['rules'].variant = req['online']
        view, me, mode = req['view'], req['color'], req.get('mode', 'turn')
        turn = (view.get('turnNumber'), view.get('currentPlayer'))
        if req.get('memory') == 'action' or (req.get('memory') == 'turn' and turn != st['turn']):
            st['hidden'] = self.policy.initial()
        if turn != st['turn']:
            st['turn'], st['compose'] = turn, 0
        trade = None
        if req.get('trade_id') is not None:
            trade = next(t for t in view.get('trades') or [] if t['tradeId'] == req['trade_id'])
        g, i_me, seat = mirror(view, st['map'], me, mode=mode, trade=trade, compose_count=st['compose'])
        return st, view, me, mode, trade, g, seat

    def decide(self, req):
        started = perf_counter()
        st, view, me, mode, trade, g, seat = self._setup(req)
        forced = int(g.compute_mask().sum()) <= 1
        action, steps, st['hidden'], fallbacks = rollout(self.policy, g, st['hidden'], view, st['map'], me, seat,
                                                         mode, trade, argmax_pick, st.get('rules'))
        st['compose'] += sum(1 for a, _, _ in steps if GIVE <= a <= OPEN)
        return {'action': action, 'gs': [a for a, _, _ in steps], 'fallbacks': fallbacks, 'forced': forced,
                'upstream_ms': (perf_counter() - started) * 1000}

    def trade_probe(self, st, g, i_me):
        """Accept-minus-decline logits, first as seen then adding each resource in turn."""
        variants = [network_observation(g, i_me, st.get('rules'))]
        for r in range(5):
            trial = g.copy()
            trial._state[trial.O['trade_give'] + r] += 1
            variants.append(network_observation(trial, i_me, st.get('rules')))
        return [float(scores[ACCEPT] - scores[DECLINE])
                for scores, _ in (self.policy.logits(obs, st['hidden']) for obs in variants)]

    def replay(self, req):
        st, view, me, mode, trade, g, seat = self._setup(req)
        previous = st['hidden']
        extra = {}
        if req.get('probe') and mode == 'respond' and trade.get('counterTo') is None and g.compute_mask()[ACCEPT]:
            extra.update(margins=self.trade_probe(st, g, seat[me]), trade=trade,
                         proposer_vp=public_vp(view, trade['proposer']), turn=g.turn_count)
        gs_legal = g.compute_mask()
        forced = int(gs_legal.sum()) == 1 or (
            req['logged']['type'] == 'stealFromPlayer' and len(view['pendingAction']['targets']) == 1)
        started = perf_counter()
        pred, psteps, predicted_hidden, fallbacks = rollout(self.policy, g.copy(), st['hidden'], view, st['map'], me, seat,
                                             mode, trade, argmax_pick, copy.deepcopy(st.get('rules')))
        ms = (perf_counter() - started) * 1000
        logged = req['logged']
        # Countering declines the original terms. There is no upstream
        # counter action, so advance the responder GRU once on that offer.
        equivalent = {'type': 'rejectTrade'} if logged.get('counterTo') is not None else logged
        pick = forcing_pick(equivalent, st['map'], seat, view, me)
        try:
            _, fsteps, st['hidden'], _ = rollout(self.policy, g, st['hidden'], view, st['map'], me, seat, mode,
                                                 trade, pick, st.get("rules"))
            force_error = None
        except ForceError as exc:
            fsteps, force_error = [], str(exc)
            # No model action for an OpenHex departure. Preserve the mismatch.
            if logged['type'] != 'leaveGame':
                st['hidden'] = predicted_hidden
        if ((req.get('memory') == 'unforced' and forced)
                or (req.get('memory') == 'own' and me != view['currentPlayer'])):
            st['hidden'] = previous
        st['compose'] += sum(1 for a, _, _ in fsteps if GIVE <= a <= OPEN)
        return {**extra, 'predicted': pred, 'agree': same_action(pred, logged), 'forced': forced, 'fallbacks': fallbacks,
                'pred_gs': [a for a, _, _ in psteps],
                'forced_steps': [[a, best, n] for a, best, n in fsteps], 'force_error': force_error, 'ms': ms}

    def handle(self, req):
        op = req['op']
        if op == 'probe':
            return {'weights_sha256': self.sha, 'threads': torch.get_num_threads(), 'traced': self.policy.traced,
                    'board_attention': self.policy.board_attention,
                    'torch': torch.__version__, 'numpy': np.__version__,
                    'engine_sha256': hashlib.sha256(Path(_library_path()).read_bytes()).hexdigest()}
        if op == 'decide':
            return self.decide(req)
        if op == 'replay':
            return self.replay(req)
        if op == 'close':
            self.games.pop(req['id'], None)
            return True
        raise ValueError(f'unknown op {op!r}')


def main():
    service = Service(Path(sys.argv[1]), sys.argv[2])
    for line in sys.stdin:
        try:
            reply = {'result': service.handle(json.loads(line))}
        except Exception as exc:  # noqa: BLE001 (reported to the seat, which fails the game closed)
            reply = {'error': f'{type(exc).__name__}: {exc}'}
        sys.stdout.write(json.dumps(reply, separators=(',', ':')) + '\n')
        sys.stdout.flush()


if __name__ == '__main__':
    main()
