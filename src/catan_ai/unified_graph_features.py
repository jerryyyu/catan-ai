"""Actor-observation features for both T13 encoders. Torch-free."""

from .engine import RESOURCES
from .unified_history import history_ids


HEXES, VERTICES, EDGES, PLAYERS = 19, 54, 72, 4
VERTEX_START = HEXES
EDGE_START = VERTEX_START + VERTICES
PLAYER_START = EDGE_START + EDGES
GLOBAL = PLAYER_START + PLAYERS
FEATURES = 35
ACTION_TYPES = (
    'roll', 'end_turn', 'build_settlement', 'build_city', 'build_road',
    'buy_development', 'play_development', 'bank_trade', 'discard',
    'move_robber', 'steal', 'accept_trade', 'reject_trade',
)
CARDS = ('knight', 'road_building', 'monopoly', 'year_of_plenty', 'victory_point')
PHASES = ('setup_settlement', 'setup_road', 'roll', 'actions', 'trade_response',
          'free_roads', 'discard', 'steal', 'robber')
RESOURCE_ID = {resource.value: index + 1 for index, resource in enumerate(RESOURCES)}
DETERMINISTIC_PLAN_ACTIONS = frozenset({'build_settlement', 'build_city', 'build_road', 'bank_trade'})

_ACTION_TYPE_INDEX = {kind: index for index, kind in enumerate(ACTION_TYPES)}
_CARD_INDEX = {card: index for index, card in enumerate(CARDS)}
_PHASE_INDEX = {phase: index for index, phase in enumerate(PHASES)}
_R0, _R1, _R2, _R3, _R4 = RESOURCES
_RN0, _RN1, _RN2, _RN3, _RN4 = (resource.value for resource in RESOURCES)
_BOARD_CACHE: dict[int, tuple] = {}


def _board_cache(board):
    key = id(board)
    hit = _BOARD_CACHE.get(key)
    if hit is not None and hit[0] is board:
        return hit
    template = [[0.0] * FEATURES for _ in range(GLOBAL + 1)]
    static_features(board, template)
    for index in range(len(board.tiles)):
        template[index][7] = False
    edge_ids = {edge: index for index, edge in enumerate(board.edges)}
    if len(_BOARD_CACHE) > 256:
        _BOARD_CACHE.clear()
    entry = (board, template, edge_ids)
    _BOARD_CACHE[key] = entry
    return entry


def topology(board):
    """The engine's base-board incidence layout, independent of terrain and numbers."""
    return tuple(tile.vertices for tile in board.tiles), tuple(board.edges)


def graph_features(view):
    """A public board graph plus the observer's private hand and development cards."""
    _, template, edge_ids = _board_cache(view.board)
    rows = [row.copy() for row in template]
    robber = view.robber_tile
    if robber is not None and 0 <= robber < len(view.board.tiles):
        rows[robber][7] = True
    return dynamic_features(view, rows, edge_ids)


def static_features(board, rows):
    """Fill terrain, number and port cells of an empty graph."""
    for index, tile in enumerate(board.tiles):
        row = rows[index]
        row[RESOURCE_ID.get(tile.resource, 0)] = 1
        row[6] = (tile.number or 0) / 12

    for vertices, resource in board.ports:
        for vertex in vertices:
            rows[VERTEX_START + vertex][6 + RESOURCE_ID.get(resource, 0)] = 1


def dynamic_features(view, rows, edge_ids):
    """Fill actor-relative pieces, players and global features on a fresh board copy."""
    seat = view.seat
    players = view.players
    for offset in range(PLAYERS):
        player = players[(seat + offset) & 3]
        for vertex in player.settlements:
            row = rows[VERTEX_START + vertex]
            row[offset] = row[4] = 1
        for vertex in player.cities:
            row = rows[VERTEX_START + vertex]
            row[offset] = row[5] = 1
        for edge in player.roads:
            rows[EDGE_START + edge_ids[edge]][offset] = 1
        row = rows[PLAYER_START + offset]
        row[offset] = 1
        row[4] = player.resource_count / 20
        row[5] = player.development_count / 8
        row[6] = player.public_points / 10
        row[7] = player.knights / 5
        if offset == 0:
            res = player.resources
            row[8] = res[_R0] / 10
            row[9] = res[_R1] / 10
            row[10] = res[_R2] / 10
            row[11] = res[_R3] / 10
            row[12] = res[_R4] / 10
            dev = player.development
            if dev:
                c0 = c1 = c2 = c3 = c4 = 0
                for card in dev:
                    idx = _CARD_INDEX.get(card)
                    if idx == 0:
                        c0 += 1
                    elif idx == 1:
                        c1 += 1
                    elif idx == 2:
                        c2 += 1
                    elif idx == 3:
                        c3 += 1
                    elif idx == 4:
                        c4 += 1
                row[13] = c0 / 5
                row[14] = c1 / 5
                row[15] = c2 / 5
                row[16] = c3 / 5
                row[17] = c4 / 5

    row = rows[GLOBAL]
    phase = view.phase
    if phase == 'finished':
        row[34] = 1
    else:
        row[_PHASE_INDEX[phase]] = 1
    row[9] = view.turn / 100
    row[10] = (view.rolled or 0) / 12
    row[11] = view.setup_index / 8
    row[12] = float(view.played_development)
    row[13] = view.free_roads / 2
    discard_rem = view.discard_remaining
    row[14] = float(view.trade_offer is not None)
    row[15] = (sum(discard_rem.values()) if discard_rem else 0) / 20
    row[16] = float(view.longest_road_holder == seat)
    row[17] = float(view.largest_army_holder == seat)
    rates = view.rates
    row[18] = rates[_R0] / 4
    row[19] = rates[_R1] / 4
    row[20] = rates[_R2] / 4
    row[21] = rates[_R3] / 4
    row[22] = rates[_R4] / 4
    if view.trade_offer is not None:
        offer = view.trade_offer
        give = offer['give']
        recv = offer['receive']
        row[23] = give.get(_RN0, 0) / 5
        row[24] = give.get(_RN1, 0) / 5
        row[25] = give.get(_RN2, 0) / 5
        row[26] = give.get(_RN3, 0) / 5
        row[27] = give.get(_RN4, 0) / 5
        row[28] = recv.get(_RN0, 0) / 5
        row[29] = recv.get(_RN1, 0) / 5
        row[30] = recv.get(_RN2, 0) / 5
        row[31] = recv.get(_RN3, 0) / 5
        row[32] = recv.get(_RN4, 0) / 5
        row[33] = (offer['owner'] - seat) % PLAYERS / (PLAYERS - 1)
    return rows


def legal_action_features(view):
    """Encode engine-listed actions. The leading index selects the action's graph node."""
    edge_ids = _board_cache(view.board)[2]
    seat = view.seat
    features = []
    for action in view.actions:
        kind = action['type']
        if 'vertex' in action:
            node = VERTEX_START + action['vertex']
        elif 'edge' in action:
            node = EDGE_START + edge_ids[tuple(action['edge'])]
        elif 'tile' in action:
            node = action['tile']
        elif 'victim' in action:
            node = PLAYER_START + (action['victim'] - seat) % PLAYERS
        else:
            node = GLOBAL
        if kind == 'bank_trade':
            first = RESOURCE_ID[action['give']]
            second = RESOURCE_ID[action['receive']]
        elif 'resource' in action:
            first = RESOURCE_ID[action['resource']]
            second = 0
        else:
            resources = action.get('resources')
            if not resources:
                first = second = 0
            elif len(resources) == 1:
                first = RESOURCE_ID[resources[0]]
                second = 0
            else:
                first = RESOURCE_ID[resources[0]]
                second = RESOURCE_ID[resources[1]]
        card = 1 + _CARD_INDEX[action['card']] if 'card' in action else 0
        features.append((node, _ACTION_TYPE_INDEX[kind], first, second, card))
    return features


def decision_inputs(view, public_events):
    return {
        'graph': graph_features(view),
        'history': history_ids(public_events, view.seat),
        'actions': legal_action_features(view),
    }
