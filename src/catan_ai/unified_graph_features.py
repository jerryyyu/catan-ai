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


def topology(board):
    """The engine's base-board incidence layout, independent of terrain and numbers."""
    return tuple(tile.vertices for tile in board.tiles), tuple(board.edges)


def graph_features(view):
    """A public board graph plus the observer's private hand and development cards."""
    rows = [[0.0] * FEATURES for _ in range(GLOBAL + 1)]
    static_features(view.board, rows)
    for index in range(len(view.board.tiles)):
        rows[index][7] = index == view.robber_tile
    return dynamic_features(view, rows, {edge: index for index, edge in enumerate(view.board.edges)})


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
    for offset in range(PLAYERS):
        player = view.players[(view.seat + offset) % PLAYERS]
        for buildings, kind in ((player.settlements, 4), (player.cities, 5)):
            for vertex in buildings:
                row = rows[VERTEX_START + vertex]
                row[offset] = row[kind] = 1
        for edge in player.roads:
            rows[EDGE_START + edge_ids[edge]][offset] = 1
        row = rows[PLAYER_START + offset]
        row[offset] = 1
        row[4:8] = [player.resource_count / 20, player.development_count / 8,
                    player.public_points / 10, player.knights / 5]
        if offset == 0:
            row[8:13] = [player.resources[resource] / 10 for resource in RESOURCES]
            row[13:18] = [player.development.count(card) / 5 for card in CARDS]

    row = rows[GLOBAL]
    if view.phase == 'finished':
        row[34] = 1
    else:
        row[PHASES.index(view.phase)] = 1
    row[9:14] = [view.turn / 100, (view.rolled or 0) / 12, view.setup_index / 8,
                 float(view.played_development), view.free_roads / 2]
    row[14:18] = [float(view.trade_offer is not None), sum(view.discard_remaining.values()) / 20,
                  float(view.longest_road_holder == view.seat), float(view.largest_army_holder == view.seat)]
    row[18:23] = [view.rates[resource] / 4 for resource in RESOURCES]
    if view.trade_offer is not None:
        offer = view.trade_offer
        row[23:28] = [offer['give'].get(resource.value, 0) / 5 for resource in RESOURCES]
        row[28:33] = [offer['receive'].get(resource.value, 0) / 5 for resource in RESOURCES]
        row[33] = (offer['owner'] - view.seat) % PLAYERS / (PLAYERS - 1)
    return rows


def legal_action_features(view):
    """Encode engine-listed actions. The leading index selects the action's graph node."""
    edge_ids = {edge: index for index, edge in enumerate(view.board.edges)}
    features = []
    for action in view.actions:
        kind = action['type']
        node = GLOBAL
        if 'vertex' in action:
            node = VERTEX_START + action['vertex']
        elif 'edge' in action:
            node = EDGE_START + edge_ids[tuple(action['edge'])]
        elif 'tile' in action:
            node = action['tile']
        elif 'victim' in action:
            node = PLAYER_START + (action['victim'] - view.seat) % PLAYERS
        if kind == 'bank_trade':
            resources = [action['give'], action['receive']]
        elif 'resource' in action:
            resources = [action['resource']]
        else:
            resources = action.get('resources', ())
        first, second = ([RESOURCE_ID[resource] for resource in resources] + [0, 0])[:2]
        card = 1 + CARDS.index(action['card']) if 'card' in action else 0
        features.append((node, ACTION_TYPES.index(kind), first, second, card))
    return features


def decision_inputs(view, public_events):
    return {
        'graph': graph_features(view),
        'history': history_ids(public_events, view.seat),
        'actions': legal_action_features(view),
    }
