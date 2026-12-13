"""Check selected teacher labels against stock OpenHex actions, offline only."""
from collections import Counter

from tools.openhex.board import board_map, cube

SIMPLE = {'endTurn': 'END_TURN', 'buyDevCard': 'BUY_DEVELOPMENT_CARD',
          'playRoadBuilding': 'PLAY_ROAD_BUILDING'}
BUILD = {'placeInitialSettlement': 'BUILD_SETTLEMENT', 'buildSettlement': 'BUILD_SETTLEMENT',
         'buildCity': 'BUILD_CITY'}
TRADE = {'proposeTrade', 'acceptTrade', 'rejectTrade', 'withdrawTradeAnswer', 'confirmTrade', 'cancelTrade'}


def counts(resources):
    return dict(Counter(r.lower() for r in resources if r is not None))


def match(labels, action, nodes):
    """Return any deferred robbery victim. Reject unmapped or ambiguous labels."""
    kind = action['type']
    if kind == 'discardResources':
        if (not labels or any(k != 'DISCARD_RESOURCE' or v is None for k, v in labels)
                or counts(v for _, v in labels) != action['resources']):
            raise ValueError('discard mismatch')
        return
    if kind == 'playKnight':
        if not labels or labels[0] != ['PLAY_KNIGHT_CARD', None]:
            raise ValueError('missing knight')
        labels = labels[1:]
        if 'location' not in action and not labels:
            return
        kind = 'moveRobber'
    if len(labels) != 1:
        raise ValueError('unexpected policy count')
    name, value = labels[0]
    if kind in SIMPLE:
        ok = name == SIMPLE[kind] and value is None
    elif kind in BUILD:
        ok = name == BUILD[kind] and nodes[str(value)] == cube(action['vertex'])
    elif kind in ('placeInitialRoad', 'buildRoad', 'placeFreeRoad'):
        ok = (name == 'BUILD_ROAD' and len(value) == 2
              and sorted(nodes[str(i)] for i in value) == sorted(map(cube, action['vertices'])))
    elif kind == 'tradeWithBank':
        ok = (name == 'MARITIME_TRADE' and len(value) == 5 and counts(value[:4]) == action['offering']
              and counts(value[4:]) == action['requesting'])
    elif kind == 'playMonopoly':
        ok = name == 'PLAY_MONOPOLY' and value.lower() == action['resource']
    elif kind == 'playYearOfPlenty':
        ok = name == 'PLAY_YEAR_OF_PLENTY' and counts(value) == counts(action['resources'])
    elif kind == 'moveRobber':
        if name != 'MOVE_ROBBER' or tuple(value[0]) != cube(action['location']):
            raise ValueError('robber location mismatch')
        return value[1].lower() if value[1] is not None else None
    else:
        raise ValueError(f'unmapped wire action {kind}')
    if not ok:
        raise ValueError(f'policy payload mismatch for {kind}')


def reconcile(polls, colors, board, *, terminal=None):
    geometry = board_map(board)
    nodes = pending = None
    totals = Counter()
    mapped = set()
    last = None
    for poll in polls:
        actor = poll['color']
        labels = []
        for record in poll['records']:
            if record['kind'] != 'policy':
                continue
            if 'vertices' in record:
                mapping = {k: tuple(v) for k, v in record['vertices'].items()}
                if (len(mapping) != len(geometry.vertex_to_engine)
                        or set(mapping.values()) != set(geometry.vertex_to_engine)
                        or (nodes is not None and nodes != mapping)):
                    raise ValueError('inconsistent public node map')
                nodes = mapping
                mapped.add(actor)
            if actor not in mapped:
                raise ValueError('missing seat node map')
            labels.append(record['menu'][record['ids'].index(record['pick'])])
        moves = []
        for action in poll['actions']:
            last = action
            kind = action['type']
            if pending is not None and kind != 'stealFromPlayer':
                raise ValueError('missing deferred steal')
            if kind == 'stealFromPlayer':
                if pending != (actor, action['target']):
                    raise ValueError('unmatched victim')
                pending = None
                totals['victims'] += 1
            elif kind not in TRADE and kind != 'rollDice':
                moves.append(action)
        if not moves and not labels:
            continue
        if len(moves) != 1 or pending is not None:
            raise ValueError('unmatched policy poll')
        victim = match(labels, moves[0], nodes)
        if victim is not None:
            if victim not in colors or actor == victim:
                raise ValueError('invalid victim')
            pending = actor, victim
        totals['labels'] += len(labels)
        totals['moves'] += 1
    # Largest Army can end play on the knight itself. The selected victim is
    # still a teacher label, but no steal was submitted or executed.
    if pending is not None and terminal is not None and terminal.winner is not None:
        request = terminal.pending_action
        if (last['type'] == 'playKnight' and terminal.winner.value == pending[0]
                and request is not None and request.type == 'stealFromPlayer'
                and pending[1] in {color.value for color in request.targets}
                and cube(last['location']) == (request.location.x, request.location.y, request.location.z)):
            totals['terminal_unplayed_victims'] += 1
            pending = None
    if pending is not None or nodes is None:
        raise ValueError('incomplete policy trace')
    return dict(totals)
