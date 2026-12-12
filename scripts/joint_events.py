"""Translate seat-filtered OpenHex arena events into the joint replay vocabulary."""

from collections import deque

from catan_ai.engine import RESOURCES
from catan_ai.unified_history import HISTORY
from scripts.openhex_clone_data import engine_resource, res_map
from tools.openhex.board import cube, engine_board
from tools.openhex.state import Seats


class PublicHistory:
    """Keep only public action fields. Never retain raw reveals or discarded cards."""

    def __init__(self, order, board, *, dice=True):
        self.seats = Seats(order)
        self.mapping = engine_board(board)[1]
        self.dice = dice
        self.events = deque(maxlen=HISTORY)
        self.accepted = set()
        self.counters = set()
        self.cursor = -1

    def update(self, records):
        for row in records:
            if row['seq'] != self.cursor + 1:
                raise ValueError('noncontiguous event stream')
            self.consume(row['event'])
            self.cursor += 1
        return tuple(self.events)

    def consume(self, event):
        kind = event['type']
        if kind in ('setupResourcesGranted', 'resourcesProduced', 'largestArmyAwarded',
                    'longestRoadAwarded', 'longestRoadLost', 'gameWon'):
            return
        seat = self.seats.engine(event['player'])

        def emit(action, **extra):
            self.events.append(dict(seat=seat, action=action, **extra))

        if kind in ('setupSettlementPlaced', 'settlementBuilt', 'cityBuilt'):
            emit(dict(type='build_city' if kind == 'cityBuilt' else 'build_settlement',
                      vertex=self.mapping.vertex_to_engine[cube(event['vertex'])]))
        elif kind in ('setupRoadPlaced', 'roadBuilt', 'freeRoadPlaced'):
            emit(dict(type='build_road', edge=sorted(self.mapping.edge(event['edge']))))
        elif kind == 'diceRolled':
            emit(dict(type='roll'), **({'rolled': event['die1'] + event['die2']} if self.dice else {}))
        elif kind == 'turnEnded':
            emit(dict(type='end_turn'))
        elif kind == 'devCardBought':
            emit(dict(type='buy_development'))
        elif kind in ('knightPlayed', 'robberMoved'):
            if kind == 'knightPlayed':
                emit(dict(type='play_development', card='knight'))
            if event.get('hex') is not None:
                emit(dict(type='move_robber', tile=self.mapping.hex_to_tile[cube(event['hex'])]))
        elif kind in ('resourceStolen', 'nothingToSteal'):
            emit(dict(type='steal', victim=self.seats.engine(event['target'])))
        elif kind == 'resourcesDiscarded':
            emit(dict(type='discard'))
        elif kind == 'roadBuildingPlayed':
            emit(dict(type='play_development', card='road_building'))
        elif kind == 'monopolyPlayed':
            emit(dict(type='play_development', card='monopoly', resource=engine_resource(event['resource'])))
        elif kind == 'yearOfPlentyPlayed':
            order = [r.value for r in RESOURCES]
            emit(dict(type='play_development', card='year_of_plenty',
                      resources=sorted(map(engine_resource, event['resources']), key=order.index)))
        elif kind == 'bankTradeExecuted':
            give, = res_map(event['offering'])
            receive, = res_map(event['requesting'])
            emit(dict(type='bank_trade', give=give, receive=receive))
        elif kind == 'tradeProposed' and event.get('counterTo') is not None:
            # #209 excludes counter proposals from subsequent public history.
            self.counters.add(event['tradeId'])
        elif kind == 'tradeProposed':
            emit(dict(type='offer_trade', give=res_map(event['offering']), receive=res_map(event['requesting'])))
        elif kind == 'tradeAccepted':
            self.accepted.add(event['tradeId'])
            emit(dict(type='accept_trade'))
        elif kind == 'tradeRejected':
            emit(dict(type='reject_trade'))
        elif kind == 'tradeExecuted':
            self.accepted.discard(event['tradeId'])
            if event['tradeId'] in self.counters:
                self.counters.remove(event['tradeId'])
                # The active player directly confirms a counter as an acceptance.
                self.events.append(dict(seat=self.seats.engine(event['partner']), action=dict(type='accept_trade')))
            else:
                emit(dict(type='settle', partner=self.seats.engine(event['partner'])))
        elif kind == 'tradeCancelled':
            self.counters.discard(event['tradeId'])
            if event.get('reason') == 'cancelled' and event['tradeId'] in self.accepted:
                emit(dict(type='settle', partner=None))
            self.accepted.discard(event['tradeId'])
        else:
            raise ValueError(f'unsupported public event {kind}')


def reader(client, game_id, *, dice):
    """Local arena only. Use the same filtered client interface as a player."""
    client.enable_events()
    state = client.get_state(game_id)['state']
    history = PublicHistory(state['turnOrder'], client.get_board(game_id)['board'], dice=dice)

    def read():
        events = history.update(client.get_events(history.cursor))
        return history.cursor, events

    return read
