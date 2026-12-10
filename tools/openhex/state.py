"""Reconstruct an engine Game and Observation for our seat from an OpenHex player view.

The input is what ``GET /api/games/{id}/state`` returns as ``state`` for our bot: the reference
engine's state JSON filtered by ``services.hidden_info.filter_state_for_player`` (opponents'
``hand`` and ``devCards`` emptied, ``handSize`` / ``devCardCount`` added; ``devCardDeck`` reduced
to ``{"remaining": N}``), with API field names (``hex``, ``edge``, ``robberHex``). After setup the
server strips tiles and ports; the caller passes the static board from ``/api/games/{id}/board``.

Seats. ``turnOrder[0]`` is engine seat 0, so the engine's fixed setup order ``0,1,2,3,3,2,1,0``
and ``current = (current + 1) % 4`` match OpenHex's (setup in turn order, then reversed).

Hidden information. ``public_view`` is the only reader of player entries: for every seat but ours
it keeps the public keys (pieces are on the board; ``handSize``, ``devCardCount``,
``playedDevCards``, ``knightsPlayed``, ``longestRoadLength``) and drops everything else, so an
opponent's ``hand``/``devCards``, even when present, can never reach the Game or the Observation.
A view without ``handSize`` for an opponent is refused (an unfiltered state is not a player view).

Opponent hands inside the engine Game are placeholders: their totals are the public hand sizes
and, together, they hold exactly the cards the public ``bank`` says are out of the bank and not
in our hand (so the engine's bank, and with it bank-trade and Year of Plenty legality, equals
OpenHex's). Which opponent holds which placeholder card is arbitrary; the Observation never
exposes opponent hands. The served planner reads opponent hands only through
``card_planner.resource_estimates(view.events)``; ``synthetic_events`` supplies a short history
(one zero-count event per public trade answer and per development card bought, then one
``openhex_hands`` event) that folds to our exact hand and ``handSize / 5`` per resource for each
opponent, the JSettlers bridge's estimate with every opponent card unknown.
"""
from __future__ import annotations

import random
from dataclasses import replace

from catan_ai.engine import RESOURCES, Game, Player, Resource
from catan_ai.observation import Observation
from catan_ai.scoring import longest_road

from .board import RESOURCE, board_map, cube, engine_board, pair_of

DEV_CARDS = {'knight': 'knight', 'victoryPoint': 'victory_point', 'roadBuilding': 'road_building',
             'yearOfPlenty': 'year_of_plenty', 'monopoly': 'monopoly'}

DECISIONS = ('setup_settlement', 'setup_road', 'roll', 'actions', 'free_roads', 'robber',
             'steal', 'discard', 'trade_response')

# Keys of another seat's player entry the bridge reads (everything else is dropped unread).
OPPONENT_KEYS = frozenset({'color', 'handSize', 'devCardCount', 'playedDevCards', 'knightsPlayed',
                           'longestRoadLength'})
OWN_KEYS = frozenset({'color', 'hand', 'devCards', 'devCardsBoughtThisTurn', 'playedDevCards',
                      'knightsPlayed', 'longestRoadLength'})


class SnapshotError(ValueError):
    pass


class Seats:
    """OpenHex color <-> engine seat (turn order index)."""

    def __init__(self, turn_order: list[str]):
        if len(turn_order) != 4 or len(set(turn_order)) != 4:
            raise SnapshotError(f'the bridge plays 4-player games; turn order {turn_order}')
        self.order = list(turn_order)

    def engine(self, color: str) -> int:
        return self.order.index(color)

    def color(self, seat: int) -> str:
        return self.order[seat]


def resources(counts: dict | None) -> dict[Resource, int]:
    hand = {r: 0 for r in RESOURCES}
    for name, n in (counts or {}).items():
        hand[RESOURCE[name]] += int(n)
    return hand


def public_view(state: dict, me: str) -> dict:
    """The fields of ``state`` the bridge may read, with other seats reduced to public keys."""
    players = []
    for p in state['players']:
        if p['color'] == me:
            players.append({k: p[k] for k in OWN_KEYS if k in p})
            continue
        if 'handSize' not in p or 'devCardCount' not in p:
            raise SnapshotError(f'{p["color"]} has no handSize/devCardCount: not a filtered player view')
        players.append({k: p[k] for k in OPPONENT_KEYS if k in p})
    if not any(p['color'] == me for p in players):
        raise SnapshotError(f'{me} is not seated in this game')
    view = {k: v for k, v in state.items() if k != 'players'}
    view['players'] = players
    return view


def engine_turn(state: dict) -> int:
    return max(int(state.get('turnNumber', 0)) - 1, 0)


def dev_remaining(state: dict) -> int:
    deck = state.get('devCardDeck') or {}
    if 'remaining' in deck:
        return int(deck['remaining'])
    return sum(int(n) for n in deck.values())


def standing_offer(trade: dict) -> dict:
    return {'tradeId': trade['tradeId'], 'proposer': trade['proposer'],
            'offering': dict(trade['offering']), 'requesting': dict(trade['requesting']),
            'counterTo': trade.get('counterTo')}


def pending_decision(state: dict, me: str, answered=frozenset()) -> tuple[str | None, dict | None]:
    """(decision, offer) our seat owes in ``state``, or (None, None) when it waits.

    Offers: a standing offer by the current player that we have neither answered here nor in
    ``answered`` (trade ids) is a ``trade_response``; so is, on our own turn, a counter-offer
    made to us. Answering is optional in OpenHex; we answer each offer once.
    """
    if state.get('winner'):
        return None, None
    pending = state.get('pendingAction') or None
    kind = pending.get('type') if pending else None
    if kind == 'discardResources':
        return ('discard', None) if me in (pending.get('players') or {}) else (None, None)
    current = state.get('currentPlayer')
    trades = state.get('trades') or []
    if current != me:
        if kind is None and state.get('dice'):
            for t in trades:
                if (t.get('counterTo') is None and t['proposer'] == current and t['tradeId'] not in answered
                        and me not in t.get('accepting', []) and me not in t.get('rejected', [])):
                    return 'trade_response', standing_offer(t)
        return None, None
    if kind == 'placeInitialSettlement':
        return 'setup_settlement', None
    if kind == 'placeInitialRoad':
        return 'setup_road', None
    if kind == 'rollDice':
        return 'roll', None
    if kind == 'moveRobber':
        return 'robber', None
    if kind == 'stealFromPlayer':
        return 'steal', None
    if kind == 'placeFreeRoad':
        return 'free_roads', None
    if kind is not None:
        raise SnapshotError(f'unknown pending action {kind!r}')
    if not state.get('dice'):
        return 'roll', None
    for t in trades:
        if (t.get('counterTo') is not None and t['proposer'] != me and t['tradeId'] not in answered
                and me not in t.get('rejected', [])):
            return 'trade_response', standing_offer(t)
    return 'actions', None


def synthetic_events(view: dict, seats: Seats, turn: int, trade_answers: dict | None = None) -> tuple[dict, ...]:
    zero = [0, 0, 0, 0]
    events = []
    me = seats.engine(view['_me'])

    def event(seat, action, **extra):
        events.append({'seat': seat, 'turn': turn, 'phase': 'openhex', 'action': action,
                       'counts': list(extra.pop('counts', zero)), 'public_points': [0] * 4,
                       'winner': None, 'turn_owner': seat, **extra})

    for color, (accepted, answered) in sorted((trade_answers or {}).items()):
        if color not in seats.order:
            continue
        for i in range(int(answered)):
            event(seats.engine(color), {'type': 'accept_trade' if i < int(accepted) else 'reject_trade'})
    current = view.get('currentPlayer')
    for _ in range(max(25 - dev_remaining(view), 0)):
        event(seats.engine(current) if current in seats.order else me, {'type': 'buy_development'})
    deltas, counts = [None] * 4, [0] * 4
    for p in view['players']:
        seat = seats.engine(p['color'])
        if seat == me:
            hand = resources(p.get('hand'))
            deltas[seat] = {r.value: hand[r] for r in RESOURCES if hand[r]}
            counts[seat] = sum(hand.values())
        else:
            unknown = int(p['handSize'])
            deltas[seat] = {r.value: unknown / len(RESOURCES) for r in RESOURCES} if unknown else {}
            counts[seat] = unknown
    event(me, {'type': 'openhex_hands'}, counts=counts, resource_deltas=deltas)
    return tuple(events)


def _placeholder_hands(view: dict, seats: Seats, mine: dict[Resource, int]) -> dict[int, dict[Resource, int]]:
    """Opponent hands with the public totals that together hold every card out of the bank."""
    bank = resources(view.get('bank'))
    outside = {r: 19 - bank[r] - mine[r] for r in RESOURCES}
    sizes = {seats.engine(p['color']): int(p['handSize']) for p in view['players'] if p['color'] != view['_me']}
    if any(n < 0 for n in outside.values()) or sum(outside.values()) != sum(sizes.values()):
        raise SnapshotError(f'bank {view.get("bank")} and hand sizes do not add up to 19 per resource')
    hands = {}
    for seat in sorted(sizes):
        hand = {r: 0 for r in RESOURCES}
        for _ in range(sizes[seat]):
            r = max(RESOURCES, key=lambda r: outside[r])
            hand[r] += 1
            outside[r] -= 1
        hands[seat] = hand
    return hands


def reconstruct(state: dict, me: str, board: dict | None = None, *, decision: str | None = None,
                offer: dict | None = None, trade_answers: dict | None = None):
    """Return (engine game, observation for our seat, context with the coordinate maps).

    ``board`` is the static board (tiles and ports); when omitted the state's own board must carry
    them (setup phase). ``decision``/``offer`` default to ``pending_decision(state, me)``.
    """
    view = public_view(state, me)
    view['_me'] = me
    if decision is None:
        decision, offer = pending_decision(view, me)
    if decision not in DECISIONS:
        raise SnapshotError(f'no decision for {me} in this state ({decision!r})')
    static = board if board is not None else view['board']
    eboard, bmap = engine_board(static)
    seats = Seats(view['turnOrder'])
    seat = seats.engine(me)
    turn = engine_turn(view)
    v2e = bmap.vertex_to_engine
    pieces = view['board']

    players = [Player(seats.color(s)) for s in range(4)]
    for b in pieces.get('settlements', []):
        players[seats.engine(b['player'])].settlements.add(v2e[cube(b['vertex'])])
    for b in pieces.get('cities', []):
        players[seats.engine(b['player'])].cities.add(v2e[cube(b['vertex'])])
    for r in pieces.get('roads', []):
        players[seats.engine(r['player'])].roads.add(bmap.edge(pair_of(r)))
    mine = None
    for p in view['players']:
        s = seats.engine(p['color'])
        player = players[s]
        player.knights = int(p.get('knightsPlayed', 0))
        if s == seat:
            mine = resources(p.get('hand'))
            player.resources = dict(mine)
            held, fresh = p.get('devCards') or {}, p.get('devCardsBoughtThisTurn') or {}
            dev = []
            for name, n in sorted(held.items()):
                new = min(int(fresh.get(name, 0)), int(n))
                dev += [(DEV_CARDS[name], turn)] * new + [(DEV_CARDS[name], turn - 1)] * (int(n) - new)
            player.development = dev
        else:
            player.development = [('knight', -1)] * int(p['devCardCount'])
    for s, hand in _placeholder_hands(view, seats, mine).items():
        players[s].resources = hand

    lr, la = view.get('longestRoadPlayer'), view.get('largestArmyPlayer')
    lr_holder = None if lr is None else seats.engine(lr)
    la_holder = None if la is None else seats.engine(la)
    for s, player in enumerate(players):
        player.longest_road_award = s == lr_holder
        player.largest_army = s == la_holder
    robber = pieces.get('robberHex', pieces.get('robber'))
    if robber is None:
        raise SnapshotError('state has no robber hex')
    game = Game(eboard, players, random.Random(0), robber_tile=bmap.hex_to_tile[cube(robber)], turn=turn,
                deck=['unknown'] * dev_remaining(view), record_events=False)
    game.longest_road_holder, game.largest_army_holder = lr_holder, la_holder
    occupied = game.occupied()
    game.road_lengths = [longest_road(p.roads, {v for v, o in occupied.items() if o != s})
                         for s, p in enumerate(players)]
    game.played_development = bool(view.get('playedDevCardThisTurn'))
    game.current = seat
    dice = view.get('dice')
    rolled = int(dice['die1']) + int(dice['die2']) if dice else None
    return_phase = 'actions' if dice else 'roll'
    pending = view.get('pendingAction') or {}
    current = view.get('currentPlayer')

    if decision in ('setup_settlement', 'setup_road'):
        game.phase = decision
        placed = len(players[seat].settlements)
        first_round = placed == 0 if decision == 'setup_settlement' else placed == 1
        game.setup_index = seat if first_round else 7 - seat
        if decision == 'setup_road':
            last = view.get('lastSetupSettlement')
            if last is not None:
                vertex = v2e[cube(last)]
            else:
                mine_roads = players[seat].roads
                waiting = [v for v in players[seat].settlements if not any(v in e for e in mine_roads)]
                if len(waiting) != 1:
                    raise SnapshotError(f'cannot identify the settlement awaiting its road: {waiting}')
                vertex = waiting[0]
            game.pending_setup_vertex = vertex
    elif decision == 'roll':
        game.phase = 'roll'
    elif decision == 'actions':
        game.phase = 'actions'
        game.rolled = rolled
    elif decision == 'free_roads':
        game.phase = 'free_roads'
        game.free_roads = int(pending.get('remaining', 2))
        game.return_phase = return_phase
        game.rolled = rolled
    elif decision in ('robber', 'steal'):
        game.phase = decision
        game.robber_actor = seat
        game.return_phase = return_phase
        game.rolled = rolled
    elif decision == 'discard':
        owed = (pending.get('players') or {}).get(me)
        if not owed:
            raise SnapshotError('discard decision without a pending discard for us')
        game.phase = 'discard'
        game.discard_remaining = {seat: int(owed)}
        game.robber_actor = seats.engine(current)
        game.rolled = rolled
    elif decision == 'trade_response':
        if offer is None:
            raise SnapshotError('trade_response needs the offer')
        game.phase = 'trade_response'
        game.rolled = rolled
        give, receive = resources(offer['offering']), resources(offer['requesting'])
        game.trade_offer = {'owner': seats.engine(offer['proposer']), 'recipient': seat,
                            'give': {r.value: n for r, n in give.items() if n},
                            'receive': {r.value: n for r, n in receive.items() if n}}
    obs = Observation.from_game(game, seat, include_events=False)
    obs = replace(obs, events=synthetic_events(view, seats, turn, trade_answers))
    ctx = {'board_map': bmap, 'seats': seats, 'seat': seat, 'turn': turn, 'events': obs.events,
           'decision': decision, 'offer': offer, 'view': view, 'robber_mode': (view.get('config') or {}).get('robberMode', 'normal')}
    return game, obs, ctx


def friendly_robber_tiles(view: dict, game: Game, bmap) -> set[int] | None:
    """Engine tiles OpenHex's friendly robber allows (None: normal robber, every tile).

    A hex is closed when a seat with public points <= 2 (the mover included) has a building on it.
    """
    if (view.get('config') or {}).get('robberMode', 'normal') != 'friendly':
        return None
    occupied = game.occupied()
    low = {s for s, p in enumerate(game.players) if p.public_points <= 2}
    return {i for i, t in enumerate(game.board.tiles)
            if i != game.robber_tile and not any(occupied.get(v) in low for v in t.vertices)}


__all__ = ['DECISIONS', 'Seats', 'SnapshotError', 'board_map', 'friendly_robber_tiles', 'pending_decision',
           'public_view', 'reconstruct', 'synthetic_events']
