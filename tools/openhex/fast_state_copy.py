"""Typed state copying for the pinned OpenHex engine in offline self-play."""

from dataclasses import replace
from functools import cache
from hashlib import sha256
from pathlib import Path
from types import FunctionType, SimpleNamespace

TYPED_COPY = 'typed-v1'
ENGINE_SHA256 = '9596a6d262fd5be261517b899cd536dfa9f66fc3b717675d958322311303f1f2'


def clone(state):
    """Copy mutable game records, reusing only immutable coordinates and scalars."""
    from openhex.board import Board, Port, Road, Tile, VertexBuilding
    from openhex.player import PlayerState
    from openhex.state import DiceResult, PendingAction, Trade

    board = state.board
    board = Board(
        tiles=[Tile(tile.location, tile.terrain, tile.number) for tile in board.tiles],
        ports=[Port(port.vertices, port.rate, port.resource) for port in board.ports],
        robber=board.robber,
        settlements=[VertexBuilding(piece.vertex, piece.player) for piece in board.settlements],
        cities=[VertexBuilding(piece.vertex, piece.player) for piece in board.cities],
        roads=[Road(road.edge, road.player) for road in board.roads],
    )
    action = state.pending_action
    if action is not None:
        action = PendingAction(action.type, None if action.players is None else action.players.copy(),
                               action.location, None if action.targets is None else action.targets.copy(),
                               action.remaining)
    dice = state.dice
    if dice is not None:
        dice = DiceResult(dice.die1, dice.die2)
    balanced = state.balanced_dice
    if balanced is not None:
        balanced = replace(balanced, deck=balanced.deck.copy(), recent_rolls=balanced.recent_rolls.copy(),
                           sevens_by_player=balanced.sevens_by_player.copy())
    players = [
        PlayerState(player.color, player.hand.copy(), player.dev_cards.copy(),
                    player.dev_cards_bought_this_turn.copy(), player.played_dev_cards.copy(),
                    player.knights_played, player.longest_road_length)
        for player in state.players
    ]
    trades = [
        Trade(trade.trade_id, trade.proposer, trade.offering.copy(), trade.requesting.copy(),
              trade.accepting.copy(), trade.rejected.copy(), trade.counter_to)
        for trade in state.trades
    ]
    return replace(state, config=replace(state.config), board=board, bank=state.bank.copy(),
                   dev_card_deck=state.dev_card_deck.copy(), players=players,
                   turn_order=state.turn_order.copy(), dice=dice, pending_action=action,
                   trades=trades, balanced_dice=balanced, left_players=state.left_players.copy())


@cache
def fast_engine_type():
    from .client import reference

    reference()
    from openhex import engine

    # Bind the pinned entry point to a private globals mapping. The reference
    # module, ordinary arena tables and every rules method stay untouched.
    if sha256(Path(engine.__file__).read_bytes()).hexdigest() != ENGINE_SHA256:
        raise ValueError('typed state copying requires its pinned OpenHex engine')
    original = engine.OpenHexEngine.execute_action
    rules_globals = {**original.__globals__, 'copy': SimpleNamespace(deepcopy=clone)}
    run_action = FunctionType(original.__code__, rules_globals)

    class FastCopyEngine(engine.OpenHexEngine):
        execute_action = run_action
    return FastCopyEngine


def fast_table(seed, *, max_actions):
    from .client import LocalTable

    table = LocalTable(seed, max_actions=max_actions)
    table.engine = fast_engine_type()(rng=table.engine.rng)
    return table
