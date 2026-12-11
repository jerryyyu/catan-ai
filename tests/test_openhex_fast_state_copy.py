from copy import deepcopy

import pytest

from tools.openhex.client import LocalTable, REFERENCE, reference
from tools.openhex.fast_state_copy import clone, fast_table

pytestmark = pytest.mark.skipif(not (REFERENCE / 'openhex/engine.py').exists(),
                                reason='pinned OpenHex is not installed')


def test_clone_copies_mutable_balanced_game_state():
    state = LocalTable(10, config={'dice_mode': 'balanced'}).state
    state.balanced_dice.deck.append((2, 3))
    state.players[0].hand[reference().Resource.WOOD] = 1
    new = clone(state)
    assert new == deepcopy(state)
    new.board.tiles[0].number = -1
    new.board.ports[0].rate = -1
    new.players[0].hand.clear()
    new.balanced_dice.deck.clear()
    new.pending_action.type = 'changed'
    new.dev_card_deck.clear()
    assert state.board.tiles[0].number != -1 and state.board.ports[0].rate != -1
    assert state.pending_action.type == 'placeInitialSettlement'
    assert state.dev_card_deck and state.balanced_dice.deck and state.players[0].hand


def test_fast_table_runs_reference_transition_without_mutating_old_state():
    standard = LocalTable(20)
    fast = fast_table(20, max_actions=5000)
    oh = reference()
    vertex = fast.state.board.tiles[0].location.vertices()[0]
    action = oh.Action(type='placeInitialSettlement', player=fast.state.current_player, vertex=vertex)
    initial = deepcopy(fast.state)
    expected = standard.engine.execute_action(standard.state, action)
    actual = fast.engine.execute_action(fast.state, action)
    assert actual.success and actual == expected
    assert fast.state == initial
    assert type(standard.engine) is oh.OpenHexEngine
