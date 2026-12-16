from copy import deepcopy
import pytest

from scripts import vpto_perf_fresh_view as fv

pytestmark = pytest.mark.skipif(not fv.client.REFERENCE.exists(), reason='local OpenHex checkout')


def test_views_do_not_alias_or_disclose():
    original = fv.client.LocalTable
    ref = original(17)
    oh = ref.oh
    with fv.fresh_views() as counts:
        fast = fv.client.LocalTable(17)
        for table in (fast, ref):
            for i, player in enumerate(table.state.players):
                player.hand[next(iter(oh.Resource))] = i + 1
                player.dev_cards[next(iter(oh.DevCard))] = i + 2
                player.dev_cards_bought_this_turn[next(iter(oh.DevCard))] = 1
        before = deepcopy(fast.state)
        assert fast.static_board() == ref.static_board()
        for color in fast.colors:
            first = fast.view(color)
            assert first == ref.view(color)
            state = first['state']
            assert type(state) is dict
            for p in state['players']:
                if p['color'] != color:
                    assert not p['hand'] and not p['devCards'] and not p['devCardsBoughtThisTurn']
                else:
                    assert sum(p['hand'].values()) > 0
                p.clear()
            state['board'].clear()
            state['bank'].clear()
            assert fast.state == before
            assert fast.view(color) == ref.view(color)
        assert counts == dict(serialized=8, transferred=8)
    assert fv.client.LocalTable is original


def test_refuses_drift_and_restores(monkeypatch):
    original = fv.client.LocalTable
    with pytest.raises(RuntimeError, match='standalone'), fv.fresh_views(), fv.fresh_views():
        pytest.fail()
    assert fv.client.LocalTable is original
    monkeypatch.setattr(fv, '_FILTER', 'changed')
    with pytest.raises(ValueError, match='drift'), fv.fresh_views():
        pytest.fail()


def test_decks_and_events_remain_private():
    config = {'dice_mode': 'balanced'}
    ref = fv.client.LocalTable(32, config=config)
    hidden = fv.client.hidden_info()
    with fv.fresh_views():
        fast = fv.client.LocalTable(32, config=config)
        result = fast.view('blue')
        assert result == ref.view('blue')
        state = result['state']
        assert state['balancedDice'] == {'remaining': len(fast.state.balanced_dice.deck)}
        assert state['devCardDeck'] == {'remaining': sum(fast.state.dev_card_deck.values())}
        assert fv.client.hidden_info() is hidden
        event = dict(type='resourceStolen', player='red', target='orange', resource='ore')
        assert 'resource' not in hidden.filter_event_for_player(event, 'blue')
        assert hidden.filter_event_for_player(event, 'red') == event


def test_serialized_tree_only_transfers_once():
    with fv.fresh_views():
        table = fv.client.LocalTable(15)
        projection = table._to_json(table.state)
        assert type(deepcopy(projection)) is dict
        assert not projection
        with pytest.raises(RuntimeError, match='invalid transfer'):
            deepcopy(projection)
