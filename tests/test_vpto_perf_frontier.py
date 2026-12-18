from types import SimpleNamespace

import pytest

from catan_ai import pv_search as pv
from catan_ai.observation import Observation
from scripts import vpto_perf_frontier as probe
from test_pv_search import _state, checkpoint  # noqa: F401


@pytest.mark.parametrize('seed', [21, 24])
@pytest.mark.parametrize('buy', [True, False])
def test_ordered_scores_and_candidates(seed, buy):
    game, bot = _state(seed)
    bot.buy_after_root = buy
    view = Observation.for_policy(game, 0, bot)
    original = pv.served_sequences
    want = original(bot, view, 0)
    assert len(want) > 1
    with probe.local_frontier():
        assert pv.served_sequences(bot, view, 0) == want
        assert pv.candidate_sequences(bot, view, 0, 4) == [[]] + [seq for _, seq in want[:4]]
    assert pv.served_sequences is original


@pytest.mark.parametrize('branches, expected', [(2, 14), (16, 128)])
def test_ties_cap_and_unread_menus(monkeypatch, branches, expected):
    visits, menus = [], []

    class Node:
        winner = None
        path = ()

        def legal_actions(self, seat):
            menus.append(self.path)
            return [dict(type='build_road', edge=[i, i + 1]) for i in range(branches)]

        def clone(self):
            result = Node()
            result.path = self.path
            return result

        def apply_trusted(self, seat, action):
            self.path += (action['edge'][0],)

    monkeypatch.setattr(pv, 'public_projection', lambda view: Node())
    bot = SimpleNamespace(buy_after_root=False, _leaf=lambda g, seat: visits.append(g.path) or 1.)
    view = Node()
    want = pv.served_sequences(bot, view, 0)
    order, old = visits.copy(), len(menus)
    visits.clear()
    menus.clear()
    with probe.local_frontier():
        assert pv.served_sequences(bot, view, 0) == want
    assert visits == order and len(visits) == expected
    assert len(menus) < old


def test_consumption_and_cleanup():
    view = object()
    memo = (id(view), 0, {'x': (1., ['x']), 'y': (1., ['y'])})
    bot = SimpleNamespace(_served_tree=memo)
    with pytest.raises(RuntimeError, match='serial worker'), probe.local_frontier():
        assert pv.served_sequences(bot, view, 0) == list(memo[2].values())
        assert bot._served_tree is None
        with probe.local_frontier():
            pytest.fail('nested context')
    assert pv.served_sequences is probe._ORIGINAL


@pytest.mark.parametrize('module', [pv, probe.planner])
def test_changed_search_or_memo_source_fails_before_patch(module, tmp_path, monkeypatch):
    changed = tmp_path / 'changed.py'
    changed.write_text('# different source')
    monkeypatch.setattr(module, '__file__', str(changed))
    name = module.__name__.split('.')[-1]
    with pytest.raises(RuntimeError, match=f'{name} source changed, requalify'), probe.local_frontier():
        pytest.fail('source mismatch')
    assert pv.served_sequences is probe._ORIGINAL


def test_distinct_first_moves_and_improved_continuations(monkeypatch):
    class Node:
        winner = None
        path = ()

        def legal_actions(self, seat):
            return [dict(type='build_city', vertex=i) for i in range(3)]

        def clone(self):
            result = Node()
            result.path = self.path
            return result

        def apply_trusted(self, seat, action):
            self.path += (action['vertex'],)
            if self.path == (2, 2):
                self.winner = seat

    monkeypatch.setattr(pv, 'public_projection', lambda view: Node())
    bot = SimpleNamespace(buy_after_root=False, _leaf=lambda g, seat: sum(g.path) + len(g.path))
    view = Node()
    want = pv.served_sequences(bot, view, 0)
    assert len(want) == 3 and any(len(seq) == 3 for _, seq in want)
    with probe.local_frontier():
        assert pv.served_sequences(bot, view, 0) == want


def test_trade_offer_survives_search_and_hidden_hand_changes():
    from contextlib import nullcontext

    from catan_ai.engine import Resource

    def exercise(active, has_ore, answer):
        game, bot = _state(25)
        for resource in Resource:
            game.players[0].resources[resource] = {Resource.GRAIN: 3, Resource.ORE: 2}.get(resource, 0)
        # Change the recipient's private composition without changing its public size.
        hand = game.players[3].resources
        assert hand[Resource.ORE] == 0 and hand[Resource.LUMBER] > 0
        if has_ore:
            hand[Resource.LUMBER] -= 1
            hand[Resource.ORE] += 1
        with probe.local_frontier() if active else nullcontext():
            view = Observation.for_policy(game, 0, bot)
            bot._served_tree = None
            plans = pv.candidate_sequences(bot, view, 0, 4)
            assert len(plans) == 5 and all(p[0]['type'] == 'bank_trade' for p in plans[1:])
            offer = bot.choose(view, 0)
            assert offer == {'type': 'offer_trade', 'recipient': 3, 'give': {'grain': 1}, 'receive': {'ore': 1}}
            assert bot.last_offer_turn == view.turn
            game.apply(0, offer)
            assert game.current == 3
            legal = game.legal_actions(3)
            assert ({'type': 'accept_trade'} in legal) == has_ore
            game.apply(3, {'type': answer})
            assert game.current == 0 and game.phase == 'actions'
            after = Observation.for_policy(game, 0, bot)
            rates = bot.acceptance_rates(after)
            before = bot.acceptance_rates(view)
            assert rates[:3] == before[:3]
            if answer == 'reject_trade':
                assert rates[3] < before[3]
            else:
                assert rates[3] > before[3]
            again = bot.choose(after, 0)
            assert again['type'] != 'offer_trade'
            game.apply(0, again)
            return plans, offer, rates, again

    baseline = exercise(False, False, 'reject_trade')
    for has_ore, answer in [(False, 'reject_trade'), (True, 'reject_trade'), (True, 'accept_trade')]:
        expected = exercise(False, has_ore, answer)
        assert expected[:2] == baseline[:2]
        assert exercise(True, has_ore, answer) == expected
