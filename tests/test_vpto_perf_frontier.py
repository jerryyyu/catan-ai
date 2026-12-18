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


def test_consumption_and_cleanup(monkeypatch):
    view = object()
    memo = (id(view), 0, {'x': (1., ['x']), 'y': (1., ['y'])})
    bot = SimpleNamespace(_served_tree=memo)
    with pytest.raises(RuntimeError, match='serial worker'), probe.local_frontier():
        assert pv.served_sequences(bot, view, 0) == list(memo[2].values())
        assert bot._served_tree is None
        with probe.local_frontier():
            pytest.fail('nested context')
    assert pv.served_sequences is probe._ORIGINAL
    monkeypatch.setattr(probe, '_SOURCE', 'obsolete')
    with pytest.raises(RuntimeError, match='requalify'), probe.local_frontier():
        pytest.fail('source mismatch')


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
