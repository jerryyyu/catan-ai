from types import SimpleNamespace

import pytest

pytest.importorskip('torch')

from catan_ai import t13_shortlist as shortlist  # noqa: E402
from catan_ai.unified_t13_policy import _key  # noqa: E402


def test_matched_shortlists_share_wins_stochastic_plans_and_continuations(monkeypatch):
    road = [{'type': 'build_road', 'edge': [i, i + 1]} for i in range(6)]
    build = {'type': 'build_settlement', 'node': 7}
    buy = {'type': 'buy_development'}
    continuation = [road[3], build]
    served = [(10, [buy]), (9, continuation), (8, [road[1]])]
    monkeypatch.setattr(shortlist, 'served_sequences', lambda *_: served)
    monkeypatch.setattr(shortlist, '_replay', lambda _, seat, seq: (
        SimpleNamespace(winner=seat if seq == [road[5]] else None), False,
    ))
    view = SimpleNamespace(legal_actions=lambda _: [*road, buy])
    planner = shortlist.T13ShortlistPlanner.__new__(shortlist.T13ShortlistPlanner)
    planner._world = lambda _: SimpleNamespace(clone=lambda: None)
    planner.proposal_model = None
    control = planner._openhex_sequences(view, 0)
    planner.proposal_model = object()
    planner._graph_rank = lambda _, plans: [_key(road[i]) for i in (4, 3, 2, 1, 0)]
    graph = planner._openhex_sequences(view, 0)
    assert control[:3] == graph[:3] == [[], [buy], [road[5]]]
    assert control[3:] == [continuation, [road[1]], [road[0]], [road[2]]]
    assert graph[3:] == [continuation, [road[1]], [road[2]], [road[4]]]
