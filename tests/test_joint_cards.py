from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts.joint_cards import BUY, KNIGHT, group, reroute, summarize  # noqa: E402


def test_only_roll_and_stop_can_change_and_only_to_legal_cards():
    roll = dict(type='roll')
    end = dict(type='end_turn')
    road = dict(type='build_road', edge=[0, 1])
    view = SimpleNamespace(phase='roll', actions=(roll, KNIGHT))
    assert reroute(view, roll, lambda a: [0, 1]) == KNIGHT
    assert reroute(view, roll, lambda a: [1, 1]) == roll
    assert reroute(view, KNIGHT, None) == KNIGHT
    view = SimpleNamespace(phase='actions', actions=(end, road, BUY))
    assert reroute(view, end, lambda a: [0, 1, 2]) == BUY
    assert reroute(view, end, lambda a: [0, 2, 1]) == end
    for action in (road, BUY, dict(type='offer_trade')):
        assert reroute(view, action, None) == action
    with pytest.raises(ValueError):
        reroute(view, end, lambda a: [0, 1, float('nan')])
    assert group('actions', [end, KNIGHT, BUY]) == 'both'
    assert group('actions', [end, KNIGHT]) == 'post'
    assert group('free_roads', [road]) is None


def test_sparse_changes_do_not_pass_and_duplicates_rejected():
    r = dict(index=1, before=False, after=True, changed=True, ms=4)
    games = {i: dict(rows=[r]) for i in range(20)}
    assert summarize(games)['passed']
    del games[19]
    assert not summarize(games)['passed']
    games[0]['rows'].append(r)
    with pytest.raises(ValueError):
        summarize(games)


def test_deferral_requires_unique_stop_and_post_roll_planned_knight():
    from scripts.joint_cards import DEFER, PLAN, DeferKnight, Cards, defer_knight
    assert DEFER['shard'] != PLAN['shard']
    assert DeferKnight.route is defer_knight and Cards.route is reroute
    stop = dict(type='end_turn')
    view = SimpleNamespace(phase='actions', actions=(KNIGHT, stop, BUY))
    assert defer_knight(view, KNIGHT, lambda a: [1, 3, 2]) is stop
    for scores in ([1, 2, 2], [1, 2, 3], [3, 2, 1]):
        assert defer_knight(view, KNIGHT, lambda a, values=scores: values) == KNIGHT
    for action in (BUY, stop, dict(type='offer_trade')):
        assert defer_knight(view, action, None) == action
    for scores in ([1, 2], [1, float('inf'), 3]):
        with pytest.raises(ValueError):
            defer_knight(view, KNIGHT, lambda a, values=scores: values)
    view.actions = (KNIGHT, dict(type='roll'))
    assert defer_knight(view, KNIGHT, None) == KNIGHT
    view.phase = 'roll'
    assert defer_knight(view, KNIGHT, None) == KNIGHT
