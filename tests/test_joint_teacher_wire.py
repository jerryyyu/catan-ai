from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.joint_teacher_wire import match, reconcile  # noqa: E402
from tools.openhex.board import board_map, point, template  # noqa: E402


def test_trade_and_discard_payloads():
    trade = dict(type='tradeWithBank', offering={'wood': 2}, requesting={'ore': 1})
    picks = [['MARITIME_TRADE', ['WOOD', 'WOOD', None, None, 'ORE']]]
    match(picks, trade, {})
    with pytest.raises(ValueError, match='payload'):
        match(picks, dict(trade, offering={'wood': 3}), {})
    discard = dict(type='discardResources', resources={'brick': 2, 'ore': 1})
    labels = [['DISCARD_RESOURCE', r] for r in ('BRICK', 'ORE', 'BRICK')]
    match(labels, discard, {})
    with pytest.raises(ValueError, match='discard'):
        match(labels[:-1], discard, {})


def test_road_is_undirected_but_both_endpoints_matter():
    nodes = {'0': (1, 0, 0), '1': (1, 1, 0), '2': (0, 1, 0)}
    move = dict(type='placeFreeRoad', vertices=[point(nodes['1']), point(nodes['0'])])
    match([['BUILD_ROAD', [0, 1]]], move, nodes)
    with pytest.raises(ValueError, match='payload'):
        match([['BUILD_ROAD', [1, 2]]], move, nodes)


def test_knight_and_deferred_steal():
    board = dict(tiles=[dict(hex=point((t.q, t.r, -t.q-t.r))) for t in template().tiles])
    vertices = {str(k): list(v) for k, v in board_map(board).engine_to_vertex.items()}
    actor = 'red'
    colors = ['red', 'blue', 'orange', 'white']
    first = dict(kind='policy', ids=[2], pick=2, vertices=vertices, menu=[['PLAY_KNIGHT_CARD', None]])
    second = dict(kind='policy', ids=[3], pick=3, menu=[['MOVE_ROBBER', [[0, 1, -1], 'BLUE']]])
    knight = dict(type='playKnight', location=point((0, 1, -1)))
    start = dict(color=actor, actions=[knight], records=[first, second])
    steal = dict(color=actor, actions=[dict(type='stealFromPlayer', target='blue')], records=[])
    assert reconcile([start, steal], colors, board) == dict(labels=2, moves=1, victims=1)
    with pytest.raises(ValueError, match='victim'):
        reconcile([start, dict(steal, color='orange')], colors, board)
    with pytest.raises(ValueError, match='incomplete'):
        reconcile([start], colors, board)
    with pytest.raises(ValueError, match='location'):
        reconcile([dict(start, actions=[dict(knight, location=point((1, 0, -1)))])], colors, board)
    with pytest.raises(ValueError, match='node map'):
        reconcile([dict(start, records=[dict(first, vertices={}), second])], colors, board)
    with pytest.raises(ValueError, match='missing deferred'):
        reconcile([start, dict(steal, actions=[dict(type='rollDice')]), steal], colors, board)
    with pytest.raises(ValueError, match='missing seat'):
        reconcile([start, steal, dict(start, color='blue', records=[second])], colors, board)
