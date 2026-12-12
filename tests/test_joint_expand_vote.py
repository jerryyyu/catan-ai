from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts.joint_expand_vote import PLAN, adjust, before_offer, broadcast, report, settlement_pick  # noqa: E402


def test_prior_can_reverse_a_close_choice_but_never_a_win():
    settle = dict(type='build_settlement', vertex=7)
    road = dict(type='build_road', edge=3)
    city = dict(type='build_city', vertex=4)
    moves = [road, city]
    paths = [([road, settle], 1., None), ([city], 1.04, None)]
    cfg = dict(max_penalty=.15, prior_weight=.05)
    assert settlement_pick(paths) is None
    assert settlement_pick(adjust(paths, moves, [-.1, -1.1], cfg)) == road
    paths[1] = ([city], float('inf'), None)
    assert settlement_pick(adjust(paths, moves, [-.1, -20], cfg)) is None
    assert settlement_pick([([], 2., None), *paths[:1]]) is None


def test_broadcast_and_early_turn_scope():
    offer = dict(type='offer_trade', give={'ore':1}, receive={'brick':1})
    assert broadcast(dict(offer, recipient=2)) == offer
    h = [dict(action=offer), dict(action=dict(type='reject_trade'))]
    assert not before_offer(h)
    assert before_offer(h+[dict(action=dict(type='roll'))])


def test_gate_requires_improvement_against_both_controls():
    games = {i:dict(rows=[dict(index=1, teacher=2, choices=[1,2,2], ms=10)]) for i in range(30)}
    r = report(games, PLAN)
    assert r['arms']['served_margin']['passed'] and not r['passed']
    for g in games.values():
        g['rows'][0]['choices'][1] = 1
    assert report(games, PLAN)['passed']
