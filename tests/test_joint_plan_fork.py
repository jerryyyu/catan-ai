import math
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytest.importorskip('torch')
from scripts.joint_plan_fork import ARMS, Game, commit_plan, disagreement, fixture  # noqa: E402


def test_ranking_and_ties():
    road = [{'type': 'build_road', 'edge': 7}]
    rows = [([], 1., object()), (road, 1., object())]
    arms = dict.fromkeys(ARMS, rows)
    assert disagreement(arms) is None
    arms['zero'] = [rows[0], (road, 2., object())]
    assert disagreement(arms) == dict(t12s=[], native=[], zero=road)
    arms['native'] = rows[::-1]
    with pytest.raises(ValueError, match='menus'):
        disagreement(arms)


def test_handoff_does_not_mutate_trunk():
    game = Game.new(list('abcd'), 172)
    while game.phase != 'actions':
        game.apply(game.current, game.legal_actions(game.current)[0])
    state = game.rng.getstate()
    events = list(game.events)
    child = commit_plan(game, [])
    assert child.turn == game.turn+1 and child.current != game.current
    assert child.events[:-1] == events == game.events
    child.rng.random()
    assert game.rng.getstate() == state
    with pytest.raises(ValueError, match='continuation'):
        commit_plan(game, [{'type': 'end_turn'}])


def test_reused_board():
    if not all((ROOT / path).exists() for path in (
            'runs/polished.npz', 'runs/u500.npz', 'checkpoints/u158.npz',
            'checkpoints/value_tiles_va_t12s.npz')):
        pytest.skip('requires pinned local weights')
    result = fixture()
    print(result)
    assert len(set(result['first_move_groups'])) >= 2
    assert set(result['outcomes']) == set(ARMS)
    assert all(r['winner'] in range(4) for r in result['outcomes'].values())


def test_only_complete_plans_can_trigger_a_fork():
    from types import SimpleNamespace
    from scripts.joint_plan_fork import complete_disagreement

    card = [{'type': 'play_development', 'card': 'road_building'}]
    road = card + [{'type': 'build_road', 'edge': [1, 2]}]
    active = SimpleNamespace(current=0, phase='actions', winner=None)
    pending = SimpleNamespace(current=0, phase='free_roads', winner=None)
    won = SimpleNamespace(current=0, phase='free_roads', winner=0)
    control = [([], 0., active), (card, -1., pending), (road, -1., active)]
    arms = dict.fromkeys(ARMS, control)
    arms['zero'] = [control[0], (card, 3., pending), control[2]]
    assert complete_disagreement(arms, 0) is None
    arms['zero'][2] = (road, 1., active)
    assert complete_disagreement(arms, 0) == dict(t12s=[], native=[], zero=road)
    assert len(arms['zero']) == 3
    arms['zero'][1] = (card, 3., active)
    with pytest.raises(ValueError, match='eligibility'):
        complete_disagreement(arms, 0)
    with pytest.raises(ValueError, match='menus'):
        complete_disagreement(dict(arms, zero=control[::-1]), 0)
    with pytest.raises(ValueError, match='immediate'):
        complete_disagreement(dict.fromkeys(ARMS, control[1:]), 0)
    assert complete_disagreement(dict.fromkeys(ARMS, [control[0], (road, math.inf, won)]), 0) is None
