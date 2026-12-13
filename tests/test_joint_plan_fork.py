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
