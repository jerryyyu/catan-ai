from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from catan_ai.engine import Game, Resource
from catan_ai.observation import Observation
from catan_ai.tactical import public_projection
from scripts import joint_head_screen as screen
from tools.openhex.arena import check_power


def test_design():
    seen = set()
    for name in (*screen.OPENINGS, '158-greedy', '500-greedy', '158-production', '500-production'):
        cfg = json.loads(screen.checked(name).read_bytes())
        assert check_power(cfg)['joint'] >= cfg['power']['power']
        start, count = cfg['seeds']
        block = set(range(start, start+count+1))
        assert not block & seen and cfg['smoke_seed'] == start+count
        seen.update(block)


def test_exchange_is_relative_and_private(monkeypatch):
    game = Game.new(list('abcd'), 172)
    game.players[3].resources[Resource.WOOL] = 2
    game.players[1].resources[Resource.ORE] = 1

    def menu():
        return replace(Observation.from_game(game, 3), phase='trade_response',
                       actions=({'type': 'accept_trade'},), trade_offer=dict(
                           owner=1, give={'ore': 1}, receive={'wool': 2}))

    before, after = screen.trade_views(menu(), ())
    assert before.players[3].resource_count == 2 and after.players[3].resource_count == 1
    assert after.players[3].resources[Resource.ORE] == 1
    assert after.players[1].resources is None and after.players[1].resource_count == 2
    assert not after.actions and after.trade_offer is None
    game.players[1].resources[Resource.ORE] = 0
    game.players[1].resources[Resource.WOOL] = 1
    assert screen.trade_views(menu(), ()) == (before, after)
    monkeypatch.setattr(screen, 'probabilities', lambda *_: [[.25]*4, [.30, .14, .34, .22]])
    assert screen.gains(None, menu(), ()) == pytest.approx((.05, .09))
    with pytest.raises(ValueError):
        screen.trade_views(replace(menu(), actions=()), ())


def test_settlement_afterstates():
    game = Game.new(list('abcd'), 172)
    bot = SimpleNamespace(_world=public_projection)
    for i in range(8):
        seat = game.current
        view = Observation.from_game(game, seat)
        action = view.actions[0]
        predicted, = screen.placement_views(bot, view, [action], ())
        game.apply(seat, action)
        actual = Observation.from_game(game, seat)
        assert predicted.players == actual.players
        assert predicted.events[-1]['action'] == action
        assert predicted.pending_setup_vertex == actual.pending_setup_vertex
        assert predicted.setup_index == i
        game.apply(seat, actual.actions[0])


def test_placement_keeps_planner_summary_separate(monkeypatch):
    view = replace(Observation.from_game(Game.new(list('abcd'), 172), 0), events=({'counts': {}},))
    history = ({'seat': 1, 'action': {'type': 'end_turn'}},)

    def world(obs):
        assert obs is view
        return public_projection(obs)

    def policy(model, obs, legal):
        assert obs.events == history
        return list(range(len(legal)))

    def value(model, views, head):
        rows = list(views)
        assert len(rows) == 4 and all(row.events[:-1] == history for row in rows)
        return [[.25]*4 for _ in rows]

    monkeypatch.setattr(screen, 'model_scores', policy)
    monkeypatch.setattr(screen, 'probabilities', value)
    bot = SimpleNamespace(_world=world, model=None)
    assert screen.pick(bot, view, 'shortlist_value', history) == view.actions[-1]
