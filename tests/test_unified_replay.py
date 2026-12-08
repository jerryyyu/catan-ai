"""The replay extract must not leak hidden hands or future events into a decision."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from unified_replay import Decisions  # noqa: E402

from catan_ai.engine import Game  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from catan_ai.tactical import public_projection  # noqa: E402


class PublicBot:
    _world = staticmethod(public_projection)


def test_capture_separates_hidden_hands_and_uses_prior_public_events():
    game = Game.new(list('abcd'), 42)
    seat = game.current
    action = game.legal_actions(seat)[0]
    game.apply(seat, action)
    game.events[-1]['private'][seat] = {'drawn_card': 'knight'}
    view = Observation.from_game(game, seat)
    road = view.legal_actions(seat)[0]
    first = Decisions()
    first.capture(game, view, PublicBot(), road)

    game.players[(seat + 1) % 4].development = [('monopoly', 0)]
    second_view = Observation.from_game(game, seat)
    second = Decisions()
    second.capture(game, second_view, PublicBot(), road)
    assert second.targets != first.targets
    # Public card counts are observable. Hold that count fixed while changing card type.
    game.players[(seat + 1) % 4].development = [('year_of_plenty', 0)]
    third = Decisions()
    third.capture(game, Observation.from_game(game, seat), PublicBot(), road)
    assert second.inputs == third.inputs
    assert second.targets != third.targets
    assert third.events == game.observed_events(None)
    assert all('drawn_card' not in event for event in third.events)

    game.apply(seat, road)
    next_seat = game.current
    next_view = Observation.from_game(game, next_seat)
    third.capture(game, next_view, PublicBot(), next_view.legal_actions(next_seat)[0])
    assert [row['history_length'] for row in third.inputs] == [1, 2]
    assert third.events[0]['action'] == action
    assert third.events[1]['action'] == road
