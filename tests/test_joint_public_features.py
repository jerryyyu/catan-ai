from collections import deque
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from catan_ai.engine import Game, RESOURCES  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from catan_ai.unified_graph_features import HEXES, PLAYER_START, GLOBAL  # noqa: E402
from catan_ai.unified_history import HISTORY, history_ids  # noqa: E402
from scripts.joint_events import PublicHistory  # noqa: E402
from scripts.joint_inputs import BoardEncoder, joint_inputs  # noqa: E402
from scripts.joint_public_features import PublicEncoder  # noqa: E402
from tools.openhex.state import Seats  # noqa: E402


def test_native_and_openhex_steals_follow_observer_and_remain_distinct():
    encoder = PublicEncoder()
    ids = set()
    colors = ['orange', 'white', 'blue', 'red']
    for a in range(4):
        for v in range(4):
            if a == v:
                continue
            rotations = set()
            for seat in range(4):
                actor, victim = (a+seat) % 4, (v+seat) % 4
                event = dict(seat=actor, action=dict(type='steal', victim=victim))
                public = PublicHistory.__new__(PublicHistory)
                public.seats, public.events = Seats(colors), deque()
                public.consume(dict(type='resourceStolen', player=colors[actor], target=colors[victim], resource='ore'))
                tokens = encoder.history([event], seat)
                assert tokens == encoder.history(tuple(public.events), seat)
                assert tokens[:-1] == [0]*(HISTORY-1)
                assert event['action']['victim'] == victim
                rotations.add(tokens[-1])
            assert len(rotations) == 1
            ids.update(rotations)
    assert len(ids) == 12 and 0 not in ids


def test_old_collision_and_private_fields():
    # Same absolute victim and same relative thief, but only the first observer was robbed.
    first = dict(seat=1, action=dict(type='steal', victim=0))
    second = dict(seat=2, action=dict(type='steal', victim=0))
    assert history_ids([first], 0) == history_ids([second], 1)
    enc = PublicEncoder()
    assert enc.history([first], 0) != enc.history([second], 1)
    discard = dict(seat=3, action=dict(type='discard', resource='ore'))
    events = [discard]*HISTORY + [second, discard]
    private = deepcopy(events)
    private[-2]['resource_deltas'] = [{'wood': 1}]
    private[-1]['action']['resource'] = 'wood'
    assert enc.history(events, 1) == enc.history(private, 1)
    assert enc.history(events, 1)[-1] == history_ids([discard], 1)[-1]
    with pytest.raises(ValueError):
        enc.history([dict(seat=1, action=dict(type='steal', victim=4))], 0)


def test_public_graph_isolation_across_seats_boards_and_hidden_hands():
    new, old = PublicEncoder(), BoardEncoder()
    for seed in (172, 173):
        game = Game.new(list('abcd'), seed)
        for seat in range(4):
            view = replace(Observation.from_game(game, seat), longest_road_holder=(seat+2)%4,
                           largest_army_holder=(seat+3)%4)
            prior = joint_inputs(view, encoder=old)
            item = joint_inputs(view, encoder=new)
            assert item['actions'] == prior['actions'] and item['history'] == prior['history']
            expected = prior['graph'].copy()
            for i, tile in enumerate(view.board.tiles):
                expected[i, 8] = sum(a+b == tile.number for a in range(1, 7) for b in range(1, 7))/36
            expected[PLAYER_START+2, 18] = expected[PLAYER_START+3, 19] = 1
            np.testing.assert_array_equal(item['graph'], expected)
            players = tuple(p if i == seat else replace(p, resources={r: 99 for r in RESOURCES},
                            development=('victory_point',)) for i, p in enumerate(view.players))
            np.testing.assert_array_equal(new.graph(replace(view, players=players)), expected)
            cleared = new.graph(replace(view, longest_road_holder=None, largest_army_holder=None))
            assert not cleared[PLAYER_START:GLOBAL, 18:20].any()
            assert not prior['graph'][:HEXES, 8].any()


def test_sealed_openhex_replay_preserves_every_label_and_menu():
    from scripts.joint_openhex import continuation_games, openhex_rows

    root = Path('runs/greedy')
    if not (root/'ready.json').is_file() or not Path('runs/external/openhex').exists():
        pytest.skip('requires the local sealed Greedy continuation and OpenHex')
    replay = next(continuation_games(root, 0))
    opts = dict(typed=True, static=True, owned=True)
    old = openhex_rows(deepcopy(replay), encoder=BoardEncoder(), **opts)
    new = openhex_rows(deepcopy(replay), encoder=PublicEncoder(), **opts)
    assert len(new) == len(old) > 0
    for (before, target), (after, actual) in zip(old, new, strict=True):
        assert before['actions'] == after['actions']
        assert target == actual
        graph = after['graph'].copy()
        graph[:HEXES, 8] = 0
        graph[PLAYER_START:GLOBAL, 18:20] = 0
        np.testing.assert_array_equal(before['graph'], graph)


def test_native_replay_matches_live_observations():
    import random
    from catan_ai.bots import HeuristicBot
    from scripts.joint_native import native_rows

    game = Game.new(list('abcd'), 172)
    bot = HeuristicBot(random.Random(172))
    enc = PublicEncoder()
    moves, expected = [], []
    while game.winner is None:
        assert len(moves) < 2000
        seat = game.current
        view = Observation.from_game(game, seat)
        action = bot.choose(view, seat)
        expected.append(joint_inputs(view, encoder=enc))
        moves.append([seat, action, {}])
        game.apply(seat, action)
    record = dict(seed=172, players=list('abcd'), actions=moves, winner=game.winner, turns=game.turn)
    actual = [x for x, y in native_rows(record, encoder=PublicEncoder()) if 'policy' in y]
    assert any(a['type'] == 'steal' for _, a, _ in moves)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a['graph'], b['graph'])
        assert a['history'] == b['history'] and a['actions'] == b['actions']


@pytest.mark.parametrize('kind,field', [('offer_trade', 'recipient'), ('settle', 'partner')])
def test_relative_trade_history_preserves_public_terms(kind, field):
    encoder = PublicEncoder()
    terms = dict(give={'ore': 1}, receive={'wood': 1}) if kind == 'offer_trade' else {}
    for other in (0, 2, 3):
        expected = history_ids([dict(seat=1, action={'type': kind, field: other, **terms})], 0)
        for seat in range(4):
            event = dict(seat=(1+seat) % 4, action={'type': kind, field: (other+seat) % 4, **terms})
            original = deepcopy(event)
            assert encoder.history([event], seat) == expected
            assert event == original
    for fields in ({}, {field: None}):
        event = dict(seat=1, action={'type': kind, **terms, **fields})
        assert encoder.history([event], 2) == history_ids([event], 2)
    with pytest.raises(ValueError):
        encoder.history([dict(seat=1, action={'type': kind, field: True})], 0)
