from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from catan_ai.engine import Game, RESOURCES  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from catan_ai.unified_history import history_ids  # noqa: E402
from scripts.joint_inputs import ReplayEncoder, joint_inputs  # noqa: E402
from scripts.joint_openhex import menu, replay_menu  # noqa: E402
from tools.openhex.clone import offer_key  # noqa: E402


def test_incremental_tokens_match_after_roll_and_discard():
    encoder = ReplayEncoder()
    events = []
    for i in range(64):
        events.append(dict(seat=i % 4, action=dict(type='roll')))
        assert encoder.history(events, 0) == history_ids(events, 0)
        events[-1]['rolled'] = 7
        events.append(dict(seat=i % 4, action=dict(type='discard', resource='ore')))
        for seat in range(4):
            assert encoder.history(events, seat) == history_ids(events, seat)


def test_offers_preserve_order_repetition_filter_and_isolation():
    game = Game.new(list('abcd'), 172)
    game.phase = 'actions'
    game.players[0].resources = dict(zip(RESOURCES, [1, 3, 2, 0, 1]))
    obs = Observation.from_game(game, 0)
    first = replay_menu('actions', obs, max_offers=3)
    key = offer_key(first[-1]['give'], first[-1]['receive'])
    first[-1]['give'].clear()
    for made in ([], [key], [key]*3):
        assert replay_menu('actions', obs, max_offers=3, made=made) == menu('actions', obs, max_offers=3, made=made)


def test_cache_graph_bits_match_reference_during_setup():
    game = Game.new(list('abcd'), 172)
    encoder = ReplayEncoder()
    while game.phase.startswith('setup'):
        obs = Observation.from_game(game, game.current)
        slow = joint_inputs(obs)
        fast = joint_inputs(obs, encoder=encoder)
        assert fast['graph'].tobytes() == np.array(slow['graph'], dtype=np.float32).tobytes()
        assert fast['actions'] == slow['actions'] and fast['history'] == slow['history']
        game.apply(game.current, obs.actions[0])


def test_offer_template_parity_all_supported_hand_thresholds():
    from itertools import product
    from types import SimpleNamespace

    for counts in product(range(4), repeat=5):
        player = SimpleNamespace(resources=dict(zip(RESOURCES, counts, strict=True)))
        obs = SimpleNamespace(seat=0, players=[player], actions=())
        assert replay_menu('actions', obs, max_offers=1) == menu('actions', obs, max_offers=1)


def test_static_cache_does_not_retain_robber_hand_or_pieces():
    from dataclasses import replace
    from scripts.joint_inputs import BoardEncoder
    from catan_ai.unified_graph_features import graph_features

    cached = BoardEncoder()
    for seed in (172, 173):
        game = Game.new(list('abcd'), seed)
        prior = []
        while game.phase.startswith('setup'):
            obs = Observation.from_game(game, game.current)
            for i in (None, 0, 18):
                view = replace(obs, robber_tile=i, board=replace(obs.board))
                expected = np.asarray(graph_features(view), dtype=np.float32)
                actual = cached.graph(view)
                assert actual.tobytes() == expected.tobytes()
                prior.append((actual, expected))
            game.apply(game.current, obs.actions[0])
        game.players[0].resources = dict(zip(RESOURCES, [1, 2, 3, 4, 5]))
        for seat in range(4):
            view = Observation.from_game(game, seat)
            assert cached.graph(view).tobytes() == np.asarray(graph_features(view), dtype=np.float32).tobytes()
        for actual, expected in prior:
            assert actual.tobytes() == expected.tobytes()
        cached.graph(view).fill(999.)
        assert cached.graph(view).tobytes() == np.asarray(graph_features(view), dtype=np.float32).tobytes()
