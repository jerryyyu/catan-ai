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


def test_static_reconstruction_is_scoped_and_detects_board_mutation(monkeypatch):
    import pytest
    from tools.openhex import state
    from scripts.joint_openhex import prepared_reconstruction

    def fake(board):
        return object(), board['tiles'][0]['number']
    monkeypatch.setattr(state, 'engine_board', fake)
    first = {'tiles': [{'number': 5}]}
    second = {'tiles': [{'number': 6}]}
    a = prepared_reconstruction(first)
    b = prepared_reconstruction(second)
    assert a.__kwdefaults__ == state.reconstruct.__kwdefaults__
    assert state.reconstruct.__globals__['engine_board'] is fake
    lookup = a.__globals__['engine_board']
    assert lookup(first) is lookup(first)
    assert b.__globals__['engine_board'](second)[1] == 6
    first['tiles'][0]['number'] = 6
    with pytest.raises(ValueError, match='static replay board changed'):
        lookup(first)


def test_static_replay_matches_sealed_game():
    import pytest
    from zipfile import ZipFile
    from scripts.joint_cache import fold
    from scripts.joint_openhex import continuation_games
    root = Path('runs/data')
    if not (root/'greedy/ready.json').exists():
        pytest.skip('requires pinned local training data')
    game = next(continuation_games(root/'greedy', 0))
    _, packed = fold(('greedy', game), board_cache=True, static=True)
    with ZipFile(root/'cache/greedy-0/games.zip') as archive:
        assert packed == archive.read(str(game['seed']))
    assert fold(("greedy", game), board_cache=True, static=True, owned=True)[1] == packed


def test_owned_view_matches_filter_without_changing_reference():
    import copy
    import pytest
    if not Path('runs/external/openhex/firebase/functions/services/hidden_info.py').exists():
        pytest.skip('requires pinned OpenHex')
    from scripts.joint_openhex import ohr, owned_view
    ohr.reference()
    source = dict(players=[
        dict(color=str(i), hand={'wood': i+1}, devCards={'knight': i},
             devCardsBoughtThisTurn={'knight': 1}) for i in range(4)],
        devCardDeck={'knight': 5}, balancedDice={'deck': [[2, 3], [4, 1]]},
        board={'roads': [{'vertices': [1, 2]}], 'robber': [0, 0, 0]})
    original = copy.deepcopy(source)
    for i in range(4):
        actual = owned_view(copy.deepcopy(source), str(i))
        assert actual == ohr.seat_view(source, str(i))
        assert source == original
        assert actual['balancedDice'] == {'remaining': 2}
        assert actual['devCardDeck'] == {'remaining': 5}
        for j, p in enumerate(actual['players']):
            if j == i:
                assert p == original['players'][i]
            else:
                assert not p['hand'] and not p['devCards'] and not p['devCardsBoughtThisTurn']
                assert (p['handSize'], p['devCardCount']) == (j+1, j)
