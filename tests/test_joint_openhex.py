from copy import deepcopy

import pytest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from catan_ai.engine import Game, Resource  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from scripts.joint_inputs import joint_inputs  # noqa: E402
from scripts.joint_openhex import continuation_games, menu  # noqa: E402
from tools.openhex.clone import offer_key  # noqa: E402


def test_public_menu_and_history_hide_private_cards():
    game = Game.new(list('abcd'), 91)
    game.phase = 'actions'
    game.players[0].resources[Resource.BRICK] = 1
    other = deepcopy(game)
    game.players[1].resources[Resource.ORE] = 2
    other.players[1].resources[Resource.WOOL] = 2
    views = [Observation.from_game(g, 0) for g in [game, other]]
    options = [menu('actions', view, max_offers=3) for view in views]
    assert options[0] == options[1]
    assert joint_inputs(views[0], candidates=options[0]) == joint_inputs(views[1], candidates=options[1])
    offer = dict(type='offer_trade', give={'brick': 1}, receive={'ore': 2})
    assert offer in options[0]
    key = offer_key(offer['give'], offer['receive'])
    assert offer not in menu('actions', views[0], max_offers=3, made=[key])
    assert menu('actions', views[0], max_offers=1, made=[key]) == list(views[0].actions)
    assert menu('offer_settle', views[0], acceptors=[3, 1]) == [
        dict(type='settle', partner=p) for p in (None, 1, 3)]


def test_train_boundary_before_touching_replays(tmp_path, monkeypatch):
    import hashlib
    import json
    from scripts import joint_openhex

    with pytest.raises(ValueError, match='unknown continuation'):
        (tmp_path / 'ready.json').write_text('{}')
        next(continuation_games(tmp_path, 0))
    raw = json.dumps(dict(shard_games=2048, selection=dict(train_completed_games=380000))).encode()
    (tmp_path / 'ready.json').write_bytes(raw)
    monkeypatch.setattr(joint_openhex, 'CONTINUATION_SHA', hashlib.sha256(raw).hexdigest())
    for index in (-1, 185, 186):
        with pytest.raises(ValueError, match='held-out'):
            next(continuation_games(tmp_path, index))
