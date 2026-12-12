from dataclasses import replace
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from catan_ai.engine import Game, Resource
from catan_ai.observation import Observation
from catan_ai.tactical import public_projection
from scripts import joint_polished as s
from tools.openhex.arena import check_power


def test_screen_design():
    seen = set()
    for name in s.NAMES:
        cfg = s.template(name)
        assert check_power(cfg)['joint'] >= .90
        start, n = cfg['seeds']
        block = set(range(start, start+n)) | {cfg['smoke_seed']}
        assert n == 2048 and not seen & block and len(block) == n+1
        seen.update(block)


@pytest.mark.parametrize('overall', [{}, {'passed': False}, {'passed': 'true'}, {'passed': 1}])
def test_bind_requires_dev_pass_before_reading_weights(tmp_path, monkeypatch, overall):
    monkeypatch.chdir(tmp_path)
    (tmp_path/'DONE.json').write_text(json.dumps({'overall': overall}))
    with pytest.raises(ValueError, match='DEV gate'):
        s.bind(tmp_path)
    assert not (tmp_path/'runs').exists()


def test_projected_counts_are_public():
    game = Game.new(list('abcd'), 1000)
    game.players[1].resources[Resource.WOOL] = 3
    game.players[2].development.append(('victory_point', 0))
    game.phase = 'actions'
    game.setup_index = 8
    game.rolled = 6
    view = Observation.from_game(game, 0)
    root = public_projection(view)
    root.robber_tile = view.robber_tile
    obs = s.afterstate(view, root, [], [])
    assert obs.players == view.players
    assert obs.rolled == 6 and obs.setup_index == 8
    root.players[1].resources[Resource.ORE] = 9
    assert s.afterstate(view, root, [], []) == obs
    bad = replace(view.players[1], resources={})
    with pytest.raises(ValueError):
        s.afterstate(replace(view, players=(view.players[0], bad, *view.players[2:])), root, [], [])
    a, b = s.variants(obs, [('victory_point', 2), ('knight', 1)], 9)
    assert a == (2/3, None) and b[1].players[0].development == ('knight',)


def test_four_seat_conversion_and_buy():
    torch = pytest.importorskip('torch')
    game = Game.new(list('abcd'), 1001)
    game.phase = 'actions'
    game.players[0].resources = dict.fromkeys(game.players[0].resources, 2)
    view = Observation.from_game(game, 0)

    class Uniform:
        def encode(self, g, h):
            return g

        def value(self, x):
            return torch.zeros((len(x), 4))

    rows = s.score(Uniform(), view, [[], [dict(type='buy_development')]], public_projection(view), [])
    assert len(rows) == 2
    assert [v for _, v, _ in rows] == pytest.approx([-1.09861229]*2)
