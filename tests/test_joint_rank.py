from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')

from scripts.joint_rank import RankProbe, adjust, summarize  # noqa: E402

CFG = dict(prior_weight=.05, max_penalty=.15)
BUY = dict(type='buy_development')
ROAD = dict(type='build_road', edge=[1, 2])
END = dict(type='end_turn')


def test_bounded_prior_preserves_wins_and_does_not_reward_extra_paths():
    rows = [([], 1., None), ([BUY], .95, None), ([ROAD], .7, None), ([ROAD, BUY], .71, None)]
    ranked = adjust(rows, [BUY, ROAD, END], [0., -1., -8.], CFG)
    assert [s for _, s, _ in ranked] == pytest.approx([.85, .95, .65, .66])
    assert adjust([([BUY], float('inf'), None), ([], 2., None)], [BUY, END], [-100., 0.], CFG)[0][1] == float('inf')
    with pytest.raises(ValueError):
        adjust(rows, [BUY, END], [0., 1.], CFG)
    with pytest.raises(ValueError):
        adjust(rows, [BUY, ROAD, END], [float('nan'), 0., 1.], CFG)


def test_paired_gate_requires_both_controls_and_purchase_recall():
    cfg = dict(seed=172, bootstrap=200, games=2, max_p95_ms=2000)
    win = dict(kind='build_city', base_hit=False, hit=False, ranked_hit=True, ranked_ms=5)
    buy = dict(win, kind='buy_development', base_hit=True, hit=True)
    games = {1: [win, win, buy], 2: [win, win, buy]}
    assert summarize(games, cfg)['passed']
    buy['ranked_hit'] = False
    assert not summarize(games, cfg)['passed']
    buy['ranked_hit'] = True
    win['hit'] = True
    assert not summarize(games, cfg)['passed']


def test_rank_probe_real_picker():
    from catan_ai.engine import Game, RESOURCES
    from catan_ai.observation import Observation
    from scripts.joint_model import JointModel
    from scripts.t13_policy_data import board_layout
    import random

    if not Path('checkpoints/value_tiles_va_t12s.npz').exists():
        pytest.skip('requires local release exports')
    game = Game.new(list('abcd'), 172)
    while game.phase.startswith('setup'):
        game.apply(game.current, game.legal_actions(game.current)[0])
    game.phase, game.rolled = 'actions', 6
    game.players[game.current].resources = {r: 4 for r in RESOURCES}
    obs = Observation.from_game(game, game.current)
    torch.manual_seed(172)
    probe = RankProbe(random.Random(172), JointModel(board_layout()).eval(), dict(CFG, width=4, depth=5),
                      lambda: tuple(obs.events))
    result = probe.compare(obs, BUY)
    assert result['pick_kind'] in {a['type'] for a in obs.actions}
    assert probe.prior is None


def test_root_reuse_rescores_menu_and_checks_history_and_graph(monkeypatch):
    from dataclasses import replace
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    from scripts.joint_model import JointModel
    from scripts.joint_beam import model_scores
    from scripts.t13_policy_data import board_layout

    game = Game.new(list('abcd'), 172)
    obs = Observation.from_game(game, game.current)
    model = JointModel(board_layout()).eval()
    original = model.encode
    calls = []

    def count(*args):
        calls.append(1)
        return original(*args)

    subset = obs.actions[:3]
    expected = model_scores(model, obs, subset)
    monkeypatch.setattr(model, 'encode', count)
    cache = {}
    model_scores(model, obs, obs.actions, root_cache=cache)
    assert model_scores(model, obs, subset, root_cache=cache) == expected
    assert len(calls) == 1
    new = replace(obs, events=(*obs.events, dict(seat=obs.seat, action=END)))
    model_scores(model, new, subset, root_cache=cache)
    model_scores(model, replace(obs, robber_tile=(obs.robber_tile+1) % 19), subset, root_cache=cache)
    assert len(calls) == 3


def test_reuse_scope_on_exception(monkeypatch):
    from scripts.joint_reuse import ReusePlanner
    from scripts.joint_rank import RankedPlanner

    bot = object.__new__(ReusePlanner)
    bot.model = torch.nn.Identity().eval()

    def fail(*args):
        assert bot.root_cache == {}
        assert bot._beam_scores(None, [END, dict(type='play_knight')]) == [0., 0.]
        assert bot._beam_scores(None, [ROAD]) == [0.]
        raise RuntimeError('failed picker')

    monkeypatch.setattr(RankedPlanner, '_pick', fail)
    with pytest.raises(RuntimeError, match='failed picker'):
        bot._pick(None, 0)
    assert bot.root_cache is None
