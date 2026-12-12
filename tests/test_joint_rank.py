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
