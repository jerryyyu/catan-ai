
import pytest

torch = pytest.importorskip('torch')

from scripts.joint_rank import adjust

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


