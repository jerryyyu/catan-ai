from pathlib import Path
import random
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts.joint_redraw import compare, draws, select  # noqa: E402


def game():
    actions = np.zeros((10, 16), dtype=int)
    actions[6, 1] = 1
    actions[7, 5] = 1
    labels = np.full((10, 3), -1, dtype=int)
    labels[:9, 0] = 0
    labels[8, 2] = 1
    return dict(actions=actions, labels=labels, offsets=np.arange(11))


def test_swap_only_unprotected_repeats_same_kind_and_route():
    g = game()
    old = {0, 1, 2, 3, 4, 8, 9}
    now = {0, 1, 2, 8, 9}
    assert compare(g, old, now, [0], 1) == dict(rows=5, baseline=0, redraw=1,
                                                swaps=[1], replacements=[5])
    assert compare(g, set(), now, [0], 1)['redraw'] == 4


def test_panel_matches_full_epoch_including_skipped_games():
    cfg = dict(seed=13, uniform_value_rows=2, samples_per_route=[2, 1, 1, 1, 1],
               placement_afterstates=1)
    g = game()
    train = [('a', i) for i in range(20)]
    panel = {i: g for _, i in train if i % 3 == 0}
    picks = dict(draws(train, dict.fromkeys(range(20), 10), panel, cfg))
    rng = random.Random(14)
    rng.shuffle(train)
    for _, seed in train:
        rows = select(g, cfg, rng, (random.Random(f'13/{seed}'), 1))
        if seed in panel:
            assert set(rows) == picks[seed][0]
    assert picks.keys() == panel.keys()
