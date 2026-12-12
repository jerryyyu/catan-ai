from pathlib import Path
import random
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts.joint_quota import KINDS, paired, masks, summary  # noqa: E402
from scripts.joint_inputs import HEADS  # noqa: E402


def test_same_slots_no_replacement_of_masked_or_uniform_draws():
    actions = np.zeros((12, 16), int)
    actions[::2, 1] = KINDS.index('offer_trade')
    actions[::2, 5] = HEADS.index('proposal')
    actions[1::2, 1] = KINDS.index('end_turn')
    actions[[9, 11], 1] = KINDS.index('reject_trade')
    labels = np.full((6, 3), -100)
    labels[:5, 0] = 0
    data = dict(labels=labels, actions=actions, offsets=np.arange(0, 13, 2))
    assert masks(data)[0].tolist() == [False]*4+[True, False]
    cfg = dict(seed=1, uniform_value_rows=1, samples_per_route=[0, 0, 2, 0, 0], placement_afterstates=0)
    swaps = 0
    for seed in range(20):
        rng = random.Random(2)
        old, new = paired(data, cfg, rng, seed)
        expected = random.Random(2)
        protected = expected.sample(range(6), 1)[0]
        assert rng.getstate() == expected.getstate()
        assert len(old) == len(new) == len(set(new))
        assert protected in new and 5 not in new
        if 4 in old:
            assert new == old
        else:
            assert set(new)-set(old) == {4}
            swaps += 1
    assert swaps > 0


def test_quota_gate_guards_regular_offers_and_replies():
    rows = [[1, 1, 1], [1, 1, 1], [1, 1, .9]]
    assert summary({1: rows}, [2, 3])['passed']
    assert not summary({1: rows}, [2, 2])['passed']
    for i in (0, 1):
        changed = rows.copy()
        changed[i] = [1, 1, 1.02]
        assert not summary({1: changed}, [2, 3])['passed']
