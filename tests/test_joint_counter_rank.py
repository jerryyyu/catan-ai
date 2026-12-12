from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')
from scripts.joint_counter_rank import KINDS, counter_mask, redistribute, summarize  # noqa: E402


def test_preserve_ordinary_menu_rejections_accepts_and_illegal_actions():
    actions = torch.zeros(3, 5, 16, dtype=torch.long)
    actions[:, :, 1] = torch.tensor([KINDS.index(k) for k in (
        'reject_trade', 'accept_trade', 'offer_trade', 'offer_trade', 'offer_trade')])
    actions[1, 0, 1] = KINDS.index('end_turn')
    legal = torch.ones(3, 5, dtype=torch.bool)
    legal[:, 4] = False
    legal[2, 0] = False
    mask = counter_mask(actions, legal)
    assert mask.nonzero().tolist() == [[0, 2], [0, 3]]
    old = torch.tensor([[3., 2., 0., 1., -100.]]*3)
    new = redistribute(old, torch.tensor([[1., 0., 10., 1., 100.]]*3), mask)
    assert new[0, 2] > new[0, 3]
    assert torch.equal(new[~mask], old[~mask])
    torch.testing.assert_close(old.softmax(1)[~mask], new.softmax(1)[~mask], atol=2e-6, rtol=0)
    torch.testing.assert_close((old.softmax(1)*mask).sum(1), (new.softmax(1)*mask).sum(1),
                               atol=2e-6, rtol=0)


def test_gate_requires_gain_top1_and_unchanged_other_menus():
    r = dict(totals=[[4, 4, 4], [5, 6, 5], [2, 3, 2]], hits=[1, 2], mass_error=0.)
    assert summarize({1:r})['passed']
    for override in [dict(hits=[2,1]), dict(mass_error=.001),
                     dict(totals=[[4,4,4], [5,6,6], [2,3,3]]),
                     dict(totals=[[4,4,4.01], [5,6,5], [2,3,2]])]:
        assert not summarize({1:dict(r, **override)})['passed']
