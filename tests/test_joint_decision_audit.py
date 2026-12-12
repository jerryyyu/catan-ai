import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')

from scripts.joint_decision_audit import breakdown, KINDS  # noqa: E402


def test_offer_mass_and_conditional_rank_are_distinct():
    offer = KINDS.index('offer_trade')
    logits = torch.tensor([[.4, .35, .25, 10.]]).log().repeat(2, 1)
    kinds = torch.tensor([[0, offer, offer, offer]]).repeat(2, 1)
    result = breakdown(logits, kinds, torch.tensor([[True, True, True, False]]).repeat(2, 1),
                       torch.tensor([1, 2]))
    assert not result['exact'].any() and not result['best_kind'].any()
    assert result['mass_kind'].all()
    assert result['within'].tolist() == [True, False]
    assert result['uniform_within'].tolist() == [.5, .5]
    assert result['offer_probability'].tolist() == pytest.approx([.6, .6])
