from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')
from scripts.joint_payable import Bundle, Payable, compare, supply  # noqa: E402


def test_supply_empty_hand_and_multiple_ask():
    prob = torch.tensor([[[1., 0, 0, 0, 0], [0., 1, 0, 0, 0], [1., 0, 0, 0, 0]]])
    terms = torch.tensor([[[0, 1, 0, 0, 0, 2, 0, 0, 0, 0]]])
    sizes = torch.tensor([[[1.], [3.], [0.]]])
    assert supply(prob, sizes, terms).tolist() == [[[2., 0., 0., 0., 1., 0., 1., 2., 2.]]]


def test_control_is_blind_to_estimates_and_initial_rankings_match():
    torch.manual_seed(2)
    control = Payable(4, False)
    belief = Payable(4, True)
    belief.load_state_dict(control.state_dict())
    context, terms = torch.randn(3, 14), torch.randn(3, 7, 23)
    uniform, estimated = torch.randn(3, 7, 9), torch.randn(3, 7, 9)
    scores = torch.randn(3, 7)
    mask = torch.arange(7).expand(3, 7) < 5

    def f(head, est):
        return head(context, terms, uniform, est, scores, mask)

    original = Bundle.forward(control, context, terms, scores, mask)
    assert torch.equal(original, f(belief, estimated))
    assert torch.equal(original, f(control, estimated))
    with torch.no_grad():
        control.score[-1].weight.fill_(.1)
        control.extra.weight.fill_(.1)
        belief.load_state_dict(control.state_dict())
    assert torch.equal(f(control, estimated), f(control, estimated+1))
    assert not torch.equal(f(belief, estimated), f(belief, estimated+1))
    assert torch.isneginf(f(belief, estimated)[~mask]).all()


def test_rejects_unmatched_and_flat_results():
    a = {'1': [2, 2, 1, 1, 1, 1, 1]}
    assert not compare(a, a)['passed']
    assert compare(a, {'1': [2, 2, 1, 1, 2, 2, 0]})['passed']
    with pytest.raises(ValueError):
        compare(a, {'1': [2, 1, 1, 1, 1, 1, 0]})
