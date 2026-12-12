from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')
from scripts.joint_offer_list import factor, summarize  # noqa: E402


def test_factored_probability_and_unchanged_conditional_ranking():
    legal = torch.tensor([[True, True, True, True, False]])
    offers = torch.tensor([[True, False, True, False, True]])
    scores = torch.tensor([[1., 3., 2., 4., 100.]])
    logits = torch.tensor([1.])
    result = factor(scores, offers, legal, logits)
    assert torch.isneginf(result[~legal]).all()
    assert result.exp().sum().item() == pytest.approx(1.)
    assert result[offers].exp().sum().item() == pytest.approx(logits.sigmoid().item())
    assert result[0, 2] > result[0, 0] and result[0, 3] > result[0, 1]
    mass = torch.logsumexp(scores[offers & legal], 0) - torch.logsumexp(scores[~offers], 0)
    assert torch.allclose(factor(scores, offers, legal, mass[None]).exp(),
                          scores.masked_fill(~legal, -torch.inf).softmax(1))
    with pytest.raises(ValueError):
        factor(scores, offers, legal & offers, logits)


def test_pass_requires_both_offer_and_overall_gain_with_ordinary_guard():
    cfg = dict(seed=1, bootstrap=500, minimum_offer_gain=.02, minimum_total_gain=0.,
               minimum_ordinary_gain=-.01)
    games = {s: [10, 90, 1, 85, 4, 85, 10] for s in range(10)}
    result = summarize(games, cfg)
    assert result['passed']
    assert result['total']['factored'] == .89
    assert result['offer']['gain_ci95'] == pytest.approx([.30, .30])
    for row in games.values():
        row[5] = 84
    assert not summarize(games, cfg)['passed']
    games[0] = [10, 90, 1, 85, 0, 80, 10]
    assert summarize(games, cfg)['total']['n'] == 1000
