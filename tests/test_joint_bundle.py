from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')
from scripts.joint_bundle import Bundle, GLOBAL, PLAYER_START, features, rank_slots, summarize  # noqa: E402


def test_slot_order_padding_ties_and_unchanged_ordinary_actions():
    scores = torch.tensor([[2., 1., 1., 3., -torch.inf], [1., 4., 3., 2., 0.]])
    offers = torch.tensor([[True, False, True, False, False], [False, False, False, False, True]])
    revised = torch.tensor([[0., 80., 3., 90., 100.], [5., 6., 7., 8., -5.]])
    assert rank_slots(scores, offers, revised).tolist() == [[3, 2, 1, 0, 4], [1, 2, 3, 0, 4]]
    assert torch.equal(rank_slots(scores, offers, scores), scores.argsort(1, descending=True))


def test_conditional_features_and_zero_residual():
    graph = torch.zeros(1, GLOBAL+1, 35)
    graph[0, PLAYER_START, 8] = .2
    tokens = torch.zeros(1, GLOBAL+1, 16)
    actions = torch.zeros(1, 3, 16, dtype=torch.long)
    actions[0, 0, 6] = actions[0, 0, 12] = 1
    context, terms = features(graph, tokens, actions)
    assert terms[0, 0, 10:15].tolist() == [1, 1, 0, 0, 0]
    scores = torch.tensor([[1., 2., 3.]])
    offers = torch.tensor([[True, True, False]])
    model = Bundle(16)
    out = model(context, terms, scores, offers)
    assert torch.equal(out, scores.masked_fill(~offers, -torch.inf))
    torch.nn.functional.cross_entropy(out, torch.tensor([0])).backward()
    assert model.score[-1].weight.grad.abs().sum() > 0


def test_offer_misses_include_decisions_without_trade_slots():
    cfg = dict(seed=172, bootstrap=100, minimum_top4_gain=.01, minimum_bundle_gain=.02)
    games = {s: [10, 7, 2, 1, 4, 2, 3] for s in range(10)}
    result = summarize(games, cfg)
    assert result['passed'] and result['no_slot'] == result['wrong_bundle'] == 30
    assert result['top4']['revised'] == .4
    assert result['bundle']['gain_ci95'] == pytest.approx([.1, .1])
    games[1][-1] = 0
    with pytest.raises(ValueError):
        summarize(games, cfg)
