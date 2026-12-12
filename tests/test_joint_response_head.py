from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')
from scripts.joint_response_head import GLOBAL, PLAYER_START, ResponseHead, features, metrics  # noqa: E402


def test_hand_offer_direction_and_mask():
    graph = torch.zeros(2, GLOBAL+1, 35)
    graph[:, GLOBAL, 33] = 1/3
    graph[:, GLOBAL, 28] = .2
    graph[:, GLOBAL, 24] = .2
    graph[0, PLAYER_START, 8] = .1
    tokens = torch.zeros(2, GLOBAL+1, 64)
    logits = torch.tensor([[0.,1.,-1.],[0.,-torch.inf,1.]])
    counts = torch.tensor([[1,1,2],[1,0,3]])
    x = features(graph, tokens, logits, counts)
    assert x.isfinite().all()
    graph[:, PLAYER_START+1, 8:18] = 99
    assert torch.equal(x, features(graph,tokens,logits,counts))
    model = ResponseHead(x.shape[1])
    assert torch.equal(model(x, logits), logits)
    model(x,logits).softmax(1)[:,2].sum().backward()
    assert all(p.grad.isfinite().all() for p in model.parameters())
    assert model(x, logits).softmax(1)[1,1] == 0
    counts[1,1] = 1
    with pytest.raises(ValueError, match='mask'):
        features(graph,tokens,logits,counts)


def test_gate_requires_accept_improvement():
    rows = [([.6,.3,.1],[.2,.7,.1],1,[True]*3),([.6,.1,.3],[.2,.1,.7],2,[True]*3)]
    assert metrics({1:rows})['passed']
    rows[0] = ([.6,.3,.1],[.55,.35,.1],1,[True]*3)
    assert not metrics({1:rows})['passed']
