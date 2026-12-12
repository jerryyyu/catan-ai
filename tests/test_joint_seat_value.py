from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')
from scripts.joint_seat_value import (  # noqa: E402
    GLOBAL, PLAYER_START, VERTEX_START, SeatValue, board_layout, incidence, inputs, metrics, public_features,
)


def test_incidence_ownership_production_and_robber():
    layout = board_layout()
    matrix = incidence(layout)
    g = torch.zeros(1,GLOBAL+1,35)
    v = VERTEX_START+layout[0][0][0]
    g[0,v,[1,5,7]] = 1
    g[0,0,2] = 1
    g[0,0,6] = 6/12
    g[0,0,7] = 1
    features = public_features(g,matrix)
    assert features[0,1,1].item() == pytest.approx(10/36)
    assert features[0,1,6] == features[0,1,1]
    assert features[0,1,11] == 1
    assert features[0,0].sum() == 0


def test_residual_starts_at_parent_and_ignores_hidden_opponent_cards():
    matrix = incidence(board_layout())
    g = torch.zeros(2,GLOBAL+1,35)
    tokens = torch.randn(2,GLOBAL+1,64)
    logits = torch.randn(2,4)
    a = inputs(g,tokens,logits,matrix)
    g[:,PLAYER_START+1:GLOBAL,8:18] = 10
    assert torch.equal(a,inputs(g,tokens,logits,matrix))
    head = SeatValue()
    assert torch.equal(head(a,logits),logits)
    head.net[-1].weight.data.fill_(1)
    b = a.clone()
    b[:,:,-19:] = 10
    assert torch.equal(head(a,logits,production=False),head(b,logits,production=False))


def test_gate_demands_both_controls():
    row = dict(points=8, actor=[.6,.5,.7,.8], winner=0, nll=[1.,.8,.6])
    assert metrics({1:[row]})['passed']
    row['actor'][0] = .9
    assert not metrics({1:[row]})['passed']
