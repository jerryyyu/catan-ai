from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')
from scripts.joint_response_head import GLOBAL, PLAYER_START  # noqa: E402
from scripts.joint_response_play import CFG, FIT, ResponseHead, select, validate  # noqa: E402


def menu(affordable=True, counter=True):
    graph = torch.zeros(1, GLOBAL+1, 35)
    graph[:, GLOBAL, 33] = 1/3
    graph[:, GLOBAL, 28] = .2
    graph[:, PLAYER_START, 8] = .1 if affordable else 0
    masks = torch.tensor([[[1,0,0,0],[0,affordable,0,0],[0,0,counter,counter]]], dtype=torch.bool)
    z = torch.tensor([[1.,0.,-1.]]).masked_fill(~masks.any(2), -torch.inf)
    return graph, torch.zeros(1, GLOBAL+1, 64), z, masks, torch.tensor([[100.,90.,1.,4.]])


@pytest.mark.parametrize('kind,index', [(0,0),(1,1),(2,3)])
def test_response_class_then_counter_terms(kind, index):
    head = ResponseHead(264)
    assert select(head, *menu())[0] == 0
    with torch.no_grad():
        head.net[-1].bias[kind] = 10.
    idx, diag = select(head, *menu())
    assert idx == index and diag['learned']
    assert select(head, *menu(False))[0] != 1
    idx, diag = select(head, *menu(counter=False))
    assert idx == 0 and not diag['learned']


def test_bad_scores_fail_closed():
    args = menu()
    args[-1][0, 2] = torch.nan
    with pytest.raises(ValueError, match='scores'):
        select(ResponseHead(264), *args)


def test_failed_fit_is_never_served():
    with pytest.raises(ValueError, match='passing offline'):
        validate(dict(revision=dict(head=FIT, dirty=False), config=CFG, backend='cython',
                      truncated_seeds=[], metrics=dict(passed=False)))
