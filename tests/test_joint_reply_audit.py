from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')
from scripts.joint_reply_audit import CLASSES, KINDS, classes, summary  # noqa: E402
from scripts.joint_counter_live import pick  # noqa: E402


def test_aggregate_matches_live_and_excludes_unaffordable():
    actions = torch.zeros(3, 4, 16, dtype=torch.long)
    actions[:,:,1] = torch.tensor([KINDS.index(k) for k in (*CLASSES, CLASSES[2])])
    legal = torch.tensor([[1,1,1,1],[1,0,1,0],[1,0,0,0]], dtype=torch.bool)
    scores = torch.tensor([[0.,-.3,-.2,-.3],[0.,9.,-1.,2.],[0.,3.,2.,1.]])
    z, mask = classes(scores, actions, legal)
    p = z.softmax(1)
    for i in range(3):
        values = scores[i,legal[i]]
        index = pick(values, values, mask[i,2,legal[i]])
        assert actions[i,legal[i]][index,1]==KINDS.index(CLASSES[int(p[i].argmax())])
    stats = summary(p.tolist(), mask.sum(2).tolist(), [1,0,0])
    assert stats['accept_trade']['legal']==1 and stats['accept_trade']['actual']==1
    assert stats['accept_trade']['picked']==0 and stats['offer_trade']['picked']==1
    assert stats['reject_trade']['true_positive']==2
    with pytest.raises(ValueError):
        summary(p.tolist(), mask.sum(2).tolist(), [1,1,0])
    actions[0,1,1] = KINDS.index('end_turn')
    with pytest.raises(ValueError):
        classes(scores, actions, legal)
