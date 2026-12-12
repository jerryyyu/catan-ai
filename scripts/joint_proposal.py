"""Separate whether to broadcast from which legal bundle to propose."""

from collections import Counter

import torch
from torch import nn

from catan_ai.unified_graph_features import GLOBAL
from scripts.joint_inputs import KINDS
from scripts.joint_model import JointModel

OFFER = KINDS.index('offer_trade')


def factor(scores, legal, offers, gate):
    """Joint log probabilities on mixed menus. Keep single-family scores unchanged."""
    yes, no = legal & offers, legal & ~offers
    mixed = yes.any(-1, keepdim=True) & no.any(-1, keepdim=True)
    floor = torch.finfo(scores.dtype).min

    def conditional(mask):
        # Finite logits keep even empty value-only rows differentiable.
        return scores.masked_fill(~mask, floor).log_softmax(-1)

    group = torch.stack((torch.zeros_like(gate), gate), -1).log_softmax(-1)
    joint = torch.where(offers, conditional(yes) + group[:, 1:2], conditional(no) + group[:, :1])
    return torch.where(mixed, joint, scores).masked_fill(~legal, floor)


class ProposalModel(JointModel):
    def __init__(self, layout, width=64):
        super().__init__(layout, width)
        self.propose = nn.Linear(width, 1)

    def policy_logits(self, tokens, actions, legal_mask):
        scores = super().policy_logits(tokens, actions, legal_mask)
        gate = self.propose(tokens[:, GLOBAL]).squeeze(-1)
        return factor(scores, legal_mask, actions[..., 1].eq(OFFER), gate)


def proposal_counts(logits, kinds, legal, targets):
    """Counts for rows with a supervised choice across both families."""
    yes, no = legal & kinds.eq(OFFER), legal & kinds.ne(OFFER)
    keep = yes.any(1) & no.any(1) & targets.ge(0)
    if not keep.any():
        return Counter()
    scores, yes, no, targets = (x[keep] for x in (logits, yes, no, targets))
    positive = yes.gather(1, targets[:, None]).flatten()
    offers = scores.masked_fill(~yes, -torch.inf)
    other = scores.masked_fill(~no, -torch.inf)
    odds = offers.logsumexp(-1) - other.logsumexp(-1)
    choose = odds > 0
    bundle = offers.argmax(1)
    pick = torch.where(choose, bundle, other.argmax(1))
    loss = nn.functional.binary_cross_entropy_with_logits(odds, positive.float(), reduction='sum')
    return Counter(n=len(targets), positives=int(positive.sum()), hit=int((choose & positive).sum()),
                   false=int((choose & ~positive).sum()), bundle=int(bundle.eq(targets).sum()),
                   exact=int(pick.eq(targets).sum()), exact_offer=int((positive & pick.eq(targets)).sum()),
                   nll=float(loss))


def rates(counts):
    n, pos = counts['n'], counts['positives']
    if not 0 < pos < n:
        raise ValueError('need offer and non-offer examples')
    return dict(counts=dict(counts), binary_nll=counts['nll']/n, recall=counts['hit']/pos,
                false_positive_rate=counts['false']/(n-pos), bundle_accuracy=counts['bundle']/pos,
                exact_offer=counts['exact_offer']/pos, exact=counts['exact']/n, never_offer_binary_accuracy=1-pos/n)


def compare_gate(control, candidate, arm):
    for key in ('n', 'positives'):
        if control['counts'][key] != candidate['counts'][key]:
            raise ValueError('unpaired proposal menus')
    return (candidate['binary_nll'] <= control['binary_nll'] * (1-arm['minimum_gate_reduction'])
            and candidate['recall'] >= arm['minimum_recall']
            and candidate['false_positive_rate'] <= arm['maximum_false_positive_rate']
            and candidate['bundle_accuracy'] >= arm['minimum_bundle_accuracy'])
