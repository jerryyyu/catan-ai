"""Frozen-encoder S1 training primitives. Cache one forward per decision for both arms."""
from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn

from scripts.joint_inputs import HEADS
from scripts.joint_model import collate_joint

ROUTE = HEADS.index('policy')


@dataclass(frozen=True)
class Batch:
    features: torch.Tensor
    baseline: torch.Tensor
    legal: torch.Tensor
    policy: torch.Tensor
    support: torch.Tensor
    labels: torch.Tensor


@torch.no_grad()
def batch(model, examples):
    """Consume #330 (decision, inputs, target) records. Model must be private to this worker."""
    if model.training or not examples:
        raise ValueError('need an eval-mode encoder and nonempty batch')
    x, _ = collate_joint([(data, {}) for _, data, _ in examples])
    legal = x['legal_mask']
    policy = legal & (x['actions'][..., 5] == ROUTE)
    support = torch.zeros_like(legal)
    labels = torch.zeros((2, *legal.shape), dtype=torch.float32)
    for i, (_, data, target) in enumerate(examples):
        if (target.menu_size != len(data['actions']) or len(target.support) < 2
                or tuple(sorted(set(target.support))) != target.support
                or target.support[0] < 0 or target.support[-1] >= target.menu_size
                or len(target.hard) != len(target.support) or len(target.soft) != len(target.support)):
            raise ValueError('bad target support')
        idx = list(target.support)
        support[i, idx] = True
        labels[:, i, idx] = torch.tensor([target.hard, target.soft])
    if ((support & ~policy).any() or not torch.isfinite(labels).all() or (labels < 0).any()
            or not torch.allclose(labels.sum(-1), torch.ones_like(labels.sum(-1)), atol=1e-6, rtol=0)
            or not (labels[0] == 1).any(-1).all()):
        raise ValueError('invalid policy route or target distribution')

    device = next(model.parameters()).device
    captured = []
    # Reuse the exact candidate construction in JointModel.policy_logits.
    handle = model.policy.register_forward_pre_hook(lambda module, args: captured.append(args[0]))
    try:
        tokens = model.encode(x['graph'].to(device), x['history'].to(device))
        base = model.policy_logits(tokens, x['actions'].to(device), legal.to(device))
    finally:
        handle.remove()
    features, = captured
    return Batch(features, base, legal.to(device), policy.to(device), support.to(device), labels.to(device))


class Twins(nn.Module):
    """Distinct readouts with identical initialization. Only ordinary action logits can change."""

    def __init__(self, parent):
        super().__init__()
        self.heads = nn.ModuleList([deepcopy(parent.policy).requires_grad_(True) for _ in range(2)])

    def forward(self, data):
        scores = torch.stack([head(data.features)[..., ROUTE] for head in self.heads])
        return torch.where(data.policy, scores, data.baseline)

    def objective(self, data):
        scores = self(data).float().masked_fill(~data.support, -torch.inf)
        logp = scores.log_softmax(-1).masked_fill(~data.support, 0.)
        return -(data.labels * logp).sum(-1).mean(-1)

    @torch.no_grad()
    def metrics(self, data):
        """Full legal menu, hard teacher choice, one observation per decision for paired analysis."""
        scores = torch.cat((data.baseline.unsqueeze(0), self(data))).float()
        scores = scores.masked_fill(~data.legal, -torch.inf)
        selected = data.labels[0].argmax(-1).expand(scores.shape[0], -1)
        nll = -scores.log_softmax(-1).gather(-1, selected.unsqueeze(-1)).squeeze(-1)
        return nll, scores.argmax(-1) == selected


def update(twins, optimizer, data, *, clip):
    """Independent clipping prevents the soft arm's gradient scale affecting the hard arm."""
    optimizer.zero_grad(set_to_none=True)
    loss = twins.objective(data)
    if not torch.isfinite(loss).all() or not 0 < clip < float('inf'):
        raise ValueError('invalid loss or gradient cap')
    loss.sum().backward()
    norms = [nn.utils.clip_grad_norm_(head.parameters(), clip, error_if_nonfinite=True) for head in twins.heads]
    optimizer.step()
    return loss.detach(), torch.stack(norms)
