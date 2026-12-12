"""Shared graph transformer with candidate-specific decision heads."""

import torch
from torch import nn
from torch.nn import functional as F

from catan_ai.engine import RESOURCES
from .joint_inputs import HEADS, KINDS
from catan_ai.unified_graph import GraphPolicyValue
from catan_ai.unified_graph_features import GLOBAL, PLAYER_START, PLAYERS


class JointModel(GraphPolicyValue):
    def __init__(self, layout, width=64):
        super().__init__(layout, width)
        self.action_kind = nn.Embedding(len(KINDS), width)
        self.bundle = nn.Linear(2 * len(RESOURCES), width, bias=False)
        # Score ordinary moves and proposals in the same decision softmax.
        self.policy = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, len(HEADS)))
        self.placement_value = nn.Linear(width, PLAYERS)
        self.belief = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, len(RESOURCES)))

    def policy_logits(self, tokens, actions, legal_mask):
        node, kind, first, second, card, route = actions[..., :6].unbind(-1)
        chosen = tokens.gather(1, node.unsqueeze(-1).expand(-1, -1, tokens.size(-1)))
        action = (chosen + self.action_kind(kind) + self.resources(first) + self.second_resource(second)
                  + self.card(card) + self.bundle(actions[..., 6:].to(tokens.dtype)))
        context = tokens[:, GLOBAL:GLOBAL + 1].expand_as(action)
        scores = self.policy(torch.cat((action, context), -1)).gather(-1, route.unsqueeze(-1)).squeeze(-1)
        return scores.masked_fill(~legal_mask, torch.finfo(scores.dtype).min)

    def forward(self, graph, history, actions, legal_mask):
        tokens = self.encode(graph, history)
        root = tokens[:, GLOBAL]
        opponents = tokens[:, PLAYER_START + 1:GLOBAL]
        pairs = torch.cat((opponents, root.unsqueeze(1).expand_as(opponents)), -1)
        return dict(policy=self.policy_logits(tokens, actions, legal_mask), value=self.value(root),
                    placement_value=self.placement_value(root), belief=self.belief(pairs))


def joint_losses(outputs, targets):
    """-100 skips a categorical label. Belief targets are counts, zero for unknown/empty hands."""
    losses = {}
    for name in ('policy', 'value', 'placement_value'):
        y = targets[name]
        losses[name] = F.cross_entropy(outputs[name], y, reduction='sum') / y.ne(-100).sum().clamp_min(1)
    counts = targets['belief'].float()
    losses['belief'] = -(counts * outputs['belief'].log_softmax(-1)).sum() / counts.sum().clamp_min(1)
    return losses


def collate_joint(rows):
    """No-action afterstates and rows with missing supervision share the same batch."""
    inputs, targets = zip(*rows)
    width = max(1, max(len(x['actions']) for x in inputs))
    actions = torch.zeros(len(rows), width, 6 + 2 * len(RESOURCES), dtype=torch.long)
    legal = torch.zeros(len(rows), width, dtype=torch.bool)
    for i, (x, y) in enumerate(rows):
        n = len(x['actions'])
        if y.get('policy', -100) != -100 and y['policy'] not in range(n):
            raise ValueError('policy target outside candidates')
        if n:
            actions[i, :n] = torch.tensor(x['actions'])
            legal[i, :n] = True
    labels = {k: torch.tensor([y.get(k, -100) for y in targets])
              for k in ('value', 'placement_value', 'policy')}
    empty = [[0] * len(RESOURCES)] * (PLAYERS - 1)
    labels['belief'] = torch.tensor([y.get('belief', empty) for y in targets])
    return dict(graph=torch.tensor([x['graph'] for x in inputs], dtype=torch.float32),
                history=torch.tensor([x['history'] for x in inputs]), actions=actions, legal_mask=legal), labels
