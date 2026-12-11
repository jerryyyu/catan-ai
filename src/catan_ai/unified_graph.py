"""Graph policy and value prototype over an acting player's observation."""

import torch
from torch import nn
from torch.nn import functional as F

from .engine import RESOURCES
from .unified_graph_features import (ACTION_TYPES, CARDS, EDGE_START, EDGES, FEATURES, GLOBAL, HEXES, PLAYERS, VERTEX_START,
                                     VERTICES)
from .unified_graph_features import DETERMINISTIC_PLAN_ACTIONS, PHASES, PLAYER_START, decision_inputs, graph_features, topology  # noqa: F401
from .unified_history import HISTORY, VOCAB


def adjacency(layout):
    tiles, edges = layout
    if len(tiles) != HEXES or len(edges) != EDGES:
        raise ValueError('expected the four-player base board')
    connected = torch.eye(GLOBAL + 1, dtype=torch.bool)

    def link(first, second):
        connected[first, second] = connected[second, first] = True

    for tile, vertices in enumerate(tiles):
        for vertex in vertices:
            link(tile, VERTEX_START + vertex)
    for index, (first, second) in enumerate(edges):
        link(EDGE_START + index, VERTEX_START + first)
        link(EDGE_START + index, VERTEX_START + second)
        link(VERTEX_START + first, VERTEX_START + second)
    connected[GLOBAL, PLAYER_START:GLOBAL] = True
    connected[PLAYER_START:GLOBAL, GLOBAL] = True
    return ~connected


class GraphPolicyValue(nn.Module):
    """Share one graph encoding across the masked policy and seat-value heads."""

    def __init__(self, layout, width=64, *, graph=True):
        super().__init__()
        self.register_buffer('local_mask', adjacency(layout), persistent=False)
        node_types = [0] * HEXES + [1] * VERTICES + [2] * EDGES + [3] * PLAYERS + [4]
        self.register_buffer('node_types', torch.tensor(node_types), persistent=False)
        self.use_graph = graph
        self.node_position = nn.Parameter(torch.zeros(GLOBAL + 1, width))
        self.project = nn.Linear(FEATURES, width)
        self.kind = nn.Embedding(5, width)
        self.history = nn.Embedding(VOCAB, width, padding_idx=0)
        self.history_position = nn.Parameter(torch.zeros(HISTORY, width))
        self.local = nn.ModuleList(
            nn.TransformerEncoderLayer(width, 4, width * 2, dropout=0, batch_first=True)
            for _ in range(2)
        )
        self.global_attention = nn.TransformerEncoderLayer(width, 4, width * 2, dropout=0, batch_first=True)
        self.action_kind = nn.Embedding(len(ACTION_TYPES), width)
        self.resources = nn.Embedding(len(RESOURCES) + 1, width, padding_idx=0)
        self.second_resource = nn.Embedding(len(RESOURCES) + 1, width, padding_idx=0)
        self.card = nn.Embedding(len(CARDS) + 1, width, padding_idx=0)
        self.policy = nn.Sequential(nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, 1))
        self.value = nn.Linear(width, PLAYERS)
        self.after_delta = nn.Linear(FEATURES, width, bias=False)
        self.after_value = nn.Sequential(nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, PLAYERS))

    def encode(self, graph, history):
        nodes = self.project(graph) + self.kind(self.node_types) + self.node_position
        for layer in self.local:
            nodes = layer(nodes, src_mask=self.local_mask if self.use_graph else None)
        events = self.history(history) + self.history_position
        padding = F.pad(history.eq(0), (GLOBAL + 1, 0), value=False)
        tokens = self.global_attention(torch.cat((nodes, events), dim=1), src_key_padding_mask=padding)
        return tokens[:, :GLOBAL + 1]

    def policy_logits(self, tokens, actions, legal_mask):
        global_token = tokens[:, GLOBAL]
        node, kind, first, second, card = actions.unbind(-1)
        selected = tokens.gather(1, node.unsqueeze(-1).expand(-1, -1, tokens.size(-1)))
        action = selected + self.action_kind(kind) + self.resources(first) + self.second_resource(second) + self.card(card)
        context = global_token.unsqueeze(1).expand_as(action)
        policy = self.policy(torch.cat((action, context), dim=-1)).squeeze(-1)
        return policy.masked_fill(~legal_mask, torch.finfo(policy.dtype).min)

    def plan_values(self, tokens, root, afterstates):
        """Score a batch of afterstates from one encoding of each root."""
        difference = afterstates - root.unsqueeze(1)
        changed = difference.ne(0).any(-1, keepdim=True)
        delta = self.after_delta(difference)
        pooled = ((delta + tokens.unsqueeze(1)) * changed).sum(-2) / changed.sum(-2).clamp_min(1)
        global_token = tokens[:, GLOBAL].unsqueeze(1).expand_as(pooled)
        return self.after_value(torch.cat((global_token, pooled), dim=-1))

    def forward(self, graph, history, actions, legal_mask):
        tokens = self.encode(graph, history)
        return self.policy_logits(tokens, actions, legal_mask), self.value(tokens[:, GLOBAL])


def collate_decisions(decisions):
    """Batch the variable legal sets; -100 marks decisions without a policy target."""
    width = max(1, max(len(row['inputs']['actions']) for row in decisions))
    actions = torch.zeros((len(decisions), width, 5), dtype=torch.long)
    legal = torch.zeros((len(decisions), width), dtype=torch.bool)
    for index, row in enumerate(decisions):
        options = row['inputs']['actions']
        if options:
            actions[index, :len(options)] = torch.tensor(options)
            legal[index, :len(options)] = True
    return {
        'graph': torch.tensor([row['inputs']['graph'] for row in decisions], dtype=torch.float32),
        'history': torch.tensor([row['inputs']['history'] for row in decisions]),
        'actions': actions, 'legal_mask': legal,
        'policy_target': torch.tensor([row['policy_target'] for row in decisions]),
        'value_target': torch.tensor([row['value_target'] for row in decisions]),
    }



def policy_value_loss(policy, value, policy_target, value_target):
    """Average over labelled decisions separately for each head."""
    eligible = policy_target.ne(-100)
    policy_loss = F.cross_entropy(policy, policy_target, reduction='sum') / eligible.sum().clamp_min(1)
    value_loss = F.cross_entropy(value, value_target)
    return policy_loss, value_loss
