"""The policy network of the hybrid picker: a graph transformer over the board and recent public events.

Attribute names are the release exports' parameter keys, which load strictly. Only ``policy_logits`` serves; the value
and belief heads are carried because the exports hold them.
"""
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from catan_ai.engine import RESOURCES, Game
from catan_ai.unified_graph_features import (CARDS, EDGE_START, EDGES, FEATURES, GLOBAL, HEXES,
                                             PLAYER_START, PLAYERS, VERTEX_START, VERTICES, topology)
from catan_ai.unified_history import HISTORY, VOCAB
from scripts.joint_inputs import HEADS, KINDS

Layout = tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, int], ...]]


def board_layout() -> Layout:
    """The base board's incidence layout, the same on every board."""
    return topology(Game.new(list('abcd'), 0).board)


def adjacency(layout: Layout) -> Tensor:
    """True where two graph nodes may not attend to each other."""
    tiles, edges = layout
    if len(tiles) != HEXES or len(edges) != EDGES:
        raise ValueError('expected the four-player base board')
    connected = torch.eye(GLOBAL + 1, dtype=torch.bool)

    def link(first: int, second: int) -> None:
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


class JointModel(nn.Module):
    def __init__(self, layout: Layout, width: int = 64):
        super().__init__()
        node_types = [0] * HEXES + [1] * VERTICES + [2] * EDGES + [3] * PLAYERS + [4]
        self.register_buffer('local_mask', adjacency(layout), persistent=False)
        self.register_buffer('node_types', torch.tensor(node_types), persistent=False)

        def layer() -> nn.TransformerEncoderLayer:
            return nn.TransformerEncoderLayer(width, 4, width * 2, dropout=0, batch_first=True)

        def head(size: int) -> nn.Sequential:
            return nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, size))

        self.node_position = nn.Parameter(torch.zeros(GLOBAL + 1, width))
        self.project = nn.Linear(FEATURES, width)
        self.kind = nn.Embedding(5, width)
        self.history = nn.Embedding(VOCAB, width, padding_idx=0)
        self.history_position = nn.Parameter(torch.zeros(HISTORY, width))
        self.local = nn.ModuleList(layer() for _ in range(2))
        self.global_attention = layer()
        self.action_kind = nn.Embedding(len(KINDS), width)
        self.resources = nn.Embedding(len(RESOURCES) + 1, width, padding_idx=0)
        self.second_resource = nn.Embedding(len(RESOURCES) + 1, width, padding_idx=0)
        self.card = nn.Embedding(len(CARDS) + 1, width, padding_idx=0)
        self.bundle = nn.Linear(2 * len(RESOURCES), width, bias=False)
        self.policy = head(len(HEADS))                 # ordinary moves and proposals share one decision softmax
        self.value = nn.Linear(width, PLAYERS)
        self.placement_value = nn.Linear(width, PLAYERS)
        self.belief = head(len(RESOURCES))
        self.after_delta = nn.Linear(FEATURES, width, bias=False)
        self.after_value = head(PLAYERS)

    def encode(self, graph: Tensor, history: Tensor) -> Tensor:
        """[batch, nodes, width] tokens of the board graph after it has read the event history."""
        nodes = self.project(graph) + self.kind(self.node_types) + self.node_position
        for layer in self.local:
            nodes = layer(nodes, src_mask=self.local_mask)
        events = self.history(history) + self.history_position
        padding = F.pad(history.eq(0), (GLOBAL + 1, 0), value=False)
        return self.global_attention(torch.cat((nodes, events), dim=1), src_key_padding_mask=padding)[:, :GLOBAL + 1]

    def policy_logits(self, tokens: Tensor, actions: Tensor, legal_mask: Tensor) -> Tensor:
        node, kind, first, second, card, route = actions[..., :6].unbind(-1)
        chosen = tokens.gather(1, node.unsqueeze(-1).expand(-1, -1, tokens.size(-1)))
        action = (chosen + self.action_kind(kind) + self.resources(first) + self.second_resource(second)
                  + self.card(card) + self.bundle(actions[..., 6:].to(tokens.dtype)))
        context = tokens[:, GLOBAL:GLOBAL + 1].expand_as(action)
        scores = self.policy(torch.cat((action, context), -1)).gather(-1, route.unsqueeze(-1)).squeeze(-1)
        return scores.masked_fill(~legal_mask, torch.finfo(scores.dtype).min)
