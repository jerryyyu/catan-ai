"""Actor-relative production features for value ablations on cached observation graphs."""

import torch
from torch import nn

from catan_ai.unified_graph_features import EDGE_START, FEATURES, GLOBAL, HEXES, VERTEX_START, VERTICES


class Production(nn.Module):
    """Return [batch, seat offset, 11] public features, before possible bank shortages.

    The first five columns count expected cards per roll by resource with the
    robber in place. The next five measure the production suppressed by it.
    The last is the probability of receiving any production on a single roll.
    Multiple producing hexes on one number count as one hit.
    """

    def __init__(self, layout):
        super().__init__()
        tiles, _ = layout
        incidence = torch.zeros(HEXES, VERTICES)
        if len(tiles) != HEXES:
            raise ValueError("expected base board")
        for i, vertices in enumerate(tiles):
            if len(set(vertices)) != 6 or len(vertices) != 6 or any(v < 0 or v >= VERTICES for v in vertices):
                raise ValueError("bad hex incidence")
            incidence[i, list(vertices)] = 1
        self.register_buffer("incidence", incidence, persistent=False)
        rolls = torch.tensor([2, 3, 4, 5, 6, 8, 9, 10, 11, 12], dtype=torch.float32)
        self.register_buffer("rolls", rolls, persistent=False)
        self.register_buffer("prob", (6 - (rolls - 7).abs()) / 36, persistent=False)

    def forward(self, graph):
        if graph.ndim != 3 or graph.shape[1:] != (GLOBAL + 1, FEATURES) or graph.dtype != torch.float32:
            raise ValueError("expected float32 observation batch")
        hexes = graph[:, :HEXES]
        vertices = graph[:, VERTEX_START:EDGE_START]
        pieces = vertices[:, :, :4] * (vertices[:, :, 4:5] + 2 * vertices[:, :, 5:6])
        claims = (self.incidence @ pieces).transpose(1, 2)
        matching = ((hexes[:, :, 6:7] * 12).round() == self.rolls).float()
        expected = hexes[:, :, 1:6] * (matching @ self.prob).unsqueeze(-1)
        blocked = claims * hexes[:, None, :, 7]
        active = claims - blocked
        hit = ((active @ matching) > 0).float() @ self.prob
        return torch.cat((active @ expected, blocked @ expected, hit.unsqueeze(-1)), dim=-1)
