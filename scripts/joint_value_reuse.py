"""Offline CPU value inference for a menu of plans. No state survives the call."""

import torch
from torch.nn import functional as F

from catan_ai.unified_graph_features import GLOBAL, PLAYER_START
from scripts.joint_query import attention


@torch.inference_mode()
def menu_logits(model, graph, history):
    """Share only byte-identical board inputs across disconnected local layers."""
    if model.training or not model.use_graph or not len(graph):
        raise ValueError("expected a nonempty graph menu in eval mode")
    if graph.device.type != "cpu" or graph.dtype != torch.float32:
        raise ValueError("expected CPU float32 features")
    if len(graph) != len(history):
        raise ValueError("one history per plan required")
    split = PLAYER_START
    mask = model.local_mask
    if not (mask[:split, split:].all() and mask[split:, :split].all()):
        raise ValueError("local attention connects players and board")

    # Include dynamic occupancy and the robber. A shared layout alone is insufficient.
    unique = {}
    first, inverse = [], []
    for i, row in enumerate(graph[:, :split].numpy()):
        index = unique.setdefault(row.tobytes(), len(unique))
        if index == len(first):
            first.append(i)
        inverse.append(index)

    def local(rows, region):
        nodes = model.project(rows) + model.kind(model.node_types[region]) + model.node_position[region]
        allowed = ~mask[region, region]
        for layer in model.local:
            nodes = attention(layer, nodes, allowed)
        return nodes

    board = local(graph[first, :split], slice(None, split))
    players = local(graph[:, split:], slice(split, None))
    events = model.history(history) + model.history_position
    tokens = torch.cat((board.index_select(0, torch.tensor(inverse)), players, events), 1)
    valid = F.pad(history.ne(0), (GLOBAL + 1, 0), value=True)
    query = torch.full((len(graph), 1), GLOBAL, dtype=torch.long)
    root = attention(model.global_attention, tokens, valid[:, None, None, :], query)
    return model.value(root[:, 0])
