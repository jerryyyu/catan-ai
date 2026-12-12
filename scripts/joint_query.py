"""Opt-in selective attention path for JointModel. Keep every key and value."""
import numpy as np
import torch
from torch.nn import functional as F

from catan_ai.unified_graph_features import GLOBAL, PLAYER_START


def query_indices(actions, legal):
    """Build before device transfer. Each requested node occurs once per row."""
    nodes = actions[..., 0].numpy()
    wanted = np.zeros((len(nodes), GLOBAL+1), dtype=bool)
    wanted[:, PLAYER_START:] = True
    rows, cols = np.nonzero(legal.numpy())
    wanted[rows, nodes[rows, cols]] = True
    rows, cols = np.nonzero(wanted)
    counts = wanted.sum(1)
    # Padding maps to an unused extra slot, never a real token.
    result = np.full((len(nodes), counts.max()), GLOBAL+1, dtype=np.int64)
    result[rows, np.arange(len(rows)) - np.repeat(counts.cumsum()-counts, counts)] = cols
    return torch.from_numpy(result)


def attention(layer, x, allowed, indices=None):
    """Post-norm TransformerEncoderLayer with zero dropout and optional query selection."""
    attn = layer.self_attn
    if layer.norm_first or layer.dropout.p or attn.dropout or layer.dropout1.p or layer.dropout2.p:
        raise ValueError('expected post-norm zero-dropout joint model')
    batch, _, width = x.shape
    # Keep the training encoder's packed, sequence-major projection so the
    # backward reduction order matches PyTorch as closely as possible.
    if torch.is_grad_enabled():
        packed = F.linear(x.transpose(0, 1), attn.in_proj_weight, attn.in_proj_bias)
        q, k, v = (t.contiguous().transpose(0, 1) for t in packed.chunk(3, -1))
    else:
        q, k, v = F.linear(x, attn.in_proj_weight, attn.in_proj_bias).chunk(3, -1)
    if indices is not None:
        take = indices.clamp_max(GLOBAL).unsqueeze(-1).expand(-1, -1, width)
        q = q.gather(1, take)
        x = x.gather(1, take)

    def split(t):
        return t.reshape(batch, -1, attn.num_heads, width // attn.num_heads).transpose(1, 2)

    output = F.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=allowed)
    output = output.transpose(1, 2).reshape(batch, -1, width)
    x = layer.norm1(x + attn.out_proj(output))
    return layer.norm2(x + layer.linear2(layer.activation(layer.linear1(x))))


def selected_tokens(model, graph, history, indices):
    nodes = model.project(graph) + model.kind(model.node_types) + model.node_position
    allowed = ~model.local_mask if model.use_graph else None
    for layer in model.local:
        if torch.is_grad_enabled():
            nodes = layer(nodes, src_mask=model.local_mask if model.use_graph else None)
        else:
            nodes = attention(layer, nodes, allowed)
    events = model.history(history) + model.history_position
    valid = F.pad(history.ne(0), (GLOBAL+1, 0), value=True)
    selected = attention(model.global_attention, torch.cat((nodes, events), 1), valid[:, None, None, :], indices)
    full = nodes.new_zeros((len(nodes), GLOBAL+2, nodes.shape[2]))
    return full.scatter_add(1, indices.unsqueeze(-1).expand_as(selected), selected)[:, :GLOBAL+1]


def forward(model, graph, history, actions, legal_mask, indices):
    tokens = selected_tokens(model, graph, history, indices)
    root = tokens[:, GLOBAL]
    opponents = tokens[:, PLAYER_START+1:GLOBAL]
    pairs = torch.cat((opponents, root.unsqueeze(1).expand_as(opponents)), -1)
    return dict(policy=model.policy_logits(tokens, actions, legal_mask), value=model.value(root),
                placement_value=model.placement_value(root), belief=model.belief(pairs))
