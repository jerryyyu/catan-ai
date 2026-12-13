"""Unified v2 Graph Transformer: decoupled value/policy branches, global board-player attention,
factorized history, and player-equivariant value + VP-margin readouts.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from catan_ai.engine import RESOURCES
from catan_ai.unified_graph_features import (
    EDGE_START,
    EDGES,
    GLOBAL,
    HEXES,
    PLAYER_START,
    PLAYERS,
    VERTEX_START,
    VERTICES,
)
from scripts.joint_inputs import HEADS, KINDS
from scripts.unified_v2_features import (
    EDGE_DIM,
    GLOBAL_DIM,
    HEX_DIM,
    HISTORY_KINDS,
    HISTORY_V2_LEN,
    PLAYER_DIM,
    VERTEX_DIM,
)

# Extra CLS tokens appended after GLOBAL (index 149): VAL_CLS=150, POL_CLS=151.
VAL_CLS = GLOBAL + 1
POL_CLS = GLOBAL + 2
STATE_TOKENS = GLOBAL + 3

# Relation bucket IDs for pairwise attention bias across the 152 state tokens.
REL_OTHER = 0
REL_SELF = 1
REL_HEX_VERTEX = 2
REL_VERTEX_VERTEX = 3
REL_EDGE_VERTEX = 4
REL_PLAYER_BOARD = 5
REL_PLAYER_PLAYER = 6
REL_GLOBAL_ALL = 7
REL_VAL_BOARD = 8
REL_VAL_PLAYER = 9
REL_POL_ALL = 10
NUM_REL_BUCKETS = 11


def build_relation_matrix(layout) -> torch.Tensor:
    """Build [STATE_TOKENS, STATE_TOKENS] discrete structural relation IDs for attention bias."""
    tiles, edges = layout
    if len(tiles) != HEXES or len(edges) != EDGES:
        raise ValueError('expected the four-player base board')
    rel = torch.full((STATE_TOKENS, STATE_TOKENS), REL_OTHER, dtype=torch.long)

    for t, verts in enumerate(tiles):
        for v in verts:
            vi = VERTEX_START + v
            rel[t, vi] = REL_HEX_VERTEX
            rel[vi, t] = REL_HEX_VERTEX
    for ei, (a, b) in enumerate(edges):
        ea = EDGE_START + ei
        va, vb = VERTEX_START + a, VERTEX_START + b
        rel[ea, va] = rel[va, ea] = REL_EDGE_VERTEX
        rel[ea, vb] = rel[vb, ea] = REL_EDGE_VERTEX
        rel[va, vb] = rel[vb, va] = REL_VERTEX_VERTEX

    board_end = PLAYER_START
    # Players attend directly to ALL board tokens and to each other in every layer.
    rel[PLAYER_START:GLOBAL, :board_end] = REL_PLAYER_BOARD
    rel[:board_end, PLAYER_START:GLOBAL] = REL_PLAYER_BOARD
    rel[PLAYER_START:GLOBAL, PLAYER_START:GLOBAL] = REL_PLAYER_PLAYER

    # GLOBAL, VAL_CLS, and POL_CLS attend directly to the full board + players in every layer.
    rel[GLOBAL, :] = REL_GLOBAL_ALL
    rel[:, GLOBAL] = REL_GLOBAL_ALL
    rel[VAL_CLS, :board_end] = REL_VAL_BOARD
    rel[:board_end, VAL_CLS] = REL_VAL_BOARD
    rel[VAL_CLS, PLAYER_START:GLOBAL] = REL_VAL_PLAYER
    rel[PLAYER_START:GLOBAL, VAL_CLS] = REL_VAL_PLAYER
    rel[POL_CLS, :] = REL_POL_ALL
    rel[:, POL_CLS] = REL_POL_ALL

    idx = torch.arange(STATE_TOKENS)
    rel[idx, idx] = REL_SELF
    return rel


class PreNormBlock(nn.Module):
    """Pre-Norm Transformer block with additive per-head structural attention bias."""

    def __init__(self, d_model: int, n_heads: int, ffn_mult: int = 2, dropout: float = 0.1):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError('d_model must be divisible by n_heads')
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout_p = float(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ffn_mult, d_model),
            nn.Dropout(dropout),
        )
        self.attn_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor | None = None) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        drop_p = self.dropout_p if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=drop_p)
        out = out.transpose(1, 2).reshape(b, t, d)
        x = x + self.attn_drop(self.out_proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


class FactorizedHistoryEncoder(nn.Module):
    """Compact compositional history encoder (~4k params vs 262k-524k opaque hash table).

    References board/player nodes by gathering their projected state token rather than a
    node-index lookup table, preserving exact 12-fold hex-board symmetry equivariance.
    """

    def __init__(self, d_model: int, length: int = HISTORY_V2_LEN, token_dropout: float = 0.1):
        super().__init__()
        self.seat_emb = nn.Embedding(PLAYERS + 1, d_model, padding_idx=0)
        self.kind_emb = nn.Embedding(len(HISTORY_KINDS), d_model, padding_idx=0)
        self.node_proj = nn.Linear(d_model, d_model, bias=False)
        self.res_emb = nn.Embedding(len(RESOURCES) + 1, d_model, padding_idx=0)
        self.aux_emb = nn.Embedding(16, d_model, padding_idx=0)
        self.pos = nn.Parameter(torch.zeros(length, d_model))
        self.token_dropout = float(token_dropout)

    def forward(self, history: torch.Tensor, state_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seat, kind, node, res, aux = history.unbind(-1)
        has_node = node.le(GLOBAL)
        safe_node = node.clamp_max(GLOBAL)
        node_feat = state_tokens.gather(1, safe_node.unsqueeze(-1).expand(-1, -1, state_tokens.size(-1)))
        node_feat = self.node_proj(node_feat) * has_node.unsqueeze(-1).to(state_tokens.dtype)
        emb = (
            self.seat_emb(seat)
            + self.kind_emb(kind)
            + node_feat
            + self.res_emb(res)
            + self.aux_emb(aux)
            + self.pos[: history.size(1)]
        )
        valid = kind.ne(0)
        if self.training and self.token_dropout > 0.0:
            keep = torch.rand_like(valid, dtype=torch.float32) >= self.token_dropout
            valid = valid & keep
            emb = emb * valid.unsqueeze(-1).to(emb.dtype)
        return emb, valid


class UnifiedV2Model(nn.Module):
    """Multi-layer global-attention graph transformer with decoupled value and policy branches.

    Fixes every structural bottleneck diagnosed in ``JointModel``:
    - Separate per-node-type input projections (zero cross-type feature aliasing).
    - Pre-Norm attention where ``PLAYERS``, ``GLOBAL``, ``VAL_CLS``, and ``POL_CLS`` attend to
      the entire board in EVERY layer with learned graph-relation bias.
    - Compact factorized history embeddings with token dropout (no memorizing hash table).
    - Branched upper layers (``value_layers`` vs ``policy_layers``) so high-SNR policy gradients
      cannot overwrite the macro-value representation during continued training.
    - Player-equivariant 4-seat value, placement-value, and final-VP-margin readouts.
    """

    def __init__(
        self,
        layout,
        *,
        d_model: int = 128,
        shared_layers: int = 2,
        branch_layers: int = 2,
        n_heads: int = 4,
        ffn_mult: int = 2,
        dropout: float = 0.1,
        history_dropout: float = 0.1,
        use_history_in_value: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.use_history_in_value = use_history_in_value
        self.register_buffer('rel_matrix', build_relation_matrix(layout), persistent=False)
        node_types = [0] * HEXES + [1] * VERTICES + [2] * EDGES + [3] * PLAYERS + [4, 5, 6]
        self.register_buffer('node_types', torch.tensor(node_types, dtype=torch.long), persistent=False)

        self.hex_proj = nn.Linear(HEX_DIM, d_model)
        self.vertex_proj = nn.Linear(VERTEX_DIM, d_model)
        self.edge_proj = nn.Linear(EDGE_DIM, d_model)
        self.player_proj = nn.Linear(PLAYER_DIM, d_model)
        self.global_proj = nn.Linear(GLOBAL_DIM, d_model)
        self.val_cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pol_cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.kind_emb = nn.Embedding(7, d_model)

        self.history_enc = FactorizedHistoryEncoder(d_model, token_dropout=history_dropout)

        self.shared_bias = nn.Embedding(NUM_REL_BUCKETS, n_heads)
        self.shared_layers = nn.ModuleList(
            PreNormBlock(d_model, n_heads, ffn_mult=ffn_mult, dropout=dropout)
            for _ in range(shared_layers)
        )
        self.value_bias = nn.Embedding(NUM_REL_BUCKETS, n_heads)
        self.value_layers = nn.ModuleList(
            PreNormBlock(d_model, n_heads, ffn_mult=ffn_mult, dropout=dropout)
            for _ in range(branch_layers)
        )
        self.policy_bias = nn.Embedding(NUM_REL_BUCKETS, n_heads)
        self.policy_layers = nn.ModuleList(
            PreNormBlock(d_model, n_heads, ffn_mult=ffn_mult, dropout=dropout)
            for _ in range(branch_layers)
        )

        self.value_norm = nn.LayerNorm(d_model)
        self.policy_norm = nn.LayerNorm(d_model)

        # Player-equivariant value readouts read (player_tok[k], val_cls) for all 4 seats.
        self.value_head = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))
        self.margin_head = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))
        self.placement_value_head = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))

        # Policy & belief heads read exclusively from the policy branch.
        self.action_kind = nn.Embedding(len(KINDS), d_model)
        self.resources = nn.Embedding(len(RESOURCES) + 1, d_model, padding_idx=0)
        self.second_resource = nn.Embedding(len(RESOURCES) + 1, d_model, padding_idx=0)
        self.card_emb = nn.Embedding(6, d_model, padding_idx=0)
        self.bundle_proj = nn.Linear(2 * len(RESOURCES), d_model, bias=False)
        self.policy_head = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Linear(d_model, len(HEADS)))
        self.belief_head = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Linear(d_model, len(RESOURCES)))

    def _embed_state(self, feats: dict[str, torch.Tensor]) -> torch.Tensor:
        b = feats['hex'].size(0)
        tokens = torch.cat(
            (
                self.hex_proj(feats['hex']),
                self.vertex_proj(feats['vertex']),
                self.edge_proj(feats['edge']),
                self.player_proj(feats['player']),
                self.global_proj(feats['global']).unsqueeze(1),
                self.val_cls.expand(b, -1, -1),
                self.pol_cls.expand(b, -1, -1),
            ),
            dim=1,
        )
        return tokens + self.kind_emb(self.node_types)

    def _attn_bias(self, bias_table: nn.Embedding, hist_valid: torch.Tensor | None, dtype: torch.dtype) -> torch.Tensor:
        # [1, H, S, S]
        state_bias = bias_table(self.rel_matrix).permute(2, 0, 1).unsqueeze(0).to(dtype)
        if hist_valid is None:
            return state_bias
        b, h_len = hist_valid.shape
        total = STATE_TOKENS + h_len
        full = state_bias.new_zeros((b, self.n_heads, total, total))
        full[:, :, :STATE_TOKENS, :STATE_TOKENS] = state_bias
        # Mask padded history keys for all queries.
        pad_mask = ~hist_valid  # [B, H_len]
        if pad_mask.any():
            full[:, :, :, STATE_TOKENS:] = full[:, :, :, STATE_TOKENS:].masked_fill(
                pad_mask[:, None, None, :], torch.finfo(dtype).min
            )
        return full

    def encode_branches(
        self,
        feats: dict[str, torch.Tensor],
        history: torch.Tensor | None = None,
        *,
        need_policy: bool = True,
        need_value: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        state = self._embed_state(feats)
        # Shared lower trunk operates over the 152 state tokens (board + players + global + CLS).
        s_bias = self._attn_bias(self.shared_bias, None, state.dtype)
        for layer in self.shared_layers:
            state = layer(state, attn_bias=s_bias)

        hist_emb = None
        hist_valid = None
        if history is not None:
            hist_emb, hist_valid = self.history_enc(history, state)

        val_tokens = None
        if need_value:
            if self.use_history_in_value and hist_emb is not None:
                v_in = torch.cat((state, hist_emb), dim=1)
                v_bias = self._attn_bias(self.value_bias, hist_valid, state.dtype)
            else:
                v_in = state
                v_bias = self._attn_bias(self.value_bias, None, state.dtype)
            for layer in self.value_layers:
                v_in = layer(v_in, attn_bias=v_bias)
            val_tokens = self.value_norm(v_in[:, :STATE_TOKENS])

        pol_tokens = None
        if need_policy:
            if hist_emb is not None:
                p_in = torch.cat((state, hist_emb), dim=1)
                p_bias = self._attn_bias(self.policy_bias, hist_valid, state.dtype)
            else:
                p_in = state
                p_bias = self._attn_bias(self.policy_bias, None, state.dtype)
            for layer in self.policy_layers:
                p_in = layer(p_in, attn_bias=p_bias)
            pol_tokens = self.policy_norm(p_in[:, :STATE_TOKENS])

        return val_tokens, pol_tokens

    def value_outputs(self, val_tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        players = val_tokens[:, PLAYER_START:GLOBAL]  # [B, 4, D]
        v_cls = val_tokens[:, VAL_CLS:VAL_CLS + 1].expand_as(players)
        pair = torch.cat((players, v_cls), dim=-1)
        return {
            'value': self.value_head(pair).squeeze(-1),                      # [B, 4]
            'vp_margin': self.margin_head(pair).squeeze(-1),                 # [B, 4]
            'placement_value': self.placement_value_head(pair).squeeze(-1),  # [B, 4]
        }

    def policy_logits(
        self,
        pol_tokens: torch.Tensor,
        actions: torch.Tensor,
        legal_mask: torch.Tensor,
    ) -> torch.Tensor:
        node, kind, first, second, card, route = actions[..., :6].unbind(-1)
        chosen = pol_tokens.gather(1, node.unsqueeze(-1).expand(-1, -1, pol_tokens.size(-1)))
        action = (
            chosen
            + self.action_kind(kind)
            + self.resources(first)
            + self.second_resource(second)
            + self.card_emb(card)
            + self.bundle_proj(actions[..., 6:].to(pol_tokens.dtype))
        )
        context = pol_tokens[:, POL_CLS:POL_CLS + 1].expand_as(action)
        scores = self.policy_head(torch.cat((action, context), dim=-1)).gather(-1, route.unsqueeze(-1)).squeeze(-1)
        return scores.masked_fill(~legal_mask, torch.finfo(scores.dtype).min)

    def belief_logits(self, pol_tokens: torch.Tensor) -> torch.Tensor:
        opponents = pol_tokens[:, PLAYER_START + 1:GLOBAL]  # [B, 3, D]
        ctx = pol_tokens[:, POL_CLS:POL_CLS + 1].expand_as(opponents)
        return self.belief_head(torch.cat((opponents, ctx), dim=-1))

    def forward(
        self,
        feats: dict[str, torch.Tensor],
        history: torch.Tensor | None = None,
        actions: torch.Tensor | None = None,
        legal_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        need_pol = actions is not None and legal_mask is not None
        val_tokens, pol_tokens = self.encode_branches(
            feats, history, need_policy=need_pol, need_value=True
        )
        out = self.value_outputs(val_tokens)
        if need_pol and pol_tokens is not None:
            out['policy'] = self.policy_logits(pol_tokens, actions, legal_mask)
            out['belief'] = self.belief_logits(pol_tokens)
        return out
