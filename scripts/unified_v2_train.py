"""Training recipe primitives for Unified v2: cross-game reservoir shuffling, end-turn-masked
value supervision, fixed-denominator placement weighting, TD(lambda) targets, counterfactual
relative ranking loss, static shape bucketing, and fast MPS bf16/fused-AdamW steps.
"""
from __future__ import annotations

import random

import numpy as np

DEFAULT_V2_WEIGHTS = {
    'policy': 1.0,
    'value': 1.0,
    'vp_margin': 0.5,
    'placement_value': 0.25,
    'belief': 0.2,
    'ranking': 0.5,
}
DEFAULT_ACTION_BUCKETS = (8, 16, 32, 64, 128, 256)
DEFAULT_QUERY_BUCKETS = (16, 32, 64, 150)


def bucket_width(n: int, buckets: tuple[int, ...] = DEFAULT_ACTION_BUCKETS) -> int:
    """Round dynamic tensor width ``n`` up to a fixed bucket to avoid MPSGraph recompiles."""
    if n <= 0:
        return buckets[0]
    for b in buckets:
        if n <= b:
            return b
    step = buckets[-1]
    return ((n + step - 1) // step) * step


class ReservoirShuffleBuffer:
    """Cross-game reservoir shuffle buffer eliminating within-game batch correlation.

    Streams game-chunked items in and emits uniformly mixed batches drawn across thousands
    of distinct games rather than ~3.5 games per batch.
    """

    def __init__(self, capacity: int, seed: int = 0):
        if capacity < 1:
            raise ValueError('capacity must be >= 1')
        self.capacity = int(capacity)
        self.rng = random.Random(seed)
        self._buf: list = []

    def __len__(self) -> int:
        return len(self._buf)

    def push_and_sample(self, items, batch_size: int):
        """Yield shuffled batches of size ``batch_size`` while filling/draining the buffer."""
        if batch_size < 1:
            raise ValueError('batch_size must be >= 1')
        for item in items:
            self._buf.append(item)
            if len(self._buf) >= self.capacity:
                yield self._pop_batch(batch_size)
        self.rng.shuffle(self._buf)
        while len(self._buf) >= batch_size:
            yield [self._buf.pop() for _ in range(batch_size)]
        if self._buf:
            rem = self._buf
            self._buf = []
            yield rem

    def _pop_batch(self, batch_size: int) -> list:
        out = []
        buf = self._buf
        n = len(buf)
        for _ in range(min(batch_size, n)):
            idx = self.rng.randrange(n)
            out.append(buf[idx])
            n -= 1
            buf[idx] = buf[n]
            buf.pop()
        return out


def compute_td_lambda_targets(
    v_probs: np.ndarray,
    winner: int,
    *,
    lam: float = 0.7,
    stride: int = 1,
) -> np.ndarray:
    """Compute 4-seat TD(lambda) targets over an ordered sequence of end-turn snapshots.

    ``v_probs`` has shape ``[T, 4]`` in **absolute seat order** (probabilities summing to 1).
    ``winner`` is the winning absolute seat in ``0..3``. Returns ``[T, 4]`` targets in absolute
    seat order blending bootstrapped future predictions with the terminal 1-hot winner.
    """
    if v_probs.ndim != 2 or v_probs.shape[1] != 4:
        raise ValueError(f'expected shape (T, 4), got {v_probs.shape}')
    if not (0.0 <= lam <= 1.0):
        raise ValueError('lam must be in [0, 1]')
    if stride < 1:
        raise ValueError('stride must be >= 1')
    t_len = len(v_probs)
    terminal = np.zeros(4, dtype=np.float32)
    terminal[int(winner)] = 1.0
    if t_len == 0:
        return np.zeros((0, 4), dtype=np.float32)
    targets = np.empty((t_len, 4), dtype=np.float32)
    for t in range(t_len - 1, -1, -1):
        nxt = t + stride
        if nxt >= t_len:
            targets[t] = terminal
        else:
            targets[t] = (1.0 - lam) * v_probs[nxt] + lam * targets[nxt]
    return targets


def compute_vp_margins(final_vps: np.ndarray, seat: int) -> np.ndarray:
    """Compute actor-relative 4-seat final-VP margins ``(vp_k - max_{j!=k} vp_j) / 10``."""
    vps = np.asarray(final_vps, dtype=np.float32)
    if vps.shape != (4,):
        raise ValueError(f'expected shape (4,), got {vps.shape}')
    rel = np.roll(vps, -int(seat))
    out = np.empty(4, dtype=np.float32)
    for k in range(4):
        others = max(rel[j] for j in range(4) if j != k)
        out[k] = (rel[k] - others) / 10.0
    return out


def collate_v2_batch(rows: list[dict], *, bucket_actions: bool = True) -> tuple[dict, dict]:
    """Collate typed v2 rows with optional static action-width bucketing."""
    import torch

    b = len(rows)
    feats = {
        k: torch.as_tensor(np.stack([r['feats'][k] for r in rows]), dtype=torch.float32)
        for k in ('hex', 'vertex', 'edge', 'player', 'global')
    }
    history = None
    if rows[0].get('history') is not None:
        history = torch.as_tensor(np.stack([r['history'] for r in rows]), dtype=torch.long)

    max_a = max((len(r['actions']) for r in rows if r.get('actions') is not None), default=0)
    width = bucket_width(max_a) if (bucket_actions and max_a > 0) else max(1, max_a)
    actions = torch.zeros((b, width, 16), dtype=torch.long)
    legal_mask = torch.zeros((b, width), dtype=torch.bool)
    for i, r in enumerate(rows):
        acts = r.get('actions')
        if acts is not None and len(acts) > 0:
            n = len(acts)
            actions[i, :n] = torch.as_tensor(acts, dtype=torch.long)
            legal_mask[i, :n] = True

    targets = {
        'policy': torch.tensor([r.get('policy', -100) for r in rows], dtype=torch.long),
        'value': torch.tensor([r.get('value', -100) for r in rows], dtype=torch.long),
        'is_end_turn': torch.tensor([bool(r.get('is_end_turn', False)) for r in rows], dtype=torch.bool),
        'placement_value': torch.tensor([r.get('placement_value', -100) for r in rows], dtype=torch.long),
        'belief': torch.as_tensor(
            np.stack([r['belief'] if r.get('belief') is not None else np.zeros((3, 5), np.float32) for r in rows]),
            dtype=torch.float32,
        ),
    }

    has_soft = [r.get('value_soft') is not None for r in rows]
    if any(has_soft):
        soft_arr = np.zeros((b, 4), dtype=np.float32)
        for i, r in enumerate(rows):
            s = r.get('value_soft')
            if s is not None:
                arr = np.asarray(s, dtype=np.float32)
                if arr.shape != (4,) or not np.isfinite(arr).all() or np.any(arr < 0.0) or abs(float(arr.sum()) - 1.0) > 1e-3:
                    raise ValueError(f'invalid value_soft target at row {i}: expected 4-seat probability distribution')
                soft_arr[i] = arr
        targets['value_soft'] = torch.as_tensor(soft_arr, dtype=torch.float32)
        targets['has_value_soft'] = torch.tensor(has_soft, dtype=torch.bool)

    has_margin = [r.get('vp_margin') is not None for r in rows]
    if any(has_margin):
        margin_arr = np.zeros((b, 4), dtype=np.float32)
        for i, r in enumerate(rows):
            m = r.get('vp_margin')
            if m is not None:
                arr = np.asarray(m, dtype=np.float32)
                if arr.shape != (4,) or not np.isfinite(arr).all():
                    raise ValueError(f'invalid vp_margin target at row {i}: expected finite shape (4,)')
                margin_arr[i] = arr
        targets['vp_margin'] = torch.as_tensor(margin_arr, dtype=torch.float32)
        targets['has_vp_margin'] = torch.tensor(has_margin, dtype=torch.bool)

    return {'feats': feats, 'history': history, 'actions': actions, 'legal_mask': legal_mask}, targets


def relative_ranking_loss(pred_logits, target_scores, group_mask):
    """Within-decision zero-mean relative MSE over counterfactual menu candidates.

    ``pred_logits`` and ``target_scores`` have shape ``[G, M]`` (probabilities or log-odds);
    ``group_mask`` is ``[G, M]`` bool marking valid candidates in each decision menu.
    """
    mask = group_mask.float()
    counts = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    p_mean = (pred_logits * mask).sum(dim=1, keepdim=True) / counts
    t_mean = (target_scores * mask).sum(dim=1, keepdim=True) / counts
    diff = ((pred_logits - p_mean) - (target_scores - t_mean)) * mask
    valid_groups = (mask.sum(dim=1) >= 2).float()
    per_group = diff.square().sum(dim=1) / counts.squeeze(1)
    return (per_group * valid_groups).sum() / valid_groups.sum().clamp_min(1.0)


def unified_v2_losses(
    outputs: dict,
    targets: dict,
    *,
    weights: dict[str, float] | None = None,
    strict_end_turn_value: bool = True,
    fixed_placement_denom: bool = True,
) -> tuple[object, dict[str, object]]:
    """Compute multi-task Unified v2 loss in FP32 with end-turn value masking & stable scaling.

    - When ``strict_end_turn_value=True``, ``value`` and ``vp_margin`` supervise ONLY rows
      flagged ``is_end_turn=True`` (preventing pre-spend mid-turn confounding).
    - When ``fixed_placement_denom=True``, ``placement_value`` averages over ``batch_size``
      instead of the ~10 valid setup rows, eliminating the ~6x turn-0 gradient spike.
    """
    import torch
    from torch.nn import functional as F

    w = DEFAULT_V2_WEIGHTS if weights is None else weights
    losses: dict[str, torch.Tensor] = {}
    batch_size = float(outputs['value'].size(0))

    # 1. Policy CE
    if 'policy' in outputs and 'policy' in targets:
        py = targets['policy']
        p_valid = py.ne(-100)
        losses['policy'] = F.cross_entropy(outputs['policy'].float(), py, reduction='sum') / p_valid.sum().clamp_min(1)

    # 2. End-turn-masked Value loss (per-row soft target with hard CE fallback on rows without soft targets)
    v_logits = outputs['value'].float()
    if strict_end_turn_value and 'is_end_turn' not in targets:
        raise ValueError('strict_end_turn_value=True requires targets["is_end_turn"]')
    end_mask = (
        targets['is_end_turn'].bool()
        if strict_end_turn_value
        else torch.ones(v_logits.size(0), dtype=torch.bool, device=v_logits.device)
    )
    vy = targets['value'] if 'value' in targets else torch.full((v_logits.size(0),), -100, dtype=torch.long, device=v_logits.device)
    has_soft = (
        targets['has_value_soft'].bool()
        if 'has_value_soft' in targets
        else torch.full((v_logits.size(0),), 'value_soft' in targets, dtype=torch.bool, device=v_logits.device)
    )
    soft_mask = has_soft & end_mask
    hard_mask = vy.ne(-100) & end_mask & (~soft_mask)

    val_sum = v_logits.new_zeros(())
    if soft_mask.any():
        soft = targets['value_soft'].float()
        per_row_soft = -(soft * v_logits.log_softmax(-1)).sum(-1)
        val_sum = val_sum + (per_row_soft * soft_mask.float()).sum()
    if hard_mask.any():
        masked_vy = vy.masked_fill(~hard_mask, -100)
        val_sum = val_sum + F.cross_entropy(v_logits, masked_vy, reduction='sum')
    val_denom = (soft_mask | hard_mask).sum().clamp_min(1)
    losses['value'] = val_sum / val_denom

    # 3. 4-seat final-VP-margin auxiliary Huber loss (per-row availability & end-turn mask)
    if 'vp_margin' in outputs and 'vp_margin' in targets:
        has_margin = (
            targets['has_vp_margin'].bool()
            if 'has_vp_margin' in targets
            else torch.ones_like(end_mask)
        )
        m_mask = has_margin & end_mask
        per_row_m = F.huber_loss(outputs['vp_margin'].float(), targets['vp_margin'].float(), reduction='none', delta=1.0).mean(-1)
        losses['vp_margin'] = (per_row_m * m_mask.float()).sum() / m_mask.sum().clamp_min(1)

    # 4. Placement value loss with optional fixed-denominator scaling
    if 'placement_value' in outputs and 'placement_value' in targets:
        pvy = targets['placement_value']
        pv_valid = pvy.ne(-100)
        denom = max(1.0, batch_size) if fixed_placement_denom else pv_valid.sum().clamp_min(1).float()
        losses['placement_value'] = F.cross_entropy(outputs['placement_value'].float(), pvy, reduction='sum') / denom

    # 5. Opponent belief KL
    if 'belief' in outputs and 'belief' in targets:
        counts = targets['belief'].float()
        losses['belief'] = -(counts * outputs['belief'].float().log_softmax(-1)).sum() / counts.sum().clamp_min(1.0)

    total = sum(w.get(k, 0.0) * val for k, val in losses.items())
    return total, losses


def train_step_v2(
    model,
    optimizer,
    batch: dict,
    targets: dict,
    *,
    device,
    bf16: bool = True,
    grad_clip: float = 1.0,
    weights: dict[str, float] | None = None,
    scheduler=None,
    ema=None,
):
    """Execute one fast MPS/CPU training step without per-step CPU<->MPS sync flushes."""
    import torch
    from scripts.train_recipe import autocast_ctx

    dev = torch.device(device)
    feats = {k: v.to(dev, non_blocking=True) for k, v in batch['feats'].items()}
    history = batch['history'].to(dev, non_blocking=True) if batch.get('history') is not None else None
    actions = batch['actions'].to(dev, non_blocking=True) if batch.get('actions') is not None else None
    legal_mask = batch['legal_mask'].to(dev, non_blocking=True) if batch.get('legal_mask') is not None else None
    t_dev = {k: v.to(dev, non_blocking=True) for k, v in targets.items()}

    optimizer.zero_grad(set_to_none=True)
    with autocast_ctx(torch, dev, bf16=bf16):
        outputs = model(feats, history, actions, legal_mask)
    # Loss stays in FP32 for numerical stability; no error_if_nonfinite=True GPU flush!
    total, parts = unified_v2_losses(outputs, t_dev, weights=weights)
    total.backward()
    if grad_clip > 0.0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=False)
    optimizer.step()
    if scheduler is not None:
        scheduler.step()
    if ema is not None:
        ema.update(model)
    return total.detach(), {k: v.detach() for k, v in parts.items()}
