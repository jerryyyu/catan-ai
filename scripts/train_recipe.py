"""Opt-in training systems speedups and ML recipe upgrades for Catan value nets.

Ports proven MPS/GPU throughput optimizations and training recipe upgrades so
``arch_bakeoff.py``, ``finetune_value_v2.py``, and future predeclared value arms
can opt into them without altering default behavior:

Systems speedups (algorithmically neutral / opt-in):
- ``concat_preallocated``: single-allocation shard concatenation (avoids 2-4x peak RAM).
- ``sym_tile_index``: precomposes the 12 hex symmetries with the [19, 116] tile token
  index into one [12, 19, 116] gather, skipping the 128 symmetry-invariant features.
- ``DeviceStats``: accumulates scalar loss/count stats as 0-D device tensors and syncs
  once per epoch (eliminates per-step CPU<->MPS pipeline stalls).
- ``ResidentBatcher`` / ``PrefetchBatcher``: keeps fit arrays resident on device or
  prefetches standardized/augmented batches asynchronously on a background thread.
- ``autocast_ctx`` / ``make_fast_optimizer``: bf16 autocast (float32 loss) + fused AdamW.

ML recipe upgrades (opt-in, for predeclared arms):
- ``hex_pair_buckets`` & ``HexRelBias``: 12-way-symmetry-invariant Euclidean hex-pair
  relative attention bias on the 24x24 token attention matrix.
- ``make_tiles_upgraded``: tile-token transformer supporting ``HexRelBias`` and a
  4-way seat-relative player-token winner softmax + turns-remaining auxiliary head.
- ``decoupled_param_groups``: zero weight decay on biases, LayerNorm, embeddings, and
  relative attention biases.
- ``ModelEMA``: bias-corrected exponential moving average of model weights.
- ``hl_gauss_targets``: HL-Gauss ordinal distribution targets.
- ``listwise_ranking_loss`` / ``symmetry_consistency_loss`` / ``fit_temperature``.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import math
from queue import Empty, Full, Queue
import threading

import numpy as np


# ----------------------------------------------------------- systems speedups
def concat_preallocated(parts: list[dict[str, np.ndarray]], key: str) -> np.ndarray:
    """Concatenate ``[p[key] for p in parts]`` into one preallocated output array."""
    if not parts:
        raise ValueError('concat_preallocated requires at least one part')
    first = parts[0][key]
    total = sum(len(p[key]) for p in parts)
    out = np.empty((total, *first.shape[1:]), dtype=first.dtype)
    cursor = 0
    for part in parts:
        arr = part[key]
        end = cursor + len(arr)
        out[cursor:end] = arr
        cursor = end
    return out


def sym_tile_index(perms: np.ndarray, tidx: np.ndarray) -> np.ndarray:
    """Precompose 12 hex symmetries ``perms[12, W]`` with tile index ``tidx[19, 116]``.

    Returns ``[12, 19, 116]`` int64 flat indices such that for any standardized row ``x``
    and symmetry ``s``: ``x[perms[s]][tidx] == x[sym_tidx[s]]`` identically, while
    avoiding allocating/gathering the full 1,324-wide row (and skipping the 128
    symmetry-invariant player/global features).
    """
    perms_arr = np.asarray(perms, dtype=np.int64)
    tidx_arr = np.asarray(tidx, dtype=np.int64)
    return perms_arr[:, tidx_arr]


class DeviceStats:
    """Accumulate scalar training sums on-device; sync to CPU only when ``values()`` is read."""

    def __init__(self, torch, device, names: tuple[str, ...]):
        self._torch = torch
        self._sums = {name: torch.zeros((), dtype=torch.float64 if device.type == 'cpu' else torch.float32,
                                        device=device)
                      for name in names}

    def add(self, name: str, tensor_or_float, weight: float = 1.0) -> None:
        val = tensor_or_float
        if hasattr(val, 'detach'):
            val = val.detach().to(self._sums[name].dtype)
        self._sums[name].add_(val * weight)

    def values(self) -> dict[str, float]:
        return {k: float(v.item()) for k, v in self._sums.items()}


def autocast_ctx(torch, device, bf16: bool):
    if not bf16:
        return nullcontext()
    dtype = torch.bfloat16
    if device.type == 'mps':
        return torch.autocast(device_type='mps', dtype=dtype)
    if device.type == 'cuda':
        return torch.autocast(device_type='cuda', dtype=dtype)
    return torch.autocast(device_type='cpu', dtype=dtype)


def decoupled_param_groups(net, weight_decay: float):
    """Split parameters into decayed (2D+ weights) and no-decay (biases, norms, embeddings, rel bias)."""
    decay, no_decay = [], []
    no_decay_names = ('bias', 'norm', 'pos', 'kind', 'phase_vec', 'rel_bias')
    for name, param in net.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or any(tok in name for tok in no_decay_names):
            no_decay.append(param)
        else:
            decay.append(param)
    groups = []
    if decay:
        groups.append({'params': decay, 'weight_decay': weight_decay})
    if no_decay:
        groups.append({'params': no_decay, 'weight_decay': 0.0})
    return groups


def _can_use_fused_adamw(torch, param_list) -> bool:
    """Check upfront whether fused AdamW is supported for ``param_list``'s device."""
    if not param_list:
        return False
    devices = {p.device.type for p in param_list}
    if len(devices) != 1:
        return False
    dev_type = next(iter(devices))
    if dev_type not in ('cuda', 'mps'):
        return False
    # Probe on a 1-element dummy parameter on the same device so a torch version that
    # rejects fused at step() time is caught cleanly before touching the real model.
    try:
        probe = torch.nn.Parameter(torch.zeros(1, device=param_list[0].device))
        opt = torch.optim.AdamW([probe], lr=1e-3, fused=True)
        probe.grad = torch.zeros_like(probe)
        opt.step()
        return True
    except (RuntimeError, ValueError, TypeError):
        return False


def make_fast_optimizer(
    torch,
    net,
    *,
    optimizer: str = 'adamw',
    lr: float,
    weight_decay: float,
    steps: int,
    schedule: str | None = 'cosine',
    warmup_fraction: float = 0.03,
    decoupled: bool = False,
    fused: bool = False,
):
    """Build optimizer + cosine scheduler respecting ``optimizer`` (never silently swaps Adam -> AdamW).

    Returns ``(opt, sched, fused_active)``.
    """
    if optimizer not in ('adam', 'adamw'):
        raise ValueError(f'unsupported optimizer {optimizer!r}')
    if optimizer != 'adamw' and (decoupled or fused):
        raise ValueError(
            f'refusing to enable decoupled/fused AdamW when config specifies optimizer={optimizer!r}'
        )
    all_params = [p for p in net.parameters() if p.requires_grad]
    params = decoupled_param_groups(net, weight_decay) if decoupled else all_params
    fused_active = False
    if optimizer == 'adamw':
        if fused and _can_use_fused_adamw(torch, all_params):
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=True)
            fused_active = True
        else:
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    else:
        opt = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if schedule != 'cosine':
        return opt, None, fused_active
    warm = max(1, int(warmup_fraction * steps))

    def factor(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - warm) / max(1, steps - warm))))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, factor), fused_active


class ResidentBatcher:
    """Keep fit rows resident on ``device`` (float16 features) and gather batches directly on device."""

    def __init__(self, torch, x_np: np.ndarray, fit_rows: np.ndarray, mean, sd, device,
                 extra_tensors: dict[str, object] | None = None):
        self.torch = torch
        self.device = device
        self.x = torch.from_numpy(np.ascontiguousarray(x_np[fit_rows])).to(device)
        self.mean = mean.to(device)
        self.sd = sd.to(device)
        self.extra = {
            k: v[fit_rows].to(device) for k, v in (extra_tensors or {}).items()
        }
        self.n = len(fit_rows)

    def iter_batches(self, batch_size: int, gen):
        torch = self.torch
        perm = torch.randperm(self.n, generator=gen).to(self.device)
        for idx in perm.split(batch_size):
            xb = (self.x.index_select(0, idx).float() - self.mean) / self.sd
            ex = {k: v.index_select(0, idx) for k, v in self.extra.items()}
            yield xb, ex


class PrefetchBatcher:
    """Overlap CPU fancy-index / transfer with device compute via a bounded background queue."""

    def __init__(self, torch, x_np: np.ndarray, fit_rows: np.ndarray, mean, sd, device,
                 extra_tensors: dict[str, object] | None = None, depth: int = 2):
        self.torch = torch
        self.x_np = x_np
        self.fit_rows = fit_rows
        self.mean = mean.to(device)
        self.sd = sd.to(device)
        self.device = device
        self.extra = extra_tensors or {}
        self.depth = max(1, int(depth))

    def iter_batches(self, batch_size: int, gen):
        torch = self.torch
        order = torch.randperm(len(self.fit_rows), generator=gen).numpy()
        splits = [np.sort(self.fit_rows[order[i:i + batch_size]]) for i in range(0, len(order), batch_size)]
        q: Queue = Queue(maxsize=self.depth)
        stop = threading.Event()
        sentinel = object()
        error: list[BaseException] = []

        def _put_cancellable(obj) -> bool:
            while not stop.is_set():
                try:
                    q.put(obj, timeout=0.05)
                    return True
                except Full:
                    continue
            return False

        def producer():
            try:
                for rows in splits:
                    if stop.is_set():
                        return
                    xb_cpu = torch.from_numpy(self.x_np[rows])
                    rt = torch.from_numpy(rows)
                    ex_cpu = {k: v[rt] for k, v in self.extra.items()}
                    if not _put_cancellable((xb_cpu, ex_cpu)):
                        return
            except BaseException as exc:  # noqa: BLE001  (re-raised in the consumer thread)
                error.append(exc)
            finally:
                _put_cancellable(sentinel)

        thread = threading.Thread(target=producer, daemon=True)
        thread.start()
        try:
            while True:
                item = q.get()
                if item is sentinel:
                    break
                xb_cpu, ex_cpu = item
                xb = (xb_cpu.to(self.device).float() - self.mean) / self.sd
                ex = {k: v.to(self.device) for k, v in ex_cpu.items()}
                yield xb, ex
            if error:
                raise error[0]
        finally:
            stop.set()
            while True:
                try:
                    q.get_nowait()
                except Empty:
                    break
            thread.join(timeout=5.0)


# ----------------------------------------------------------- ML recipe upgrades
def hex_pair_buckets(board) -> tuple[np.ndarray, int]:
    """Return ``(buckets[24, 24], n_buckets)`` invariant under all 12 hex symmetries.

    Tile-tile pairs ``(i, j)`` in ``0..18`` are bucketed by rounded squared Euclidean
    distance between tile centres (exact invariant under all 6 rotations x 2 reflections).
    Tile-player, tile-global, player-player, player-global, and global-global pairs get
    distinct non-tile buckets preserving seat-relative ordering.
    """
    n_tiles = len(board.tiles)
    n_players = 4
    n_tok = n_tiles + n_players + 1
    centres = [
        (
            sum(board.vertices[v][0] for v in t.vertices) / len(t.vertices),
            sum(board.vertices[v][1] for v in t.vertices) / len(t.vertices),
        )
        for t in board.tiles
    ]
    dist_map: dict[float, int] = {}
    buckets = np.zeros((n_tok, n_tok), dtype=np.int64)
    for i in range(n_tiles):
        xi, yi = centres[i]
        for j in range(n_tiles):
            xj, yj = centres[j]
            d2 = round((xi - xj) ** 2 + (yi - yj) ** 2, 2)
            if d2 not in dist_map:
                dist_map[d2] = len(dist_map)
            buckets[i, j] = dist_map[d2]
    next_id = len(dist_map)
    # Tile <-> player (seat-relative 0..3) and tile <-> global
    for p in range(n_players):
        buckets[:n_tiles, n_tiles + p] = next_id
        next_id += 1
        buckets[n_tiles + p, :n_tiles] = next_id
        next_id += 1
    buckets[:n_tiles, n_tok - 1] = next_id
    next_id += 1
    buckets[n_tok - 1, :n_tiles] = next_id
    next_id += 1
    # Player/global block (5 x 5)
    for a in range(n_tiles, n_tok):
        for b in range(n_tiles, n_tok):
            buckets[a, b] = next_id
            next_id += 1
    return buckets, next_id


def make_tiles_upgraded(
    torch,
    board,
    *,
    size: dict | None = None,
    multi_head: bool = True,
    hex_bias: bool = True,
    phase: bool = False,
):
    """Upgraded tile-token transformer with opt-in hex relative attention bias and
    4-way player-token winner softmax + turns-remaining auxiliary head.

    Uses ``sym_tile_index`` when ``sym_pick`` is passed to ``forward(x, sym_pick=...)``
    so 12-way hex augmentation + tokenization run in a single gather.
    """
    from scripts import arch_bakeoff as ab
    from scripts.train_value_v2 import symmetry_index

    nn = torch.nn
    sz = {
        'd': ab.TILES_D,
        'heads': ab.TILES_HEADS,
        'mlp': ab.TILES_MLP,
        'layers': ab.TILES_LAYERS,
        'dropout': ab.TILES_DROPOUT,
        **(size or {}),
    }
    d, heads, mlp, layers, dropout = sz['d'], sz['heads'], sz['mlp'], sz['layers'], sz['dropout']
    hd = d // heads
    if d % heads != 0:
        raise ValueError(f'd={d} must be divisible by heads={heads}')

    buckets_np, n_buckets = hex_pair_buckets(board)
    tidx_np = ab.tile_index(board)
    perms_np = symmetry_index(torch).numpy()
    sym_tidx_np = sym_tile_index(perms_np, tidx_np)

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1 = nn.LayerNorm(d)
            self.qkv = nn.Linear(d, 3 * d)
            self.out_proj = nn.Linear(d, d)
            self.attn_drop = nn.Dropout(dropout)
            self.norm2 = nn.LayerNorm(d)
            self.linear1 = nn.Linear(d, mlp)
            self.ffn_drop = nn.Dropout(dropout)
            self.linear2 = nn.Linear(mlp, d)
            self.resid_drop = nn.Dropout(dropout)
            self.rel_bias = nn.Parameter(torch.zeros(heads, n_buckets)) if hex_bias else None

        def forward(self, h, bucket_idx):
            b, t, _ = h.shape
            u = self.norm1(h)
            qkv = self.qkv(u).reshape(b, t, 3, heads, hd)
            q, k, v = qkv.unbind(dim=2)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) * (hd ** -0.5)
            if self.rel_bias is not None:
                # rel_bias[:, bucket_idx] has shape [heads, t, t]
                scores = scores + self.rel_bias[:, bucket_idx].unsqueeze(0)
            attn = torch.softmax(scores, dim=-1)
            attn = self.attn_drop(attn)
            ctx = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, d)
            h = h + self.resid_drop(self.out_proj(ctx))
            f = self.linear2(self.ffn_drop(torch.relu(self.linear1(self.norm2(h)))))
            return h + self.resid_drop(f)

    class TilesUpgraded(nn.Module):
        def __init__(self):
            super().__init__()
            self.multi_head = multi_head
            self.hex_bias = hex_bias
            self.register_buffer('tidx', torch.from_numpy(tidx_np))
            self.register_buffer('sym_tidx', torch.from_numpy(sym_tidx_np))
            self.register_buffer('types', torch.tensor([0] * ab.N_TILES + [1] * ab.N_PLAYERS + [2]))
            self.register_buffer('buckets', torch.from_numpy(buckets_np))
            self.tile = nn.Linear(ab.TOKEN_W, d)
            self.player = nn.Linear(ab.PLAYER_W, d)
            self.glob = nn.Linear(ab.GLOBAL_W, d)
            self.pos = nn.Parameter(torch.randn(ab.N_TILES + ab.N_PLAYERS + 1, d) * 0.02)
            self.kind = nn.Parameter(torch.randn(3, d) * 0.02)
            self.blocks = nn.ModuleList([_Block() for _ in range(layers)])
            self.norm = nn.LayerNorm(d)
            if multi_head:
                # Shared per-player linear head across the 4 seat-relative player tokens
                # enforces player-slot equivariance for 4-way winner prediction.
                self.player_head = nn.Linear(d, 1)
                self.turns_head = nn.Linear(d, 1)
            else:
                self.head = nn.Linear(d, 1)
            if phase:
                self.phase_vec = nn.Parameter(torch.zeros(d))

        def _gather_tiles(self, x, sym_pick):
            if sym_pick is None:
                return x[:, self.tidx]
            idx = self.sym_tidx[sym_pick]  # [B, 19, 116]
            flat = idx.reshape(len(x), -1)
            return torch.gather(x, 1, flat).reshape(len(x), ab.N_TILES, ab.TOKEN_W)

        def forward(self, x, phase=None, sym_pick=None):
            n = len(x)
            tile_tok = self.tile(self._gather_tiles(x, sym_pick))
            player_tok = self.player(x[:, ab.P0:ab.G0].reshape(n, ab.N_PLAYERS, ab.PLAYER_W))
            g = self.glob(x[:, ab.G0:])
            if phase is not None:
                if not hasattr(self, 'phase_vec'):
                    raise ValueError('this net was built without a phase vector')
                g = g + phase.to(g.dtype).unsqueeze(1) * self.phase_vec
            h = torch.cat([tile_tok, player_tok, g.unsqueeze(1)], dim=1) + self.pos + self.kind[self.types]
            for blk in self.blocks:
                h = blk(h, self.buckets)
            h = self.norm(h)
            if self.multi_head:
                win_logits = self.player_head(h[:, ab.N_TILES:ab.N_TILES + ab.N_PLAYERS]).squeeze(-1)
                turns_pred = self.turns_head(h[:, -1]).squeeze(-1)
                return win_logits, turns_pred
            return self.head(h[:, -1]).squeeze(-1)

        @staticmethod
        def win_logit(win_logits):
            """Convert 4-way relative winner logits [B, 4] to exact binary logit log(P(0) / (1 - P(0)))."""
            return win_logits[:, 0] - torch.logsumexp(win_logits[:, 1:], dim=-1)

    return TilesUpgraded()


class ModelEMA:
    """Bias-corrected exponential moving average of model weights."""

    def __init__(self, torch, model, decay: float = 0.995):
        if not 0.0 < decay < 1.0:
            raise ValueError(f'EMA decay must be in (0, 1), got {decay}')
        self._torch = torch
        self.decay = float(decay)
        self.updates = 0
        self.shadow = {k: v.detach().float().clone() for k, v in model.state_dict().items()
                       if v.is_floating_point()}

    def update(self, model) -> None:
        self.updates += 1
        eff = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        with self._torch.no_grad():
            for k, v in model.state_dict().items():
                if k in self.shadow:
                    self.shadow[k].mul_(eff).add_(v.detach().float(), alpha=1.0 - eff)

    @contextmanager
    def apply(self, model):
        """Temporarily swap EMA weights onto ``model`` for validation/export."""
        backup = {}
        with self._torch.no_grad():
            state = model.state_dict()
            for k, ema_v in self.shadow.items():
                backup[k] = state[k].detach().clone()
                state[k].copy_(ema_v.to(dtype=state[k].dtype, device=state[k].device))
        try:
            yield model
        finally:
            with self._torch.no_grad():
                state = model.state_dict()
                for k, orig in backup.items():
                    state[k].copy_(orig)

    def state_dict_cpu(self, model) -> dict:
        out = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        for k, ema_v in self.shadow.items():
            out[k] = ema_v.detach().cpu().to(dtype=out[k].dtype).clone()
        return out


def hl_gauss_targets(values: np.ndarray, bin_edges: np.ndarray, sigma: float) -> np.ndarray:
    """HL-Gauss histogram targets (pure NumPy, exact Gaussian CDF integration over bins).

    ``bin_edges`` has length ``K + 1`` (monotonically increasing); returns ``[N, K]``
    probability rows summing to 1.
    """
    if sigma <= 0:
        raise ValueError('sigma must be positive')
    edges = np.asarray(bin_edges, dtype=np.float64)
    if edges.ndim != 1 or len(edges) < 2 or not np.all(np.diff(edges) > 0):
        raise ValueError('bin_edges must be strictly increasing 1D array with >= 2 edges')
    vals = np.asarray(values, dtype=np.float64)[:, None]
    z = (edges[None, :] - vals) / (math.sqrt(2.0) * float(sigma))
    # Vectorized erf via math.erf over flat view (exact IEEE-754, zero scipy dependency).
    erf_flat = np.fromiter((math.erf(v) for v in z.ravel()), dtype=np.float64, count=z.size)
    cdf = 0.5 * (1.0 + erf_flat.reshape(z.shape))
    probs = np.maximum(cdf[:, 1:] - cdf[:, :-1], 0.0)
    denom = probs.sum(axis=1, keepdims=True)
    # Clamp out-of-range tails to nearest edge bin if truncated mass is ~0.
    zero_mask = denom[:, 0] <= 1e-12
    if np.any(zero_mask):
        nearest = np.clip(np.searchsorted(edges, vals[zero_mask, 0]) - 1, 0, len(edges) - 2)
        probs[zero_mask] = 0.0
        probs[zero_mask, nearest] = 1.0
        denom = probs.sum(axis=1, keepdims=True)
    return (probs / denom).astype(np.float32)


def listwise_ranking_loss(torch, logits, rates, seg, n_decisions: int, temperature: float = 1.0):
    """Within-decision listwise cross-entropy aligning value logits with playout win rates."""
    scaled = logits / float(temperature)
    losses = []
    for d in range(n_decisions):
        mask = seg == d
        if int(mask.sum()) < 2:
            continue
        zd = scaled[mask]
        rd = rates[mask]
        target = torch.softmax(rd / max(float(temperature), 1e-6), dim=0)
        logp = torch.log_softmax(zd, dim=0)
        losses.append(-(target * logp).sum())
    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()


def symmetry_consistency_loss(torch, logits_a, logits_b):
    """Symmetric KL / MSE consistency between two hex symmetries of the same batch."""
    pa = torch.sigmoid(logits_a)
    pb = torch.sigmoid(logits_b)
    return torch.mean((pa - pb) ** 2)


def fit_temperature(logits: np.ndarray, labels: np.ndarray, lo: float = 0.25, hi: float = 4.0,
                    iters: int = 40) -> tuple[float, float, float]:
    """Golden-section search for post-hoc temperature ``T`` minimizing validation binary NLL.

    Returns ``(best_T, raw_nll, calibrated_nll)``. Pure NumPy (zero scipy/torch dependency).
    """
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)

    def nll(temp: float) -> float:
        s = z / temp
        # Numerically stable softplus(-s) = log(1 + exp(-s))
        pos = np.maximum(s, 0.0)
        loss = pos - s * y + np.log1p(np.exp(-np.abs(s)))
        return float(np.mean(loss))

    raw = nll(1.0)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = float(lo), float(hi)
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc, fd = nll(c), nll(d)
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = nll(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = nll(d)
    best_t = 0.5 * (a + b)
    best_loss = nll(best_t)
    if raw <= best_loss:
        return 1.0, raw, raw
    return best_t, raw, best_loss
