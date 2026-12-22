"""Serving of the tiles value transformer on encoder-v3 rows (``encoding_v3``; 1,797 features -> logit).

The same net as ``tiles_value.TilesValueNet`` (19 tile, 4 player and 1 global tokens; per-type input projections,
learned position and type embeddings, 4 pre-norm encoder layers, LayerNorm on the global token, linear head) with
wider tokens routed by ``encoding_v3.token_index``: tile 158 (v2's 116 + its corners' vertex and sides' edge
columns), player 36 (27 + 9), global 61 (20 + 41). ``tiles_value`` is not modified: encoder-v2 checkpoints load
and serve exactly as before (``tests/test_encoding_v3.py``), and a v3 net whose new input columns carry zero
weight computes the v2 net it embeds.

Kernels: float64 always runs NumPy (as v2). float32 runs the native Apple Accelerate kernel
``catan_ai._tiles_accel_v3`` (source ``scripts/_tiles_accel_v3.c``: v2's float32 arithmetic with the token layout
passed at creation) under ``CATAN_TILES_ACCEL=1`` on the Cython engine, verified against the native manifest
(``tiles_v3_*``) exactly as ``tiles_value._verify_native_accel`` verifies the v2 kernel, failing closed; otherwise
float32 NumPy. ``tests/test_tiles_accel_v3.py`` holds the kernel parity. Exports carry ``encoder: v3`` in the meta
and the three token indices in the npz; the loader refuses anything else, checks the SHA-256 against the meta and
the parity probe against torch logits.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import sys

from contextlib import contextmanager
from importlib import import_module
from importlib.util import find_spec
import os

from catan_ai.tiles_value import D, LAYERS, PARITY_ATOL, TilesValueNet, native_accel_requested, resolve_dtype_name

N_TOKENS = 24
HERE = Path(__file__).resolve().parent
KERNEL_SOURCE = HERE / '_tiles_accel_v3.c'
KERNEL_MODULE = 'catan_ai._tiles_accel_v3'
if str(HERE) not in sys.path:   # encoding_v3 lives beside this module
    sys.path.insert(0, str(HERE))


def verify_native_accel_v3():
    """The verified ``catan_ai._tiles_accel_v3`` module under Cython (None on the Python engine), failing closed if
    the manifest lacks it, its source or binary hash differs, or the import resolves elsewhere."""
    import catan_ai
    from catan_ai.engine import BACKEND
    if BACKEND != 'cython':
        return None
    root = Path(catan_ai.__file__).resolve().parent
    manifest_path = root / '_native_manifest.json'
    if not manifest_path.exists() or not KERNEL_SOURCE.exists():
        raise RuntimeError('native manifest or scripts/_tiles_accel_v3.c missing; rebuild native engine')
    manifest = json.loads(manifest_path.read_text())
    if not all(k in manifest for k in ('tiles_v3_binary', 'tiles_v3_source_sha256', 'tiles_v3_binary_sha256')):
        raise RuntimeError('compiled native manifest is missing v3 tiles accelerator provenance; rebuild native engine')
    if hashlib.sha256(KERNEL_SOURCE.read_bytes()).hexdigest() != manifest['tiles_v3_source_sha256']:
        raise RuntimeError('compiled v3 tiles accelerator source is stale; rebuild native engine')
    name = manifest['tiles_v3_binary']
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise RuntimeError('invalid v3 tiles accelerator binary filename; rebuild native engine')
    binary = (root / name).resolve()
    spec = find_spec(KERNEL_MODULE)
    if binary.parent != root or spec is None or spec.origin is None or Path(spec.origin).resolve() != binary:
        raise RuntimeError('v3 tiles accelerator path differs from manifest; rebuild native engine')
    if hashlib.sha256(binary.read_bytes()).hexdigest() != manifest['tiles_v3_binary_sha256']:
        raise RuntimeError('compiled v3 tiles accelerator binary differs from manifest; rebuild native engine')
    try:
        module = import_module(KERNEL_MODULE)
    except ImportError as exc:
        raise RuntimeError('cannot load verified v3 tiles accelerator; rebuild native engine') from exc
    if Path(module.__file__).resolve() != binary:
        raise RuntimeError('loaded v3 tiles accelerator differs from manifest; rebuild native engine')
    return module


def active_native_accel_v3():
    """As ``tiles_value._active_native_accel``: only on explicit ``CATAN_TILES_ACCEL=1``, Accelerate required."""
    if not native_accel_requested():
        return None
    try:
        mod = verify_native_accel_v3()
        if mod is not None and not mod.HAS_ACCELERATE:
            raise RuntimeError('CATAN_TILES_ACCEL=1 requires a native build with Apple Accelerate')
        return mod
    except (OSError, ValueError, RuntimeError):
        if os.environ.get('CATAN_ENGINE') == 'auto':
            return None
        raise


def native_accel_binary_v3():
    """The verified v3 kernel binary path when active, else None (receipts and arena admission record it)."""
    mod = active_native_accel_v3()
    return None if mod is None else str(Path(mod.__file__).resolve())


def token_arrays(np):
    from encoding_v3 import token_index
    tiles, players, glob = token_index()
    return (np.asarray(tiles, dtype=np.int64), np.asarray(players, dtype=np.int64), np.asarray(glob, dtype=np.int64))


class TilesValueNetV3(TilesValueNet):
    """NumPy forward pass of an exported encoder-v3 tiles transformer."""

    ENCODER = 'v3'

    def _find_fixed_inputs(self):
        """The global inputs that never varied in training (sd at the 1e-6 floor) and their training value: for the
        pinned nets rolled, free roads, the phase and the trade offer of an end-of-turn row. Any other value there is
        divided by 1e-6 and swamps the net, which then returns the same number for every board."""
        from encoding_v3 import WIDTH, XG0
        np = self.np
        fixed = np.flatnonzero(self.sd <= 1.001e-6)
        self._fixed = fixed[(fixed >= XG0) & (fixed < WIDTH)]
        self._fixed_values = self.mean[self._fixed]

    def logits(self, rows):
        rows = self.np.asarray(rows)
        if (len(self._fixed) and rows.ndim == 2 and rows.shape[1] == len(self.sd)
                and (rows[:, self._fixed] != self._fixed_values).any()):
            raise ValueError('a row differs from training in an input that never varied there; this net scores '
                             'end-of-turn rows only (encoding_v3.end_turn_context)')
        return super().logits(rows)

    def _build_native_engine(self, mod=None):
        """float32 only, as v2: the native kernel with this net's three token gathers (``tidx``/``pidx``/``gidx``)."""
        self._native_mod = None
        self._native_engine = None
        if self.dtype_name != 'float32' or self.w['encoder.layers.0.linear1.weight'].shape != (256, D):
            return
        accel = active_native_accel_v3() if mod is None else mod
        if accel is None:
            return
        np = self.np

        def c(a):
            return np.ascontiguousarray(a, dtype=self.dtype)

        def i32(a):
            return np.ascontiguousarray(np.asarray(a).reshape(-1), dtype=np.int32)
        layers = []
        for i in range(LAYERS):
            p = f'encoder.layers.{i}'
            layers.append((
                c(self.w[f'{p}.norm1.weight']), c(self.w[f'{p}.norm1.bias']),
                c(self.wt[f'{p}.self_attn.in_proj_weight']), c(self.w[f'{p}.self_attn.in_proj_bias']),
                c(self.wt[f'{p}.self_attn.out_proj.weight']), c(self.w[f'{p}.self_attn.out_proj.bias']),
                c(self.w[f'{p}.norm2.weight']), c(self.w[f'{p}.norm2.bias']),
                c(self.wt[f'{p}.linear1.weight']), c(self.w[f'{p}.linear1.bias']),
                c(self.wt[f'{p}.linear2.weight']), c(self.w[f'{p}.linear2.bias']),
            ))
        self._native_engine = accel.create_f32(
            i32(self.tidx), i32(self.pidx), i32(self.gidx),
            c(self.mean), c(self.sd), c(self.embed),
            c(self.wt['tile.weight']), c(self.w['tile.bias']),
            c(self.wt['player.weight']), c(self.w['player.bias']),
            c(self.wt['glob.weight']), c(self.w['glob.bias']),
            tuple(layers),
            c(self.w['norm.weight']), c(self.w['norm.bias']),
            c(self.wt['head.weight']), c(self.w['head.bias']),
        )
        self._native_mod = accel

    @classmethod
    def from_arrays(cls, w, mean, sd, tidx=None, embed=None, *, dtype='float64', meta=None, tokens=None):
        """In-memory net; ``tokens`` (tile, player, global indices) defaults to ``encoding_v3.token_index`` (tests
        pass v2's layout to cross-check the kernel against the v2 net)."""
        import numpy as np
        net = cls.__new__(cls)
        net._init_runtime(np, resolve_dtype_name(dtype))
        net.meta = {'encoder': 'v3', **(meta or {})}
        net.w = {k: np.asarray(v, dtype=net.dtype) for k, v in w.items()}
        net.wt = {k: np.ascontiguousarray(v.T) for k, v in net.w.items() if v.ndim == 2}
        net.mean, net.sd = np.asarray(mean, dtype=net.dtype), np.asarray(sd, dtype=net.dtype)
        net.tidx, net.pidx, net.gidx = (token_arrays(np) if tokens is None else
                                        tuple(np.asarray(t, dtype=np.int64) for t in tokens))
        types = np.asarray([0] * 19 + [1] * 4 + [2])
        net.embed = np.asarray(embed, dtype=net.dtype) if embed is not None else net.w['pos'] + net.w['kind'][types]
        net._find_fixed_inputs()
        net._build_native_engine()
        net.parity_max_abs_diff = 0.0
        return net

    def __init__(self, stem, *, dtype=None, _meta_bytes=None, _npz_bytes=None):
        import numpy as np
        self._init_runtime(np, resolve_dtype_name(dtype))
        stem = str(stem)
        meta_raw = _meta_bytes if _meta_bytes is not None else Path(f'{stem}.meta.json').read_bytes()
        meta = json.loads(meta_raw.decode('utf-8'))
        if meta.get('encoder') != 'v3':
            raise ValueError('not an encoder-v3 tiles export')
        raw = _npz_bytes if _npz_bytes is not None else Path(f'{stem}.npz').read_bytes()
        if hashlib.sha256(raw).hexdigest() != meta['npz_sha256']:
            raise ValueError('tiles value weights do not match their metadata')
        with np.load(io.BytesIO(raw)) as data:
            self.meta = meta
            self.w = {k[2:]: data[k].astype(self.dtype) for k in data.files if k.startswith('w:')}
            self.wt = {k: np.ascontiguousarray(v.T) for k, v in self.w.items() if v.ndim == 2}
            self.mean, self.sd = data['mean'].astype(self.dtype), data['sd'].astype(self.dtype)
            self.tidx, self.pidx, self.gidx = token_arrays(np)
            for name, mine in (('tidx', self.tidx), ('pidx', self.pidx), ('gidx', self.gidx)):
                if not np.array_equal(mine, data[name]):
                    raise ValueError(f'{name}: token index differs from the trained one')
            types = np.asarray([0] * 19 + [1] * 4 + [2])
            if not np.array_equal(types, data['types']):
                raise ValueError('token types differ from the trained ones')
            self.embed = self.w['pos'] + self.w['kind'][types]
            self._find_fixed_inputs()
            self._build_native_engine()
            # The parity rows are noise and boards of every phase: a numerical check, so not through the input guard.
            diff = float(np.max(np.abs(super().logits(data['parity_x']) - data['parity_logit'])))
        if not diff < PARITY_ATOL:
            raise ValueError(f'numpy forward pass disagrees with the exported torch logits ({diff:.3g})')
        self.parity_max_abs_diff = diff

    def _numpy_forward_standardized(self, x):
        np = self.np
        h = np.concatenate([self._lin(x[:, self.tidx], 'tile'), self._lin(x[:, self.pidx], 'player'),
                            self._lin(x[:, self.gidx], 'glob')[:, None]], 1) + self.embed
        for i in range(LAYERS):
            p = f'encoder.layers.{i}'
            h = h + self._attention(self._ln(h, f'{p}.norm1'), f'{p}.self_attn')
            f = np.maximum(self._lin(self._ln(h, f'{p}.norm2'), f'{p}.linear1'), self._zero)
            h = h + self._lin(f, f'{p}.linear2')
        return self._lin(self._ln(h[:, -1], 'norm'), 'head')[:, 0]


class V3ServingNet:
    """``self.net`` for a planner that scores v2 rows: maps each batch to v3 rows with the bound root context
    (``encoding_v3.V3Rows``) and scores them with a ``TilesValueNetV3``. ``bind(view)`` once per decision.

    ``dtype_name`` and ``_native_engine`` are the inner net's, so ``arena_tiles.identity`` / ``attest`` see the kernel
    the v3 net actually runs (float32 Accelerate under a bound arena dtype, as every v2 seat)."""

    def __init__(self, net: TilesValueNetV3):
        self.inner = net
        self.rows = None
        self.view = None
        self.meta = net.meta
        self.dtype_name = net.dtype_name

    @property
    def _native_engine(self):
        return self.inner._native_engine

    def bind(self, view):
        from encoding_v3 import V3Rows
        self.view = view
        self.rows = V3Rows(view)

    @contextmanager
    def seat_rows(self, seat: int):
        """Score rows encoded from ``seat``'s perspective (``encode_world(world, seat)``) inside the block: the bound
        decision's public context made relative to ``seat`` (``encoding_v3.V3Rows(view, seat)``). The trade-answer
        value arm scores the proposer's rows this way."""
        from encoding_v3 import V3Rows
        if self.view is None:
            raise RuntimeError('V3ServingNet.seat_rows before a decision bound its context')
        rows = self.rows
        self.rows = V3Rows(self.view, seat)
        try:
            yield self
        finally:
            self.rows = rows

    def logits(self, rows):
        if self.rows is None:
            raise RuntimeError('V3ServingNet scored rows before a decision bound its context')
        return self.inner.logits(self.rows(rows))

    def __deepcopy__(self, memo):
        return self


def bind_planner(bot, net: TilesValueNetV3):
    """Give ``bot`` the v3 net: ``bot.net`` maps its v2 rows to v3, and every ``choose`` binds the decision's view
    first (instance attributes only; the planner's class and every pinned file are untouched)."""
    serving = V3ServingNet(net)
    choose = bot.choose

    def bound_choose(view, seat, *args, **kwargs):
        serving.bind(view)
        return choose(view, seat, *args, **kwargs)
    bot.net = serving
    bot.choose = bound_choose
    return bot


def load_tiles_value_net_v3(stem, *, dtype=None):
    return TilesValueNetV3(Path(stem).resolve(), dtype=resolve_dtype_name(dtype))
