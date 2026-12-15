"""NumPy serving of the tiles value transformer on encoder-v3 rows (``encoding_v3``; 1,777 features -> logit).

The same net as ``tiles_value.TilesValueNet`` (19 tile, 4 player and 1 global tokens; per-type input projections,
learned position and type embeddings, 4 pre-norm encoder layers, LayerNorm on the global token, linear head) with
wider tokens routed by ``encoding_v3.token_index``: tile 158 (v2's 116 + its corners' vertex and sides' edge
columns), player 31 (27 + 4), global 61 (20 + 41). ``tiles_value`` is not modified: encoder-v2 checkpoints load
and serve exactly as before (``tests/test_encoding_v3.py``), and a v3 net whose new input columns carry zero
weight computes the v2 net it embeds.

There is no Accelerate kernel for these widths (``_tiles_accel.c`` fixes the v2 layout), so the net runs NumPy in
float64 (default) or float32. Exports carry ``encoder: v3`` in the meta and the three token indices in the npz;
the loader refuses anything else, checks the SHA-256 against the meta and the parity probe against torch logits.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import sys

from catan_ai.tiles_value import LAYERS, PARITY_ATOL, TilesValueNet, resolve_dtype_name

N_TOKENS = 24
if str(Path(__file__).resolve().parent) not in sys.path:   # encoding_v3 lives beside this module
    sys.path.insert(0, str(Path(__file__).resolve().parent))


def token_arrays(np):
    from encoding_v3 import token_index
    tiles, players, glob = token_index()
    return (np.asarray(tiles, dtype=np.int64), np.asarray(players, dtype=np.int64), np.asarray(glob, dtype=np.int64))


class TilesValueNetV3(TilesValueNet):
    """NumPy forward pass of an exported encoder-v3 tiles transformer."""

    ENCODER = 'v3'

    def _build_native_engine(self, mod=None):
        self._native_mod = None
        self._native_engine = None   # no kernel for v3 widths: NumPy only

    @classmethod
    def from_arrays(cls, w, mean, sd, tidx=None, embed=None, *, dtype='float64', meta=None):
        import numpy as np
        net = cls.__new__(cls)
        net._init_runtime(np, resolve_dtype_name(dtype))
        net.meta = {'encoder': 'v3', **(meta or {})}
        net.w = {k: np.asarray(v, dtype=net.dtype) for k, v in w.items()}
        net.wt = {k: np.ascontiguousarray(v.T) for k, v in net.w.items() if v.ndim == 2}
        net.mean, net.sd = np.asarray(mean, dtype=net.dtype), np.asarray(sd, dtype=net.dtype)
        net.tidx, net.pidx, net.gidx = token_arrays(np)
        types = np.asarray([0] * 19 + [1] * 4 + [2])
        net.embed = np.asarray(embed, dtype=net.dtype) if embed is not None else net.w['pos'] + net.w['kind'][types]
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
            self._build_native_engine()
            diff = float(np.max(np.abs(self.logits(data['parity_x']) - data['parity_logit'])))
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
    (``encoding_v3.V3Rows``) and scores them with a ``TilesValueNetV3``. ``bind(view)`` once per decision."""

    def __init__(self, net: TilesValueNetV3):
        self.inner = net
        self.rows = None
        self.meta = net.meta
        self.dtype_name = net.dtype_name
        self._native_engine = None

    def bind(self, view):
        from encoding_v3 import V3Rows
        self.rows = V3Rows(view)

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
