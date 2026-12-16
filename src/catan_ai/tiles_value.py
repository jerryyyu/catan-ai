"""NumPy serving of the arch-bakeoff ``tiles`` value transformer (encoder-v2 rows -> logit).

Reproduces ``make_net(torch, 'tiles', board)`` from ``scripts/arch_bakeoff.py`` without
torch: standardize the 1,324 features with the checkpoint's ``mean``/``sd``; build 19
tile tokens (tile block + its 6 corner vertex blocks + its 6 side edge blocks, corners
counterclockwise by angle from the tile centre), 4 player tokens and 1 global token;
per-type linear projections plus learned position and type embeddings; 4 pre-norm
encoder layers (d 128, 4 heads, MLP 256, ReLU); LayerNorm on the global token and a
linear head giving the logit of P(I win).

Weights come from ``<stem>.npz`` written by ``scripts/export_tiles_npz.py``; the loader
refuses a file whose SHA-256 differs from ``<stem>.meta.json``, refuses a tokenizer
index that differs from the trained one, and checks its logits against the torch logits
stored with the export (parity probe) before use.
"""
from functools import lru_cache
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
from importlib import import_module
from importlib.util import find_spec
import io
import json
import math
import os
from pathlib import Path

from .numeric import csum

N_TILES, N_VERTICES, N_EDGES, N_PLAYERS = 19, 54, 72, 4
TILE_W, VERTEX_W, EDGE_W, PLAYER_W, GLOBAL_W = 8, 14, 4, 27, 20
V0 = N_TILES * TILE_W
E0 = V0 + N_VERTICES * VERTEX_W
P0 = E0 + N_EDGES * EDGE_W
G0 = P0 + N_PLAYERS * PLAYER_W
WIDTH = G0 + GLOBAL_W
TOKEN_W = TILE_W + 6 * VERTEX_W + 6 * EDGE_W
D, HEADS, LAYERS = 128, 4, 4
LN_EPS = 1e-5
PARITY_ATOL = 1e-4

TILES_V1 = Path(__file__).resolve().parents[2] / 'checkpoints' / 'value_tiles_v1'


def board():
    from .encoding import size
    from .engine import Game
    if size() != WIDTH:
        raise ValueError('encoder-v2 width differs from the tiles tokenizer layout')
    b = Game.new(list('abcd'), 0).board
    if (len(b.tiles), len(b.vertices), len(b.edges)) != (N_TILES, N_VERTICES, N_EDGES):
        raise ValueError('board topology differs from the encoder layout')
    return b


def tile_geometry(b):
    """Per tile: corner vertex ids counterclockwise by angle from the tile centre (smallest
    angle in [0, 360) first) and side k = the edge between corners k and k+1."""
    eindex = {tuple(sorted(e)): i for i, e in enumerate(b.edges)}
    out = []
    for tile in b.tiles:
        cx = csum(b.vertices[v][0] for v in tile.vertices) / len(tile.vertices)
        cy = csum(b.vertices[v][1] for v in tile.vertices) / len(tile.vertices)

        def angle(v, cx=cx, cy=cy):
            x, y = b.vertices[v]
            return round(math.degrees(math.atan2(y - cy, x - cx)) % 360, 3) % 360
        corners = sorted(tile.vertices, key=angle)
        if len(corners) != 6:
            raise ValueError('tile without six corners')
        sides = [eindex[tuple(sorted((corners[k], corners[(k + 1) % 6])))] for k in range(6)]
        out.append((corners, sides))
    return out


@lru_cache(maxsize=1)
def _default_tile_index():
    return tuple(tuple(row) for row in tile_index(board()))


def tile_index(b=None):
    """[19][116] flat feature indices of each tile token."""
    if b is None:
        return [list(row) for row in _default_tile_index()]
    rows = []
    for t, (corners, sides) in enumerate(tile_geometry(b)):
        row = list(range(t * TILE_W, (t + 1) * TILE_W))
        for v in corners:
            row += range(V0 + v * VERTEX_W, V0 + (v + 1) * VERTEX_W)
        for e in sides:
            row += range(E0 + e * EDGE_W, E0 + (e + 1) * EDGE_W)
        rows.append(row)
    return rows


_NET_CACHE: dict[tuple[str, str, str, str, bool], 'TilesValueNet'] = {}
VALID_DTYPES = ('float64', 'float32')
_TILES_DTYPE: ContextVar[str] = ContextVar('catan_tiles_dtype', default='float64')
_TILES_ACCEL_F64: ContextVar[bool] = ContextVar('catan_tiles_accel_f64', default=False)


def current_tiles_dtype() -> str:
    """Return the active scoped precision for ``TilesValueNet`` (strictly ``float64`` by default)."""
    return _TILES_DTYPE.get()


def current_tiles_accel_f64() -> bool:
    """Return whether opt-in native float64 Accelerate (``EngineF64``) is active in this scope."""
    return _TILES_ACCEL_F64.get()


@contextmanager
def use_tiles_accel_f64(enabled: bool = True):
    """Explicitly opt into the fused C/Accelerate ``EngineF64`` kernel for ``float64`` nets.

    Disabled by default so ``float64`` stays bit-exact NumPy even when ``CATAN_TILES_ACCEL=1``.
    """
    token = _TILES_ACCEL_F64.set(bool(enabled))
    try:
        yield _TILES_ACCEL_F64.get()
    finally:
        _TILES_ACCEL_F64.reset(token)


def resolve_dtype_name(dtype=None) -> str:
    name = _TILES_DTYPE.get() if dtype is None else dtype
    if name not in VALID_DTYPES:
        raise ValueError(f'unsupported TilesValueNet dtype {name!r}; expected one of {VALID_DTYPES}')
    return name


@contextmanager
def use_tiles_dtype(dtype: str):
    """Explicitly scope ``TilesValueNet`` precision for configured producers (never via ambient env)."""
    token = _TILES_DTYPE.set(resolve_dtype_name(dtype))
    try:
        yield _TILES_DTYPE.get()
    finally:
        _TILES_DTYPE.reset(token)


def load_tiles_value_net(stem=TILES_V1, *, dtype=None):
    """Return a SHA-256-verified, cached immutable ``TilesValueNet`` for ``stem``.

    Hashing both ``.meta.json`` and ``.npz`` on every call keeps tamper detection exact while
    avoiding repeated ``np.load``, weight casting and parity-probe execution across games.
    Includes the resolved runtime precision in the cache key so ``float64`` and opt-in
    ``float32`` instances never collide. If ``TilesValueNet`` has been monkeypatched by a test,
    bypass the cache."""
    dtype_name = resolve_dtype_name(dtype)
    if TilesValueNet is not _REAL_TILES_VALUE_NET:
        return TilesValueNet(stem) if dtype is None else TilesValueNet(stem, dtype=dtype_name)
    resolved = str(Path(stem).resolve())
    meta_bytes = Path(f'{resolved}.meta.json').read_bytes()
    npz_bytes = Path(f'{resolved}.npz').read_bytes()
    accel_on = native_accel_requested() and (dtype_name == 'float32' or current_tiles_accel_f64())
    key = (resolved, dtype_name, hashlib.sha256(meta_bytes).hexdigest(), hashlib.sha256(npz_bytes).hexdigest(),
           accel_on)
    net = _NET_CACHE.get(key)
    if net is None:
        net = TilesValueNet(resolved, dtype=dtype_name, _meta_bytes=meta_bytes, _npz_bytes=npz_bytes)
        _NET_CACHE[key] = net
    return net


def native_accel_requested():
    return os.environ.get('CATAN_TILES_ACCEL') == '1'


def _verify_native_accel():
    """Return the verified ``_tiles_accel`` module under Cython, failing closed if missing or stale."""
    from .engine import BACKEND
    if BACKEND != 'cython':
        return None
    root = Path(__file__).resolve().parent
    manifest_path = root / '_native_manifest.json'
    source_path = root / '_tiles_accel.c'
    if not manifest_path.exists() or not source_path.exists():
        raise RuntimeError('native manifest or _tiles_accel.c missing under CATAN_ENGINE=cython; rebuild native engine')
    manifest = json.loads(manifest_path.read_text())
    if 'tiles_binary' not in manifest or 'tiles_source_sha256' not in manifest or 'tiles_binary_sha256' not in manifest:
        raise RuntimeError('compiled native manifest is missing tiles accelerator provenance; rebuild native engine')
    if hashlib.sha256(source_path.read_bytes()).hexdigest() != manifest.get('tiles_source_sha256'):
        raise RuntimeError('compiled tiles accelerator source is stale; rebuild native engine')
    name = manifest['tiles_binary']
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise RuntimeError('invalid tiles accelerator binary filename; rebuild native engine')
    binary = (root / name).resolve()
    module_name = f'{__package__}._tiles_accel'
    spec = find_spec(module_name)
    if (binary.parent != root or spec is None or spec.origin is None
            or Path(spec.origin).resolve() != binary):
        raise RuntimeError('tiles accelerator path differs from manifest; rebuild native engine')
    if hashlib.sha256(binary.read_bytes()).hexdigest() != manifest['tiles_binary_sha256']:
        raise RuntimeError('compiled tiles accelerator binary differs from manifest; rebuild native engine')
    try:
        module = import_module(module_name)
    except ImportError as exc:
        raise RuntimeError('cannot load verified tiles accelerator; rebuild native engine') from exc
    if Path(module.__file__).resolve() != binary:
        raise RuntimeError('loaded tiles accelerator differs from manifest; rebuild native engine')
    return module


def native_accel_binary():
    """Return the verified ``_tiles_accel`` binary path when active under Cython, else ``None``."""
    mod = _active_native_accel()
    if mod is None:
        return None
    return str(Path(mod.__file__).resolve())


def _active_native_accel():
    """Enable Accelerate only on explicit request. Auto backend selection tolerates older builds."""
    if not native_accel_requested():
        return None
    try:
        mod = _verify_native_accel()
        if mod is not None and not mod.HAS_ACCELERATE:
            raise RuntimeError('CATAN_TILES_ACCEL=1 requires a native build with Apple Accelerate')
        return mod
    except (OSError, ValueError, RuntimeError):
        if os.environ.get('CATAN_ENGINE') == 'auto':
            return None
        raise


def tokenize(np, x, tidx):
    """Standardized rows [n, 1324] -> (tile [n, 19, 116], player [n, 4, 27], global [n, 20])."""
    n = len(x)
    return x[:, tidx], x[:, P0:G0].reshape(n, N_PLAYERS, PLAYER_W), x[:, G0:]


class TilesValueNet:
    """NumPy / native Accelerate forward pass of the exported tiles transformer (float64 default; opt-in float32)."""

    def _init_runtime(self, np, dtype_name):
        self.np = np
        self.dtype_name = dtype_name
        self.dtype = np.float64 if dtype_name == 'float64' else np.float32
        self._ln_eps = self.dtype(LN_EPS)
        self._zero = self.dtype(0.0)
        self._sqrt_hd = self.dtype(math.sqrt(D // HEADS))
        self._native_mod = None
        self._native_engine = None

    def _build_native_engine(self, mod=None):
        self._native_mod = None
        self._native_engine = None
        use_f64 = self.dtype_name == 'float64' and current_tiles_accel_f64()
        if (self.dtype_name != 'float32' and not use_f64) or self.w['encoder.layers.0.linear1.weight'].shape != (256, D):
            return
        accel = _active_native_accel() if mod is None else mod
        if accel is None:
            return
        np = self.np
        dt = self.dtype

        def c(a):
            return np.ascontiguousarray(a, dtype=dt)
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
        creator = accel.create_f64 if use_f64 else accel.create_f32
        self._native_engine = creator(
            np.ascontiguousarray(self.tidx, dtype=np.int32),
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
    def from_arrays(cls, w, mean, sd, tidx, embed, *, dtype='float64', meta=None):
        """Construct a ``TilesValueNet`` directly from in-memory weight arrays (for fixtures/exports)."""
        import numpy as np
        dtype_name = resolve_dtype_name(dtype)
        net = cls.__new__(cls)
        net._init_runtime(np, dtype_name)
        net.meta = meta or {}
        net.w = {k: np.asarray(v, dtype=net.dtype) for k, v in w.items()}
        net.wt = {k: np.ascontiguousarray(v.T) for k, v in net.w.items() if v.ndim == 2}
        net.mean = np.asarray(mean, dtype=net.dtype)
        net.sd = np.asarray(sd, dtype=net.dtype)
        net.tidx = np.asarray(tidx, dtype=np.int64)
        net.embed = np.asarray(embed, dtype=net.dtype)
        net._build_native_engine()
        net.parity_max_abs_diff = 0.0
        return net

    def __init__(self, stem=TILES_V1, *, dtype=None, _meta_bytes=None, _npz_bytes=None):
        import numpy as np
        dtype_name = resolve_dtype_name(dtype)
        self._init_runtime(np, dtype_name)
        stem = str(stem)
        meta_raw = _meta_bytes if _meta_bytes is not None else Path(f'{stem}.meta.json').read_bytes()
        meta = json.loads(meta_raw.decode('utf-8'))
        raw = _npz_bytes if _npz_bytes is not None else Path(f'{stem}.npz').read_bytes()
        if hashlib.sha256(raw).hexdigest() != meta['npz_sha256']:
            raise ValueError('tiles value weights do not match their metadata')
        with np.load(io.BytesIO(raw)) as data:
            self.meta = meta
            self.w = {k[2:]: data[k].astype(self.dtype) for k in data.files if k.startswith('w:')}
            self.wt = {k: np.ascontiguousarray(v.T) for k, v in self.w.items() if v.ndim == 2}
            self.mean, self.sd = data['mean'].astype(self.dtype), data['sd'].astype(self.dtype)
            self.tidx = np.asarray(tile_index(), dtype=np.int64)
            if not np.array_equal(self.tidx, data['tidx']):
                raise ValueError('tile tokenizer index differs from the trained one')
            types = np.asarray([0] * N_TILES + [1] * N_PLAYERS + [2])
            if not np.array_equal(types, data['types']):
                raise ValueError('token types differ from the trained ones')
            self.embed = self.w['pos'] + self.w['kind'][types]
            self._build_native_engine()
            got = self.logits(data['parity_x'])
            diff = float(np.max(np.abs(got - data['parity_logit'])))
        if not diff < PARITY_ATOL:
            raise ValueError(f'numpy forward pass disagrees with the exported torch logits ({diff:.3g})')
        self.parity_max_abs_diff = diff

    def __deepcopy__(self, memo):
        # Weights and metadata are immutable; avoid failing on module attr ``self.np`` or cloning MBs per playout.
        return self

    def _ln(self, h, name):
        np = self.np
        mu = h.mean(-1, keepdims=True)
        diff = h - mu
        var = (diff * diff).mean(-1, keepdims=True)
        return diff / np.sqrt(var + self._ln_eps) * self.w[f'{name}.weight'] + self.w[f'{name}.bias']

    def _lin(self, h, name):
        return h @ self.wt[f'{name}.weight'] + self.w[f'{name}.bias']

    def _attention(self, h, p):
        np = self.np
        n, t, _ = h.shape
        hd = D // HEADS
        qkv = h @ self.wt[f'{p}.in_proj_weight'] + self.w[f'{p}.in_proj_bias']
        q, k, v = (qkv[..., i * D:(i + 1) * D].reshape(n, t, HEADS, hd).transpose(0, 2, 1, 3) for i in range(3))
        s = q @ k.transpose(0, 1, 3, 2) / self._sqrt_hd
        s = np.exp(s - s.max(-1, keepdims=True))
        a = (s / s.sum(-1, keepdims=True)) @ v
        return self._lin(a.transpose(0, 2, 1, 3).reshape(n, t, D), f'{p}.out_proj')

    def standardize(self, rows):
        return (self.np.asarray(rows, dtype=self.dtype) - self.mean) / self.sd

    def _numpy_forward_standardized(self, x):
        np = self.np
        tile, player, glob = tokenize(np, x, self.tidx)
        h = np.concatenate([self._lin(tile, 'tile'), self._lin(player, 'player'),
                            self._lin(glob, 'glob')[:, None]], 1) + self.embed
        for i in range(LAYERS):
            p = f'encoder.layers.{i}'
            h = h + self._attention(self._ln(h, f'{p}.norm1'), f'{p}.self_attn')
            f = np.maximum(self._lin(self._ln(h, f'{p}.norm2'), f'{p}.linear1'), self._zero)
            h = h + self._lin(f, f'{p}.linear2')
        return self._lin(self._ln(h[:, -1], 'norm'), 'head')[:, 0]

    def _native_forward(self, rows, standardize):
        arr = self.np.ascontiguousarray(rows, dtype=self.dtype)
        out = self.np.empty(len(arr), dtype=self.dtype)
        forward_fn = self._native_mod.forward_f64 if self.dtype_name == 'float64' else self._native_mod.forward_f32
        # Bound the reusable C workspace even when an offline caller passes a large batch.
        batch_size = 128
        for start in range(0, len(arr), batch_size):
            chunk = slice(start, start + batch_size)
            forward_fn(self._native_engine, arr[chunk], out[chunk], standardize)
        return out

    def forward_standardized(self, x):
        if self._native_engine is not None:
            return self._native_forward(x, standardize=False)
        return self._numpy_forward_standardized(x)

    def logits(self, rows):
        if self._native_engine is not None:
            return self._native_forward(rows, standardize=True)
        return self._numpy_forward_standardized(self.standardize(rows))


_REAL_TILES_VALUE_NET = TilesValueNet
