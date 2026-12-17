"""C++17 / Apple Accelerate encoder-v3 observation extension and float64 TilesValueNetV3 engine.

Focused, opt-in native primitives with zero changes to existing files or pinned dependencies:
1. Native C++17 64-bit bitmask BFS ``extend_v3`` (``f64->f64``, ``f64->f32``, ``f32->f32``)
   with exact board-hit memcpy of the 396 graph columns (byte-exact with ``encoding_v3.extend``).
2. Native C++17 / Apple Accelerate ``TilesV3AccelNet`` (``float64``, ``cblas_dgemm`` + ``vvexp``):
   - 8-entry LRU static-tile online-softmax Layer-0 board cache (exact ``memcmp`` key
     verification), eliminating tile gather/standardize/projection, Layer-0 tile LN1+QKV,
     and the 19x19 tile-tile attention block on constant-board batches;
   - per-tile input deduplication on mixed-board batches;
   - Layer-3 last-token-only evaluation and L2-friendly ``B <= 32`` chunking;
   - thread-safe workspace locking and float64 embedding construction matching NumPy float64
     to ``~1e-14``.

Build once (or automatically into ``DEFAULT_BUILD`` on first use):

    PYTHONPATH=src:. .venv/bin/python tools/openhex/v3_accel.py
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import fcntl
import functools
from hashlib import sha256
import io
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import threading

import numpy as np

from catan_ai import encoding as enc
from catan_ai.engine import Game
from catan_ai.tiles_value import D, LAYERS, PARITY_ATOL, resolve_dtype_name, tile_geometry, tile_index as v2_tile_index

ROOT = Path(__file__).resolve().parents[2]
CPP_SOURCE = Path(__file__).with_suffix('.cpp')
DEFAULT_BUILD = ROOT / 'runs/v3-accel-v1'
_DEFAULT_BUILD_KEY = str(DEFAULT_BUILD.resolve())
BINARY_NAME = 'libv3_accel.dylib' if platform.system() == 'Darwin' else 'libv3_accel.so'

ENCODER = 'v3'
V2_WIDTH = 1324
N_TILES, N_VERTICES, N_EDGES, N_PLAYERS = 19, 54, 72, 4
V0, E0, P0, G0 = 152, 908, 1196, 1304
VX, EX, PX, GX = 6, 1, 9, 41
XV0 = V2_WIDTH
XE0 = XV0 + N_VERTICES * VX      # 1648
XP0 = XE0 + N_EDGES * EX         # 1720
XG0 = XP0 + N_PLAYERS * PX       # 1756
WIDTH = XG0 + GX                 # 1797

PHASES = (
    'setup_settlement', 'setup_road', 'roll', 'actions', 'discard',
    'robber', 'steal', 'trade_response', 'free_roads',
)
_PHASE_INDEX = {p: i for i, p in enumerate(PHASES)}

_LIB_CACHE: dict[str, tuple[ctypes.CDLL, dict]] = {}
_LOADED_BINARY_SHA: dict[str, str] = {}
_LIB_LOCK = threading.Lock()


def _resolve_build_key(build_dir: Path) -> str:
    if build_dir is DEFAULT_BUILD:
        return _DEFAULT_BUILD_KEY
    return str(Path(build_dir).resolve())


# ---------------------------------------------------------------------------------------------
# Build & verification
# ---------------------------------------------------------------------------------------------

@contextmanager
def _build_lock(target: Path):
    target.mkdir(parents=True, exist_ok=True)
    lock_path = target / '.build.lock'
    with lock_path.open('a+') as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _probe_binary_accelerate(binary: Path) -> bool:
    out = subprocess.check_output(
        [
            sys.executable, '-I', '-c',
            'import ctypes, sys; lib = ctypes.CDLL(sys.argv[1]); '
            'lib.v3_accel_has_accelerate.restype = ctypes.c_int; '
            'print(lib.v3_accel_has_accelerate())',
            str(binary),
        ],
        text=True,
    ).strip()
    return out == '1'


@functools.lru_cache(maxsize=1)
def _compiler_version() -> str:
    try:
        out = subprocess.check_output(['c++', '--version'], text=True, stderr=subprocess.STDOUT)
        return out.splitlines()[0].strip() if out.splitlines() else 'unknown'
    except (OSError, subprocess.SubprocessError):
        return 'unknown'


def _build_unlocked(target: Path) -> dict:
    binary = target / BINARY_NAME
    receipt_path = target / 'build.json'
    if receipt_path.exists():
        raise FileExistsError(f'{receipt_path} already exists; use a fresh target directory')
    if platform.system() == 'Darwin':
        flags = [
            '-dynamiclib',
            '-install_name', f'@rpath/{BINARY_NAME}',
            '-DACCELERATE_NEW_LAPACK',
            '-framework', 'Accelerate',
        ]
    else:
        flags = [
            '-shared',
            '-fPIC',
            f'-Wl,-soname,{BINARY_NAME}',
            '-Wl,--build-id=none',
        ]
    compile_flags = ['-O3', '-std=c++17', '-DNDEBUG', *flags]
    with tempfile.TemporaryDirectory(dir=target) as stage:
        staged_bin = Path(stage) / BINARY_NAME
        subprocess.run(
            ['c++', *compile_flags, str(CPP_SOURCE), '-o', str(staged_bin)],
            check=True,
        )
        has_accel = _probe_binary_accelerate(staged_bin)
        receipt = {
            'binary': BINARY_NAME,
            'binary_sha256': sha256(staged_bin.read_bytes()).hexdigest(),
            'source_sha256': sha256(CPP_SOURCE.read_bytes()).hexdigest(),
            'has_accelerate': has_accel,
            'compiler_version': _compiler_version(),
            'compile_flags': compile_flags,
            'platform': platform.platform(),
        }
        staged_receipt = Path(stage) / 'build.json'
        staged_receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
        staged_bin.replace(binary)
        staged_receipt.replace(receipt_path)
    return receipt


def build_library(build_dir: Path = DEFAULT_BUILD) -> dict:
    """Compile ``v3_accel.cpp`` atomically into ``build_dir`` with SHA-256 provenance."""
    target = Path(build_dir).resolve()
    with _build_lock(target):
        receipt_path = target / 'build.json'
        binary = target / BINARY_NAME
        src_sha = sha256(CPP_SOURCE.read_bytes()).hexdigest()
        if receipt_path.exists() and binary.exists():
            try:
                receipt = json.loads(receipt_path.read_text())
            except json.JSONDecodeError:
                receipt = {}
            if (receipt.get('source_sha256') == src_sha
                    and receipt.get('binary') == BINARY_NAME
                    and sha256(binary.read_bytes()).hexdigest() == receipt.get('binary_sha256')):
                return receipt
        binary.unlink(missing_ok=True)
        receipt_path.unlink(missing_ok=True)
        return _build_unlocked(target)


def _bind_lib_signatures(lib: ctypes.CDLL) -> None:
    vp = ctypes.c_void_p
    ci = ctypes.c_int
    cd = ctypes.c_double

    lib.v3_accel_has_accelerate.argtypes = []
    lib.v3_accel_has_accelerate.restype = ci

    ext_args = [
        vp, ci,
        vp, vp, vp, vp, vp, vp,
        ci, ci, ci, ci,
        ci, ci, ci, ci,
        ci, vp, cd, vp,
        ci, ci, ci, vp, vp,
        vp,
    ]
    for fn_name in ('v3_extend_f64_to_f64', 'v3_extend_f64_to_f32', 'v3_extend_f32_to_f32'):
        fn = getattr(lib, fn_name)
        fn.argtypes = ext_args
        fn.restype = None

    create_f64_args = [
        ci, ci, ci, ci,
        vp, vp, vp,
        vp, vp, vp,
        vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, cd,
    ]
    lib.v3_engine_create_f64.argtypes = create_f64_args
    lib.v3_engine_create_f64.restype = vp

    lib.v3_engine_destroy_f64.argtypes = [vp]
    lib.v3_engine_destroy_f64.restype = None

    lib.v3_engine_forward_f64.argtypes = [vp, vp, ci, ci, ci, vp]
    lib.v3_engine_forward_f64.restype = None

    lib.v3_engine_cache_stats_f64.argtypes = [vp, vp, vp]
    lib.v3_engine_cache_stats_f64.restype = None

    lib.v3_engine_clear_cache_f64.argtypes = [vp]
    lib.v3_engine_clear_cache_f64.restype = None


def load_library(build_dir: Path = DEFAULT_BUILD) -> tuple[ctypes.CDLL, dict]:
    """Load and SHA-256-verify the compiled ``v3_accel`` shared library (auto-building if needed).

    Cached per resolved build directory in ``_LIB_CACHE``; if reloaded after a cache clear (or via
    a distinct alias to the same resolved binary), refuses any binary SHA-256 that differs from the
    one previously loaded at that path in this process.
    """
    key = _resolve_build_key(build_dir)
    with _LIB_LOCK:
        cached = _LIB_CACHE.get(key)
        if cached is not None:
            return cached
        target = Path(key)
        receipt = build_library(target)
        if receipt.get('binary') != BINARY_NAME:
            raise RuntimeError(f'{target}: invalid binary name in build.json: {receipt.get("binary")!r}')
        if receipt.get('source_sha256') != sha256(CPP_SOURCE.read_bytes()).hexdigest():
            raise RuntimeError(f'{target}: source SHA-256 mismatch in build.json')
        binary = target / BINARY_NAME
        bin_sha = sha256(binary.read_bytes()).hexdigest()
        if bin_sha != receipt['binary_sha256']:
            raise RuntimeError(f'{binary}: binary SHA-256 mismatch against build.json')
        bin_key = str(binary.resolve())
        prev_sha = _LOADED_BINARY_SHA.get(bin_key)
        if prev_sha is not None and prev_sha != bin_sha:
            raise RuntimeError(f'{binary}: refusing to reload changed binary at an already-loaded path')
        lib = ctypes.CDLL(bin_key)
        _bind_lib_signatures(lib)
        _LOADED_BINARY_SHA[bin_key] = bin_sha
        _LIB_CACHE[key] = (lib, receipt)
        return lib, receipt


# ---------------------------------------------------------------------------------------------
# Topology & v3 tokenization (matches encoding_v3 exactly)
# ---------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _topology():
    if enc.size() != V2_WIDTH:
        raise ValueError('encoder-v2 width moved; re-derive encoder v3')
    board = Game.new(list('abcd'), 0).board
    if (len(board.tiles), len(board.vertices), len(board.edges)) != (N_TILES, N_VERTICES, N_EDGES):
        raise ValueError('board topology differs from the encoder layout')
    edges = np.asarray([sorted(e) for e in board.edges], dtype=np.int32)
    eid = {tuple(e): i for i, e in enumerate(edges.tolist())}
    nbr = np.full((N_VERTICES, 3), N_VERTICES, dtype=np.int32)
    nbe = np.full((N_VERTICES, 3), N_EDGES, dtype=np.int32)
    v_adj = np.zeros(N_VERTICES, dtype=np.uint64)
    for v, ns in enumerate(board.neighbors):
        for j, w in enumerate(sorted(ns)):
            nbr[v, j] = w
            nbe[v, j] = eid[tuple(sorted((v, w)))]
            v_adj[v] |= np.uint64(1 << w)
    e_u = np.ascontiguousarray(edges[:, 0], dtype=np.int32)
    e_v = np.ascontiguousarray(edges[:, 1], dtype=np.int32)
    return (
        np.ascontiguousarray(nbr, dtype=np.int32),
        np.ascontiguousarray(nbe, dtype=np.int32),
        e_u,
        e_v,
        np.ascontiguousarray(v_adj, dtype=np.uint64),
    )


@functools.lru_cache(maxsize=1)
def _default_v3_tokens():
    board = Game.new(list('abcd'), 0).board
    tiles = []
    for row, (corners, sides) in zip(v2_tile_index(board), tile_geometry(board)):
        r = list(row)
        for v in corners:
            r.extend(range(XV0 + v * VX, XV0 + (v + 1) * VX))
        for e in sides:
            r.extend(range(XE0 + e * EX, XE0 + (e + 1) * EX))
        tiles.append(r)
    players = [
        list(range(P0 + k * 27, P0 + (k + 1) * 27)) + list(range(XP0 + k * PX, XP0 + (k + 1) * PX))
        for k in range(N_PLAYERS)
    ]
    glob = list(range(G0, V2_WIDTH)) + list(range(XG0, WIDTH))
    return (
        np.ascontiguousarray(tiles, dtype=np.int64),
        np.ascontiguousarray(players, dtype=np.int64),
        np.ascontiguousarray(glob, dtype=np.int64),
    )


def v3_token_index(board=None):
    """(tile [19, 158], player [4, 36], global [61]) int64 gather indices matching ``encoding_v3.token_index``."""
    if board is None:
        return _default_v3_tokens()
    tiles = []
    for row, (corners, sides) in zip(v2_tile_index(board), tile_geometry(board)):
        r = list(row)
        for v in corners:
            r.extend(range(XV0 + v * VX, XV0 + (v + 1) * VX))
        for e in sides:
            r.extend(range(XE0 + e * EX, XE0 + (e + 1) * EX))
        tiles.append(r)
    players = [
        list(range(P0 + k * 27, P0 + (k + 1) * 27)) + list(range(XP0 + k * PX, XP0 + (k + 1) * PX))
        for k in range(N_PLAYERS)
    ]
    glob = list(range(G0, V2_WIDTH)) + list(range(XG0, WIDTH))
    return (
        np.ascontiguousarray(tiles, dtype=np.int64),
        np.ascontiguousarray(players, dtype=np.int64),
        np.ascontiguousarray(glob, dtype=np.int64),
    )


# ---------------------------------------------------------------------------------------------
# Native C++17 extend_v3
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class V3Context:
    """Public, non-board part of one decision (field-compatible with ``encoding_v3.Context``)."""
    played: tuple
    phase: str
    rolled: bool
    played_development: bool
    free_roads: int
    offer: tuple | None
    pending_vertex: int | None
    bought: tuple
    root_own: tuple | None = None
    root_knights: int | None = None


_ZEROS5 = np.zeros(5, dtype=np.float64)


def _ctx_buffers(ctx):
    played = np.ascontiguousarray(ctx.played, dtype=np.float64).reshape(12)
    bought = np.ascontiguousarray(ctx.bought, dtype=np.float64).reshape(5)
    has_root = 1 if ctx.root_own is not None else 0
    root_own = np.ascontiguousarray(ctx.root_own, dtype=np.float64).reshape(5) if has_root else _ZEROS5
    root_knights = float(ctx.root_knights) if ctx.root_knights is not None else 0.0
    if ctx.offer is not None:
        offer_prop, offer_rec, give, want = ctx.offer
        has_offer = 1
        offer_give = np.ascontiguousarray(give, dtype=np.float64).reshape(5)
        offer_want = np.ascontiguousarray(want, dtype=np.float64).reshape(5)
    else:
        has_offer, offer_prop, offer_rec = 0, 0, 0
        offer_give, offer_want = _ZEROS5, _ZEROS5
    phase = ctx.phase
    phase_idx = _PHASE_INDEX.get(phase, -1)
    is_setup = 1 if phase in ('setup_settlement', 'setup_road') else 0
    is_setup_road = 1 if phase == 'setup_road' else 0
    is_setup_settlement = 1 if phase == 'setup_settlement' else 0
    pending_vertex = -1 if ctx.pending_vertex is None else int(ctx.pending_vertex)
    return (
        played, phase_idx, is_setup, is_setup_road, is_setup_settlement,
        pending_vertex, int(bool(ctx.rolled)), int(bool(ctx.played_development)),
        int(ctx.free_roads), has_root, root_own, root_knights, bought,
        has_offer, int(offer_prop), int(offer_rec), offer_give, offer_want,
    )


def extend_v3(rows, ctx, *, dtype: str = 'float32', build_dir: Path = DEFAULT_BUILD) -> np.ndarray:
    """Extend ``[n, 1324]`` encoder-v2 rows to ``[n, 1797]`` encoder-v3 rows in native C++17.

    Supports ``dtype='float32'`` (direct output without an intermediate float64 [n, 1797] copy)
    and ``dtype='float64'`` (0.0-ULP parity with ``encoding_v3.extend``).
    """
    dtype_name = resolve_dtype_name(dtype)
    out_dt = np.float32 if dtype_name == 'float32' else np.float64
    if isinstance(rows, np.ndarray):
        x = rows
        if x.ndim != 2 or x.shape[1] != V2_WIDTH:
            raise ValueError('extend_v3 takes [n, 1324] encoder-v2 rows')
        n = x.shape[0]
        if n == 0:
            return np.empty((0, WIDTH), dtype=out_dt)
        if x.dtype == np.float32 and dtype_name == 'float32':
            x_in = np.ascontiguousarray(x, dtype=np.float32)
            fn_name = 'v3_extend_f32_to_f32'
        else:
            x_in = np.ascontiguousarray(x, dtype=np.float64)
            fn_name = 'v3_extend_f64_to_f32' if dtype_name == 'float32' else 'v3_extend_f64_to_f64'
    else:
        x_in = np.ascontiguousarray(rows, dtype=np.float64)
        if x_in.ndim != 2 or x_in.shape[1] != V2_WIDTH:
            raise ValueError('extend_v3 takes [n, 1324] encoder-v2 rows')
        n = x_in.shape[0]
        if n == 0:
            return np.empty((0, WIDTH), dtype=out_dt)
        fn_name = 'v3_extend_f64_to_f32' if dtype_name == 'float32' else 'v3_extend_f64_to_f64'

    lib, _ = load_library(build_dir)
    nbr, nbe, e_u, e_v, v_adj = _topology()
    (
        played, phase_idx, is_setup, is_setup_road, is_setup_settlement,
        pending_vertex, rolled, played_dev, free_roads, has_root, root_own,
        root_knights, bought, has_offer, offer_prop, offer_rec, offer_give, offer_want,
    ) = _ctx_buffers(ctx)

    out = np.empty((n, WIDTH), dtype=out_dt)
    getattr(lib, fn_name)(
        x_in.ctypes.data, n,
        nbr.ctypes.data, nbe.ctypes.data, e_u.ctypes.data, e_v.ctypes.data,
        v_adj.ctypes.data, played.ctypes.data,
        phase_idx, is_setup, is_setup_road, is_setup_settlement,
        pending_vertex, rolled, played_dev, free_roads,
        has_root, root_own.ctypes.data, root_knights, bought.ctypes.data,
        has_offer, offer_prop, offer_rec, offer_give.ctypes.data, offer_want.ctypes.data,
        out.ctypes.data,
    )
    return out


# ---------------------------------------------------------------------------------------------
# Native C++17 / Apple Accelerate float64 TilesV3AccelNet
# ---------------------------------------------------------------------------------------------

class TilesV3AccelNet:
    """Native C++17 / Apple Accelerate float64 forward pass for encoder-v3 tiles transformers."""

    ENCODER = 'v3'

    def __init__(
        self,
        *,
        w: dict[str, np.ndarray],
        mean: np.ndarray,
        sd: np.ndarray,
        tokens: tuple[np.ndarray, np.ndarray, np.ndarray],
        embed: np.ndarray,
        dtype: str = 'float64',
        meta: dict | None = None,
        static_tile_cache: bool = True,
        build_dir: Path = DEFAULT_BUILD,
    ):
        self.dtype_name = resolve_dtype_name(dtype)
        if self.dtype_name != 'float64':
            raise ValueError(f'TilesV3AccelNet serves float64 only, got {self.dtype_name!r}')
        self.dtype = np.float64
        self.meta = {'encoder': 'v3', **(meta or {})}
        self.static_tile_cache = bool(static_tile_cache)
        self._lib, self._build_receipt = load_library(build_dir)
        self.has_accelerate = bool(self._lib.v3_accel_has_accelerate())
        self._lock = threading.Lock()
        self._handle = None
        self.parity_max_abs_diff = 0.0

        tidx, pidx, gidx = (np.ascontiguousarray(t, dtype=np.int32) for t in tokens)
        if tidx.shape[0] != N_TILES or pidx.shape[0] != N_PLAYERS or gidx.ndim != 1:
            raise ValueError('tokens must have shapes (19, tile_w), (4, player_w), (global_w,)')
        self.tidx, self.pidx, self.gidx = tidx, pidx, gidx
        self.width = int(len(mean))
        self.tile_w = int(tidx.shape[1])
        self.player_w = int(pidx.shape[1])
        self.global_w = int(gidx.shape[0])

        c = lambda a: np.ascontiguousarray(a, dtype=np.float64)
        ct = lambda a: np.ascontiguousarray(np.asarray(a, dtype=np.float64).T)

        mean_c = c(mean)
        sd_c = c(sd)
        embed_c = c(embed)
        tile_wt = ct(w['tile.weight'])
        tile_b = c(w['tile.bias'])
        player_wt = ct(w['player.weight'])
        player_b = c(w['player.bias'])
        glob_wt = ct(w['glob.weight'])
        glob_b = c(w['glob.bias'])
        norm_w = c(w['norm.weight'])
        norm_b = c(w['norm.bias'])
        head_w = c(w['head.weight']).reshape(D)
        head_b = float(np.asarray(w['head.bias'], dtype=np.float64).reshape(()))

        keep = [
            tidx, pidx, gidx, mean_c, sd_c, embed_c,
            tile_wt, tile_b, player_wt, player_b, glob_wt, glob_b,
            norm_w, norm_b, head_w,
        ]
        ptr_arr = ctypes.c_void_p * LAYERS
        l_ptrs = {name: ptr_arr() for name in (
            'ln1_w', 'ln1_b', 'qkv_wt', 'qkv_b', 'out_wt', 'out_b',
            'ln2_w', 'ln2_b', 'f1_wt', 'f1_b', 'f2_wt', 'f2_b',
        )}
        for i in range(LAYERS):
            p = f'encoder.layers.{i}'
            items = {
                'ln1_w': c(w[f'{p}.norm1.weight']),
                'ln1_b': c(w[f'{p}.norm1.bias']),
                'qkv_wt': ct(w[f'{p}.self_attn.in_proj_weight']),
                'qkv_b': c(w[f'{p}.self_attn.in_proj_bias']),
                'out_wt': ct(w[f'{p}.self_attn.out_proj.weight']),
                'out_b': c(w[f'{p}.self_attn.out_proj.bias']),
                'ln2_w': c(w[f'{p}.norm2.weight']),
                'ln2_b': c(w[f'{p}.norm2.bias']),
                'f1_wt': ct(w[f'{p}.linear1.weight']),
                'f1_b': c(w[f'{p}.linear1.bias']),
                'f2_wt': ct(w[f'{p}.linear2.weight']),
                'f2_b': c(w[f'{p}.linear2.bias']),
            }
            for k, arr in items.items():
                keep.append(arr)
                l_ptrs[k][i] = arr.ctypes.data

        handle = self._lib.v3_engine_create_f64(
            self.width, self.tile_w, self.player_w, self.global_w,
            tidx.ctypes.data, pidx.ctypes.data, gidx.ctypes.data,
            mean_c.ctypes.data, sd_c.ctypes.data, embed_c.ctypes.data,
            tile_wt.ctypes.data, tile_b.ctypes.data,
            player_wt.ctypes.data, player_b.ctypes.data,
            glob_wt.ctypes.data, glob_b.ctypes.data,
            l_ptrs['ln1_w'], l_ptrs['ln1_b'], l_ptrs['qkv_wt'], l_ptrs['qkv_b'],
            l_ptrs['out_wt'], l_ptrs['out_b'], l_ptrs['ln2_w'], l_ptrs['ln2_b'],
            l_ptrs['f1_wt'], l_ptrs['f1_b'], l_ptrs['f2_wt'], l_ptrs['f2_b'],
            norm_w.ctypes.data, norm_b.ctypes.data, head_w.ctypes.data, ctypes.c_double(head_b),
        )
        if not handle:
            raise RuntimeError('failed to construct native TilesV3EngineF64')
        self._handle = handle

    def __del__(self):
        handle = getattr(self, '_handle', None)
        if handle:
            self._handle = None
            try:
                self._lib.v3_engine_destroy_f64(handle)
            except Exception:
                pass

    def __deepcopy__(self, memo):
        return self

    @classmethod
    def from_arrays(
        cls,
        w: dict[str, np.ndarray],
        mean: np.ndarray,
        sd: np.ndarray,
        *,
        tokens=None,
        embed=None,
        dtype: str = 'float64',
        meta: dict | None = None,
        static_tile_cache: bool = True,
        build_dir: Path = DEFAULT_BUILD,
    ) -> 'TilesV3AccelNet':
        toks = v3_token_index() if tokens is None else tokens
        if embed is None:
            types = np.asarray([0] * N_TILES + [1] * N_PLAYERS + [2])
            # Cast weights to float64 before adding so float32 inputs match NumPy float64 exactly.
            embed = np.asarray(w['pos'], dtype=np.float64) + np.asarray(w['kind'], dtype=np.float64)[types]
        return cls(
            w=w, mean=mean, sd=sd, tokens=toks, embed=embed,
            dtype=dtype, meta=meta, static_tile_cache=static_tile_cache,
            build_dir=build_dir,
        )

    @classmethod
    def from_tiles_net(
        cls,
        net,
        *,
        static_tile_cache: bool = True,
        build_dir: Path = DEFAULT_BUILD,
    ) -> 'TilesV3AccelNet':
        """Build a native float64 ``TilesV3AccelNet`` from an already-loaded float64 ``TilesValueNetV3``."""
        if getattr(net, 'meta', {}).get('encoder') != 'v3':
            raise ValueError('from_tiles_net requires an encoder-v3 TilesValueNetV3')
        if getattr(net, 'dtype_name', None) != 'float64':
            raise ValueError('from_tiles_net requires a float64 TilesValueNetV3')
        return cls(
            w=net.w,
            mean=net.mean,
            sd=net.sd,
            tokens=(net.tidx, net.pidx, net.gidx),
            embed=net.embed,
            dtype='float64',
            meta=dict(net.meta),
            static_tile_cache=static_tile_cache,
            build_dir=build_dir,
        )

    @classmethod
    def from_npz(
        cls,
        stem: str | Path,
        *,
        expected_sha256: str | None = None,
        static_tile_cache: bool = True,
        build_dir: Path = DEFAULT_BUILD,
    ) -> 'TilesV3AccelNet':
        """Load, SHA-256-verify, and parity-check an exported encoder-v3 ``.npz`` + ``.meta.json`` in float64."""
        stem_str = str(Path(stem).resolve())
        meta_raw = Path(f'{stem_str}.meta.json').read_bytes()
        meta = json.loads(meta_raw.decode('utf-8'))
        if meta.get('encoder') != 'v3':
            raise ValueError(f'{stem_str}: not an encoder-v3 tiles export')
        raw = Path(f'{stem_str}.npz').read_bytes()
        actual_sha = sha256(raw).hexdigest()
        if actual_sha != meta.get('npz_sha256'):
            raise ValueError(f'{stem_str}: npz SHA-256 mismatch against meta.json')
        if expected_sha256 is not None and actual_sha != expected_sha256:
            raise ValueError(f'{stem_str}: npz SHA-256 {actual_sha} != expected {expected_sha256}')

        with np.load(io.BytesIO(raw)) as data:
            w = {k[2:]: data[k].astype(np.float64) for k in data.files if k.startswith('w:')}
            mean, sd = data['mean'].astype(np.float64), data['sd'].astype(np.float64)
            tidx, pidx, gidx = v3_token_index()
            for name, mine in (('tidx', tidx), ('pidx', pidx), ('gidx', gidx)):
                if not np.array_equal(mine, data[name]):
                    raise ValueError(f'{name}: token index differs from trained export')
            types = np.asarray([0] * N_TILES + [1] * N_PLAYERS + [2])
            if not np.array_equal(types, data['types']):
                raise ValueError('token types differ from trained export')
            embed = w['pos'] + w['kind'][types]
            engine = cls(
                w=w, mean=mean, sd=sd, tokens=(tidx, pidx, gidx), embed=embed,
                dtype='float64', meta=meta, static_tile_cache=static_tile_cache,
                build_dir=build_dir,
            )
            got = engine.logits(data['parity_x'])
            diff = float(np.max(np.abs(got - data['parity_logit'])))
        if not diff < PARITY_ATOL:
            raise ValueError(f'native v3 forward disagrees with exported torch logits ({diff:.3g})')
        engine.parity_max_abs_diff = diff
        engine.clear_cache()
        return engine

    def _run(self, rows, standardize: bool, use_static_cache: bool | None = None) -> np.ndarray:
        arr = np.ascontiguousarray(rows, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.width:
            raise ValueError(f'expected shape (B, {self.width}), got {arr.shape}')
        n = arr.shape[0]
        out = np.empty(n, dtype=np.float64)
        if n > 0:
            sc = self.static_tile_cache if use_static_cache is None else bool(use_static_cache)
            with self._lock:
                self._lib.v3_engine_forward_f64(
                    self._handle, arr.ctypes.data, n, int(standardize), int(sc), out.ctypes.data
                )
        return out

    def logits(self, rows, *, use_static_cache: bool | None = None) -> np.ndarray:
        return self._run(rows, standardize=True, use_static_cache=use_static_cache)

    def forward_standardized(self, x, *, use_static_cache: bool | None = None) -> np.ndarray:
        return self._run(x, standardize=False, use_static_cache=use_static_cache)

    def cache_stats(self) -> dict[str, int]:
        hits, misses = ctypes.c_uint64(0), ctypes.c_uint64(0)
        with self._lock:
            self._lib.v3_engine_cache_stats_f64(self._handle, ctypes.byref(hits), ctypes.byref(misses))
        return {'board_cache_hits': int(hits.value), 'board_cache_misses': int(misses.value)}

    def clear_cache(self) -> None:
        with self._lock:
            self._lib.v3_engine_clear_cache_f64(self._handle)

    @property
    def backend_label(self) -> str:
        prefix = 'accelerate' if self.has_accelerate else 'portable'
        return f'{prefix}-f64'


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Build and verify the native v3_accel shared library.')
    parser.add_argument('--build-dir', type=Path, default=DEFAULT_BUILD)
    args = parser.parse_args(argv)
    receipt = build_library(args.build_dir)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
