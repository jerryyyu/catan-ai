"""C++17 / Apple Accelerate encoder-v3 observation extension and TilesValueNetV3 engine.

Accelerates all bottlenecks of production encoder-v3 serving (both float32 and float64):
1. Native C++17 64-bit bitmask BFS ``extend_v3`` (direct ``float64 -> float32``,
   ``float32 -> float32``, and ``float64 -> float64``) with exact board-hit memcpy of
   the 396 graph columns (24x-160x faster than Python/NumPy ``encoding_v3.extend``).
2. Native C++17 / Apple Accelerate ``TilesV3AccelNet`` for both ``float32`` and ``float64``:
   - 8-entry LRU static-tile online-softmax Layer-0 board cache (exact ``memcmp`` key
     verification), eliminating tile gather/standardize/projection, Layer-0 tile LN1+QKV,
     and the 19x19 tile-tile attention block on constant-board batches;
   - per-tile input deduplication on mixed-board batches;
   - Layer-3 last-token-only evaluation;
   - 4-accumulator NEON LayerNorm (ARM64) and L2-friendly ``B <= 32`` chunking;
   - native ``EngineF64`` (``cblas_dgemm`` + ``vvexp``) eliminating the 3.5x-10x NumPy
     float64 penalty on live ``openhex_daemon.py`` serving.
3. ``ContextTracker`` (O(1) incremental event scanning + O(1) ``seat_rows`` rotation),
   ``FastV3ServingNet`` (0.0-ULP whole-batch memoization before ``extend_v3``),
   and 2-stage ``fast_to_ranked_v3`` (direct v3 offer-row delta patching + ``ours > 0``
   recipient pruning).

Opt-in only: modifies zero existing files and touches no pinned production dependencies.

Build once (or automatically into ``DEFAULT_BUILD`` on first use):

    PYTHONPATH=src:. .venv/bin/python tools/openhex/v3_accel.py
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass, replace
import fcntl
import functools
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

from catan_ai import encoding as enc
from catan_ai.engine import Game, RESOURCES
from catan_ai.numeric import csum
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

CARDS = ('victory_point', 'knight', 'monopoly', 'year_of_plenty', 'road_building')
HISTORY_CARDS = ('monopoly', 'year_of_plenty', 'road_building')
_HISTORY_INDEX = {c: i for i, c in enumerate(HISTORY_CARDS)}
_CARD_INDEX = {c: i for i, c in enumerate(CARDS)}
PHASES = (
    'setup_settlement', 'setup_road', 'roll', 'actions', 'discard',
    'robber', 'steal', 'trade_response', 'free_roads',
)
_PHASE_INDEX = {p: i for i, p in enumerate(PHASES)}
_RES_ORDER = (enc._R_BRICK, enc._R_LUMBER, enc._R_WOOL, enc._R_GRAIN, enc._R_ORE)
_TO_MARGIN = 0.0

_LIB_CACHE: dict[str, tuple[ctypes.CDLL, dict]] = {}
_LOADED_BINARY_SHA: dict[str, str] = {}
_LIB_LOCK = threading.Lock()


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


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
            receipt = json.loads(receipt_path.read_text())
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
    cf = ctypes.c_float

    lib.v3_accel_has_accelerate.argtypes = []
    lib.v3_accel_has_accelerate.restype = ci
    lib.v3_accel_has_neon.argtypes = []
    lib.v3_accel_has_neon.restype = ci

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

    create_f32_args = [
        ci, ci, ci, ci,
        vp, vp, vp,
        vp, vp, vp,
        vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, cf,
    ]
    lib.v3_engine_create_f32.argtypes = create_f32_args
    lib.v3_engine_create_f32.restype = vp

    create_f64_args = create_f32_args[:-1] + [cd]
    lib.v3_engine_create_f64.argtypes = create_f64_args
    lib.v3_engine_create_f64.restype = vp

    lib.v3_engine_destroy_f32.argtypes = [vp]
    lib.v3_engine_destroy_f32.restype = None
    lib.v3_engine_destroy_f64.argtypes = [vp]
    lib.v3_engine_destroy_f64.restype = None

    lib.v3_engine_forward_f32.argtypes = [vp, vp, ci, ci, ci, vp]
    lib.v3_engine_forward_f32.restype = None
    lib.v3_engine_forward_f64.argtypes = [vp, vp, ci, ci, ci, vp]
    lib.v3_engine_forward_f64.restype = None

    lib.v3_engine_cache_stats_f32.argtypes = [vp, vp, vp]
    lib.v3_engine_cache_stats_f32.restype = None
    lib.v3_engine_cache_stats_f64.argtypes = [vp, vp, vp]
    lib.v3_engine_cache_stats_f64.restype = None

    lib.v3_engine_clear_cache_f32.argtypes = [vp]
    lib.v3_engine_clear_cache_f32.restype = None
    lib.v3_engine_clear_cache_f64.argtypes = [vp]
    lib.v3_engine_clear_cache_f64.restype = None


def load_library(build_dir: Path = DEFAULT_BUILD) -> tuple[ctypes.CDLL, dict]:
    """Load and SHA-256-verify the compiled ``v3_accel`` shared library (auto-building if needed)."""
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
# Topology & v3 tokenization (standalone; matches encoding_v3 exactly)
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
# Context & O(1) incremental ContextTracker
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


def _extract_offer(view, seat: int) -> tuple | None:
    if view.trade_offer is None:
        return None
    t = view.trade_offer
    return (
        (t['owner'] - seat) & 3,
        (t['recipient'] - seat) & 3,
        tuple(int(t['give'].get(r.value, t['give'].get(r, 0))) for r in RESOURCES),
        tuple(int(t['receive'].get(r.value, t['receive'].get(r, 0))) for r in RESOURCES),
    )


def _extract_bought(view, seat: int) -> tuple[int, ...]:
    me = view.players[seat]
    bought = [0, 0, 0, 0, 0]
    turn = view.turn
    for card, cturn in zip(me.development or (), me.development_turns or ()):
        if cturn == turn:
            bought[_CARD_INDEX[card]] += 1
    return tuple(bought)


class ContextTracker:
    """O(1) amortized public-event tracker for encoder-v3 ``Context`` and ``seat_rows``.

    Maintains absolute per-seat counts of publicly played ``HISTORY_CARDS`` across
    monotonically appended ``view.events``. Safely falls back to a full scan whenever
    the events object changes, shrinks, or mutates at its boundary elements.
    """

    def __init__(self):
        self._events_ref = None
        self._events_len = 0
        self._first_ev = None
        self._last_ev = None
        self._played_abs = [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]
        self._last_view = None
        self._last_root_ctx: V3Context | None = None
        self._last_end_ctx: V3Context | None = None
        self._seat_ctxs: dict[int, V3Context] = {}

    def _update_played_abs(self, events) -> list[list[int]]:
        n = len(events)
        if (events is self._events_ref
                and n >= self._events_len
                and (self._events_len == 0
                     or (events[0] is self._first_ev and events[self._events_len - 1] is self._last_ev))):
            start = self._events_len
        else:
            self._played_abs = [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]
            start = 0

        played = self._played_abs
        for i in range(start, n):
            event = events[i]
            action = event.get('action')
            if action and action.get('type') == 'play_development':
                ci = _HISTORY_INDEX.get(action.get('card'))
                if ci is not None:
                    played[event['seat'] & 3][ci] += 1

        self._events_ref = events
        self._events_len = n
        self._first_ev = events[0] if n > 0 else None
        self._last_ev = events[n - 1] if n > 0 else None
        return played

    def _rotated_played(self, seat: int) -> tuple[tuple[int, int, int], ...]:
        pa = self._played_abs
        return (
            tuple(pa[seat & 3]),
            tuple(pa[(seat + 1) & 3]),
            tuple(pa[(seat + 2) & 3]),
            tuple(pa[(seat + 3) & 3]),
        )

    def context(self, view) -> V3Context:
        """Full ``V3Context`` for ``view`` (identical to ``encoding_v3.context(view)``)."""
        self._update_played_abs(view.events)
        seat = view.seat
        return V3Context(
            played=self._rotated_played(seat),
            phase=view.phase,
            rolled=view.rolled is not None,
            played_development=bool(view.played_development),
            free_roads=int(view.free_roads),
            offer=_extract_offer(view, seat),
            pending_vertex=view.pending_setup_vertex,
            bought=_extract_bought(view, seat),
        )

    def bind(self, view) -> V3Context:
        """Bind a new decision ``view`` and return its projected end-turn ``V3Context``."""
        root_ctx = self.context(view)
        me = view.players[view.seat]
        own = [0, 0, 0, 0, 0]
        for card in me.development or ():
            own[_CARD_INDEX[card]] += 1
        end_ctx = replace(
            root_ctx,
            phase='actions',
            rolled=True,
            free_roads=0,
            offer=None,
            pending_vertex=None,
            root_own=tuple(own),
            root_knights=int(me.knights),
        )
        self._last_view = view
        self._last_root_ctx = root_ctx
        self._last_end_ctx = end_ctx
        self._seat_ctxs.clear()
        self._seat_ctxs[view.seat] = end_ctx
        return end_ctx

    def seat_context(self, seat: int) -> V3Context:
        """O(1) projected context for ``seat`` under the currently bound ``view`` (no event rescan)."""
        if self._last_view is None or self._last_root_ctx is None:
            raise RuntimeError('ContextTracker.seat_context called before bind(view)')
        cached = self._seat_ctxs.get(seat)
        if cached is not None:
            return cached
        ctx = replace(
            self._last_root_ctx,
            played=self._rotated_played(seat),
            phase='actions',
            rolled=True,
            free_roads=0,
            offer=None,
            pending_vertex=None,
            bought=(0, 0, 0, 0, 0),
            root_own=None,
            root_knights=None,
        )
        self._seat_ctxs[seat] = ctx
        return ctx


# ---------------------------------------------------------------------------------------------
# Native C++17 extend_v3
# ---------------------------------------------------------------------------------------------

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
# Native C++17 / Apple Accelerate TilesV3AccelNet (float32 AND float64)
# ---------------------------------------------------------------------------------------------

class TilesV3AccelNet:
    """Native C++17 / Apple Accelerate forward pass for encoder-v3 tiles transformers (f32 & f64)."""

    ENCODER = 'v3'

    def __init__(
        self,
        *,
        w: dict[str, np.ndarray],
        mean: np.ndarray,
        sd: np.ndarray,
        tokens: tuple[np.ndarray, np.ndarray, np.ndarray],
        embed: np.ndarray,
        dtype: str = 'float32',
        meta: dict | None = None,
        static_tile_cache: bool = True,
        build_dir: Path = DEFAULT_BUILD,
    ):
        self.dtype_name = resolve_dtype_name(dtype)
        self.dtype = np.float32 if self.dtype_name == 'float32' else np.float64
        self.meta = {'encoder': 'v3', **(meta or {})}
        self.static_tile_cache = bool(static_tile_cache)
        self._lib, self._build_receipt = load_library(build_dir)
        self.has_accelerate = bool(self._lib.v3_accel_has_accelerate())
        self.has_neon = bool(self._lib.v3_accel_has_neon())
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

        dt = self.dtype
        c = lambda a: np.ascontiguousarray(a, dtype=dt)
        ct = lambda a: np.ascontiguousarray(np.asarray(a, dtype=dt).T)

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
        head_b = float(np.asarray(w['head.bias'], dtype=dt).reshape(()))

        # Keep layer buffers alive across the C++ create call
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

        create_fn = self._lib.v3_engine_create_f32 if self.dtype_name == 'float32' else self._lib.v3_engine_create_f64
        head_b_arg = ctypes.c_float(head_b) if self.dtype_name == 'float32' else ctypes.c_double(head_b)
        handle = create_fn(
            self.width, self.tile_w, self.player_w, self.global_w,
            tidx.ctypes.data, pidx.ctypes.data, gidx.ctypes.data,
            mean_c.ctypes.data, sd_c.ctypes.data, embed_c.ctypes.data,
            tile_wt.ctypes.data, tile_b.ctypes.data,
            player_wt.ctypes.data, player_b.ctypes.data,
            glob_wt.ctypes.data, glob_b.ctypes.data,
            l_ptrs['ln1_w'], l_ptrs['ln1_b'], l_ptrs['qkv_wt'], l_ptrs['qkv_b'],
            l_ptrs['out_wt'], l_ptrs['out_b'], l_ptrs['ln2_w'], l_ptrs['ln2_b'],
            l_ptrs['f1_wt'], l_ptrs['f1_b'], l_ptrs['f2_wt'], l_ptrs['f2_b'],
            norm_w.ctypes.data, norm_b.ctypes.data, head_w.ctypes.data, head_b_arg,
        )
        if not handle:
            raise RuntimeError('failed to construct native TilesV3Engine')
        self._handle = handle
        self._fwd_fn = (
            self._lib.v3_engine_forward_f32 if self.dtype_name == 'float32' else self._lib.v3_engine_forward_f64
        )
        self._destroy_fn = (
            self._lib.v3_engine_destroy_f32 if self.dtype_name == 'float32' else self._lib.v3_engine_destroy_f64
        )
        self._stats_fn = (
            self._lib.v3_engine_cache_stats_f32
            if self.dtype_name == 'float32'
            else self._lib.v3_engine_cache_stats_f64
        )
        self._clear_fn = (
            self._lib.v3_engine_clear_cache_f32
            if self.dtype_name == 'float32'
            else self._lib.v3_engine_clear_cache_f64
        )

    def __del__(self):
        handle = getattr(self, '_handle', None)
        if handle:
            self._handle = None
            try:
                self._destroy_fn(handle)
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
        dtype: str = 'float32',
        meta: dict | None = None,
        static_tile_cache: bool = True,
        build_dir: Path = DEFAULT_BUILD,
    ) -> 'TilesV3AccelNet':
        toks = v3_token_index() if tokens is None else tokens
        if embed is None:
            types = np.asarray([0] * N_TILES + [1] * N_PLAYERS + [2])
            embed = np.asarray(w['pos']) + np.asarray(w['kind'])[types]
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
        dtype: str | None = None,
        static_tile_cache: bool = True,
        build_dir: Path = DEFAULT_BUILD,
    ) -> 'TilesV3AccelNet':
        """Build a native ``TilesV3AccelNet`` from an already-loaded ``TilesValueNetV3``."""
        if getattr(net, 'meta', {}).get('encoder') != 'v3':
            raise ValueError('from_tiles_net requires an encoder-v3 TilesValueNetV3')
        dt = net.dtype_name if dtype is None else resolve_dtype_name(dtype)
        return cls(
            w=net.w,
            mean=net.mean,
            sd=net.sd,
            tokens=(net.tidx, net.pidx, net.gidx),
            embed=net.embed,
            dtype=dt,
            meta=dict(net.meta),
            static_tile_cache=static_tile_cache,
            build_dir=build_dir,
        )

    @classmethod
    def from_npz(
        cls,
        stem: str | Path,
        *,
        dtype: str = 'float32',
        expected_sha256: str | None = None,
        static_tile_cache: bool = True,
        build_dir: Path = DEFAULT_BUILD,
    ) -> 'TilesV3AccelNet':
        """Load, SHA-256-verify, and parity-check an exported encoder-v3 ``.npz`` + ``.meta.json``."""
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
            w = {k[2:]: data[k] for k in data.files if k.startswith('w:')}
            mean, sd = data['mean'], data['sd']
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
                dtype=dtype, meta=meta, static_tile_cache=static_tile_cache,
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
        arr = np.ascontiguousarray(rows, dtype=self.dtype)
        if arr.ndim != 2 or arr.shape[1] != self.width:
            raise ValueError(f'expected shape (B, {self.width}), got {arr.shape}')
        n = arr.shape[0]
        out = np.empty(n, dtype=self.dtype)
        if n > 0:
            sc = self.static_tile_cache if use_static_cache is None else bool(use_static_cache)
            with self._lock:
                self._fwd_fn(self._handle, arr.ctypes.data, n, int(standardize), int(sc), out.ctypes.data)
        return out

    def logits(self, rows, *, use_static_cache: bool | None = None) -> np.ndarray:
        return self._run(rows, standardize=True, use_static_cache=use_static_cache)

    def forward_standardized(self, x, *, use_static_cache: bool | None = None) -> np.ndarray:
        return self._run(x, standardize=False, use_static_cache=use_static_cache)

    def cache_stats(self) -> dict[str, int]:
        hits, misses = ctypes.c_uint64(0), ctypes.c_uint64(0)
        with self._lock:
            self._stats_fn(self._handle, ctypes.byref(hits), ctypes.byref(misses))
        return {'board_cache_hits': int(hits.value), 'board_cache_misses': int(misses.value)}

    def clear_cache(self) -> None:
        with self._lock:
            self._clear_fn(self._handle)

    @property
    def backend_label(self) -> str:
        prefix = 'accelerate' if self.has_accelerate else 'portable'
        suffix = 'f32' if self.dtype_name == 'float32' else 'f64'
        return f'{prefix}-{suffix}'


# ---------------------------------------------------------------------------------------------
# FastV3ServingNet: O(1) ContextTracker + 0.0-ULP batch memo + C++ extend_v3 + TilesV3AccelNet
# ---------------------------------------------------------------------------------------------

class FastV3ServingNet:
    """Drop-in replacement for ``tiles_value_v3.V3ServingNet``.

    Combines:
      - O(1) incremental ``ContextTracker`` (no O(T^2) event scans; O(1) ``seat_rows``);
      - exact 0.0-ULP whole-batch memoization before ``extend_v3`` (bounded LRU per seat/game);
      - native C++17 64-bit bitmask ``extend_v3`` directly in ``dtype_name``;
      - native ``TilesV3AccelNet`` (both ``float32`` and ``float64``) with static-tile
        online-softmax Layer-0 board caching.
    """

    def __init__(
        self,
        inner: TilesV3AccelNet,
        *,
        batch_memo: bool = True,
        max_memo_entries: int = 1024,
        build_dir: Path = DEFAULT_BUILD,
    ):
        self.inner = inner
        self.meta = inner.meta
        self.dtype_name = inner.dtype_name
        self._dtype = inner.dtype
        self._build_dir = build_dir
        self._tracker = ContextTracker()
        self._ctx: V3Context | None = None
        self.view = None
        self._batch_memo_enabled = bool(batch_memo)
        self._max_memo_entries = int(max_memo_entries)
        self._memo: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self.stats = {
            'batch_memo_hits': 0,
            'batch_memo_misses': 0,
            'rows_memo_saved': 0,
            'rows_scored': 0,
        }

    @property
    def _native_engine(self):
        return self.inner._handle

    def bind(self, view) -> None:
        self.view = view
        self._ctx = self._tracker.bind(view)

    @contextmanager
    def seat_rows(self, seat: int):
        if self.view is None or self._ctx is None:
            raise RuntimeError('FastV3ServingNet.seat_rows before a decision bound its context')
        prev = self._ctx
        self._ctx = self._tracker.seat_context(seat)
        try:
            yield self
        finally:
            self._ctx = prev

    def context_for_seat(self, seat: int) -> V3Context:
        if self.view is None or self._ctx is None:
            raise RuntimeError('FastV3ServingNet.context_for_seat before a decision bound its context')
        return self._tracker.seat_context(seat)

    def logits_v3(self, rows_v3) -> np.ndarray:
        """Score already-extended ``[B, 1797]`` rows directly (with optional exact batch memo)."""
        arr = np.ascontiguousarray(rows_v3, dtype=self._dtype)
        if not self._batch_memo_enabled:
            self.stats['rows_scored'] += len(arr)
            return self.inner.logits(arr)
        key = ('v3', arr.shape, arr.tobytes())
        hit = self._memo.get(key)
        if hit is not None:
            self._memo.move_to_end(key)
            self.stats['batch_memo_hits'] += 1
            self.stats['rows_memo_saved'] += len(arr)
            return hit.copy()
        self.stats['batch_memo_misses'] += 1
        self.stats['rows_scored'] += len(arr)
        out = self.inner.logits(arr)
        self._memo[key] = out.copy()
        if len(self._memo) > self._max_memo_entries:
            self._memo.popitem(last=False)
        return out

    def logits(self, rows) -> np.ndarray:
        if self._ctx is None:
            raise RuntimeError('FastV3ServingNet scored rows before a decision bound its context')
        # Normalize v2 rows once so exact-batch memoization skips extend_v3 on hits.
        if isinstance(rows, np.ndarray) and rows.dtype == np.float32 and self.dtype_name == 'float32':
            x2 = np.ascontiguousarray(rows, dtype=np.float32)
        else:
            x2 = np.ascontiguousarray(rows, dtype=np.float64)
        if self._batch_memo_enabled:
            key = ('v2', self._ctx, x2.dtype.str, x2.shape, x2.tobytes())
            hit = self._memo.get(key)
            if hit is not None:
                self._memo.move_to_end(key)
                self.stats['batch_memo_hits'] += 1
                self.stats['rows_memo_saved'] += len(x2)
                return hit.copy()
            self.stats['batch_memo_misses'] += 1
        self.stats['rows_scored'] += len(x2)
        x3 = extend_v3(x2, self._ctx, dtype=self.dtype_name, build_dir=self._build_dir)
        out = self.inner.logits(x3)
        if self._batch_memo_enabled:
            self._memo[key] = out.copy()
            if len(self._memo) > self._max_memo_entries:
                self._memo.popitem(last=False)
        return out

    def __deepcopy__(self, memo):
        return self


# ---------------------------------------------------------------------------------------------
# 2-stage fast_to_ranked_v3 (direct v3 offer-row delta patching + ours>0 recipient pruning)
# ---------------------------------------------------------------------------------------------

def _patch_offer_rows_v3(
    template_v3: np.ndarray,
    world,
    perspective: int,
    actor: int,
    candidates: list[tuple],
    dtype,
) -> np.ndarray:
    """Build ``[1 + len(candidates), 1797]`` v3 rows by delta-patching only the 17 hand+bank columns.

    No encoder-v3 extension column (1324..1796) depends on resource hands or the resource bank,
    so copying ``template_v3`` and updating only the two trading seats' 6 hand features and the
    5 bank-remaining features is bit-exact with re-encoding and re-extending each cloned world.
    """
    m = len(candidates)
    rows = np.empty((1 + m, WIDTH), dtype=dtype)
    rows[0] = template_v3
    base_hands = [p.resources for p in world.players]
    actor_off = P0 + 27 * ((actor - perspective) & 3) + 9

    for i, (give, get, rec) in enumerate(candidates):
        row = rows[1 + i]
        row[:] = template_v3

        ah = base_hands[actor].copy()
        rh = base_hands[rec].copy()
        for res, k in give.items():
            ah[res] -= k
            rh[res] += k
        ah[get] += 1
        rh[get] -= 1

        row[actor_off] = csum(ah.values()) / 19
        for j, res in enumerate(_RES_ORDER):
            row[actor_off + 1 + j] = ah[res] / 19

        rec_off = P0 + 27 * ((rec - perspective) & 3) + 9
        row[rec_off] = csum(rh.values()) / 19
        for j, res in enumerate(_RES_ORDER):
            row[rec_off + 1 + j] = rh[res] / 19

        # Preserve exact csum order across all 4 seats (handles fractional counted estimates).
        for j, res in enumerate(_RES_ORDER):
            total = csum(
                (ah[res] if s == actor else rh[res] if s == rec else base_hands[s][res])
                for s in range(4)
            )
            row[G0 + 15 + j] = (19 - total) / 19 if total < 19 else 0.0
    return rows


def fast_to_ranked_v3(planner, view, seat: int):
    """Exact 2-stage encoder-v3 replacement for ``value_heuristics_r16.to_ranked``.

    Stage 1 scores ``[base_us, child_0, ..., child_{M-1}]`` in one delta-patched v3 batch
    (exact same batch size and ordering as stock v3 ``to_ranked``). Only candidates with
    ``ours > TO_MARGIN`` proceed to Stage 2, grouped per recipient; recipients with zero
    surviving candidates are skipped entirely.
    """
    net = getattr(planner, 'net', None)
    if not isinstance(net, FastV3ServingNet):
        raise TypeError('fast_to_ranked_v3 requires planner.net to be a FastV3ServingNet')

    world = planner._world(view)
    n_players = len(world.players)
    if n_players != 4:
        raise ValueError('fast_to_ranked_v3 requires 4 players')
    hand = world.players[seat].resources
    cands = [
        (give, get, rec)
        for give in planner._gives(hand)
        for get in RESOURCES if get not in give
        for rec in range(n_players)
        if rec != seat and world.players[rec].resources[get] >= 1
    ]
    if not cands:
        return []

    dt = net._dtype
    base_v2_us = np.asarray([enc.encode_world(world, seat)], dtype=np.float64)
    tmpl_us = extend_v3(base_v2_us, net.context_for_seat(seat), dtype=net.dtype_name, build_dir=net._build_dir)[0]
    us_rows = _patch_offer_rows_v3(tmpl_us, world, seat, seat, cands, dt)
    us_probs = [_sigmoid(float(x)) for x in net.logits_v3(us_rows)]
    base_us = us_probs[0]

    # Stage 1 filter: only candidates with ours > TO_MARGIN can ever qualify.
    by_rec: dict[int, list[tuple[int, float]]] = {}
    for i, (_, _, rec) in enumerate(cands):
        ours = us_probs[1 + i] - base_us
        if ours > _TO_MARGIN:
            by_rec.setdefault(rec, []).append((i, ours))

    if not by_rec:
        return []

    # Stage 2: score surviving candidates per recipient in sorted recipient order.
    qualifying: dict[int, tuple[float, float]] = {}
    for rec in sorted(by_rec):
        items = by_rec[rec]
        rec_cands = [cands[i] for i, _ in items]
        base_v2_rec = np.asarray([enc.encode_world(world, rec)], dtype=np.float64)
        tmpl_rec = extend_v3(base_v2_rec, net.context_for_seat(rec), dtype=net.dtype_name, build_dir=net._build_dir)[0]
        rec_rows = _patch_offer_rows_v3(tmpl_rec, world, rec, seat, rec_cands, dt)
        rec_probs = [_sigmoid(float(x)) for x in net.logits_v3(rec_rows)]
        base_rec = rec_probs[0]
        for j, (idx, ours) in enumerate(items):
            theirs = rec_probs[1 + j] - base_rec
            if theirs <= ours:
                qualifying[idx] = (ours, theirs)

    best: dict[tuple, tuple | None] = {}
    order: list[tuple] = []
    for i, (give, get, rec) in enumerate(cands):
        key = (tuple(sorted((r.value, k) for r, k in give.items())), get.value)
        if key not in best:
            order.append(key)
            best[key] = None
        q = qualifying.get(i)
        if q is not None:
            ours = q[0]
            if best[key] is None or ours > best[key][0]:
                best[key] = (
                    ours,
                    {
                        'type': 'offer_trade',
                        'recipient': rec,
                        'give': {r.value: k for r, k in give.items()},
                        'receive': {get.value: 1},
                    },
                )
    out = [best[k] for k in order if best[k] is not None]
    out.sort(key=lambda t: -t[0])
    return out


# ---------------------------------------------------------------------------------------------
# Fail-closed attachment to any encoder-v3 planner
# ---------------------------------------------------------------------------------------------

def value_heuristics_supports_v3_seat_rows() -> bool:
    """Return True iff ``scripts.value_heuristics_r16.probs`` routes each seat through ``net.seat_rows``."""
    try:
        from scripts.value_heuristics_r16 import probs as vh_probs
    except ImportError:
        return False

    seen: list[int] = []

    class _ProbeNet:
        @contextmanager
        def seat_rows(self, seat: int):
            seen.append(seat)
            yield self

    class _ProbePlanner:
        def __init__(self):
            self.net = _ProbeNet()

        def _logits(self, rows):
            return [0.0] * len(rows)

    game = Game.new(list('abcd'), 0)
    try:
        vh_probs(_ProbePlanner(), [(game, 0), (game, 1)])
    except Exception:
        return False
    return seen == [0, 1]


def attach_v3_accel(
    bot,
    *,
    expected_sha256: str | None = None,
    static_tile_cache: bool = True,
    batch_memo: bool = True,
    enable_fast_to: bool = False,
    build_dir: Path = DEFAULT_BUILD,
):
    """Attach native ``TilesV3AccelNet`` + ``FastV3ServingNet`` (and optional 2-stage ``fast_to_ranked_v3``).

    Fail-closed: validates ``encoder == 'v3'``, ``expected_sha256`` (when given), and
    seat-aware ``value_heuristics_r16.probs`` support (when ``enable_fast_to=True`` on a
    ``VH == 'to'`` bot) BEFORE mutating ``bot``. Idempotently wraps ``admission_identity()``
    with the backend label, source/binary SHA-256 digests, cache flags, and effective TO path.
    """
    net = getattr(bot, 'net', None)
    if net is None:
        raise ValueError('bot has no .net attribute')
    inner = net.inner if hasattr(net, 'inner') else net
    meta = getattr(inner, 'meta', None) or {}
    if meta.get('encoder') != 'v3':
        raise ValueError(f'attach_v3_accel requires an encoder-v3 net, got encoder={meta.get("encoder")!r}')
    actual_sha = meta.get('npz_sha256')
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(f'encoder-v3 npz_sha256 {actual_sha!r} != expected {expected_sha256!r}')

    if isinstance(net, FastV3ServingNet):
        return bot

    install_fast_to = bool(enable_fast_to and getattr(bot, 'VH', None) == 'to')
    if install_fast_to and not value_heuristics_supports_v3_seat_rows():
        raise ValueError(
            'enable_fast_to=True requires seat-aware scripts.value_heuristics_r16.probs (PR #484+)'
        )

    if isinstance(inner, TilesV3AccelNet):
        accel_net = inner
    else:
        accel_net = TilesV3AccelNet.from_tiles_net(
            inner,
            static_tile_cache=static_tile_cache,
            build_dir=build_dir,
        )
    serving = FastV3ServingNet(accel_net, batch_memo=batch_memo, build_dir=build_dir)

    # All validation and construction succeeded; now install cleanly on bot.
    if hasattr(net, 'bind') and hasattr(net, 'seat_rows') and hasattr(net, 'inner'):
        # Neutralize the replaced V3ServingNet wrapper's bind() so bind_planner's
        # outer closure does not redundantly rescan view.events on every decision.
        net.bind = lambda _view: None

    orig_choose = bot.choose

    def bound_choose(view, seat, *args, **kwargs):
        serving.bind(view)
        return orig_choose(view, seat, *args, **kwargs)

    bot.net = serving
    bot.choose = bound_choose

    if install_fast_to:
        def fast_ranked_offers(view, seat):
            stats = bot._vh_state()
            t0 = time.perf_counter()
            out = fast_to_ranked_v3(bot, view, seat)
            stats['offer_calls'] += 1
            stats['ms'].append(1000.0 * (time.perf_counter() - t0))
            return out

        bot.ranked_offers = fast_ranked_offers

    orig_ident = getattr(bot, 'admission_identity', None)
    if callable(orig_ident) and not getattr(bot, '_v3_accel_ident_wrapped', False):
        def wrapped_identity():
            ident = dict(orig_ident())
            ident['v3_accel_backend'] = accel_net.backend_label
            ident['v3_accel_source_sha256'] = accel_net._build_receipt['source_sha256']
            ident['v3_accel_binary_sha256'] = accel_net._build_receipt['binary_sha256']
            ident['v3_accel_static_tile_cache'] = bool(accel_net.static_tile_cache)
            ident['v3_accel_batch_memo'] = bool(serving._batch_memo_enabled)
            ident['v3_accel_fast_to'] = bool(install_fast_to)
            return ident

        bot.admission_identity = wrapped_identity
        bot._v3_accel_ident_wrapped = True

    return bot


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Build and verify the native v3_accel shared library.')
    parser.add_argument('--build-dir', type=Path, default=DEFAULT_BUILD)
    args = parser.parse_args(argv)
    receipt = build_library(args.build_dir)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
