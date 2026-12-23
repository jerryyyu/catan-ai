"""C++17 setup-spot delta patcher and exact setup-lookahead accelerator (``FastSetupRollouts``).

Eliminates Python ``list[float]`` construction, ``np.ascontiguousarray`` copies, and
``copy.deepcopy`` in setup lookahead while maintaining bit-for-bit numerical parity with
``catan_ai.encoding.encode_world`` and ``scripts.value_placement``.

Build once (or automatically into ``DEFAULT_BUILD`` on first use):

    PYTHONPATH=src:. .venv/bin/python tools/openhex/fast_encode.py

Opt-in only: modifies zero existing files and touches no pinned production dependencies.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
import fcntl
import functools
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import random
import subprocess
import tempfile

import numpy as np

from catan_ai.encoding import (
    _CARD_INDEX,
    _RES_INDEX,
    CARDS,
    PORTS,
    RESOURCES,
    TERRAIN,
    _pips,
)
from catan_ai.engine import Resource
from catan_ai.numeric import csum

ROOT = Path(__file__).resolve().parents[2]
CPP_SOURCE = Path(__file__).with_suffix('.cpp')
DEFAULT_BUILD = ROOT / 'runs/fast-encode-v1'
_DEFAULT_BUILD_KEY = str(DEFAULT_BUILD.resolve())
BINARY_NAME = 'libfast_encode.dylib' if platform.system() == 'Darwin' else 'libfast_encode.so'

N_TILES = 19
N_VERTS = 54
N_EDGES = 72
N_PLAYERS = 4
N_RES = 5
TOTAL_SIZE = 1324

_R_BRICK, _R_LUMBER, _R_WOOL, _R_GRAIN, _R_ORE = RESOURCES
_PIP_WEIGHTS = {2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 5, 9: 4, 10: 3, 11: 2, 12: 1}


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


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


def _build_unlocked(target: Path) -> dict:
    binary = target / BINARY_NAME
    receipt_path = target / 'build.json'
    if receipt_path.exists():
        raise FileExistsError(f'{receipt_path} already exists; use a fresh target directory')
    if platform.system() == 'Darwin':
        flags = ['-dynamiclib', '-install_name', f'@rpath/{BINARY_NAME}']
    else:
        flags = ['-shared', '-fPIC', f'-Wl,-soname,{BINARY_NAME}', '-Wl,--build-id=none']
    with tempfile.TemporaryDirectory(dir=target) as stage:
        staged_bin = Path(stage) / BINARY_NAME
        subprocess.run(
            ['c++', '-std=c++17', '-O3', *flags, CPP_SOURCE.name, '-o', str(staged_bin)],
            cwd=CPP_SOURCE.parent,
            check=True,
        )
        receipt = {
            'schema': 'fast-encode-build-v1',
            'platform': platform.system(),
            'machine': platform.machine(),
            'binary': BINARY_NAME,
            'cpp_sha256': sha256(CPP_SOURCE.read_bytes()).hexdigest(),
            'py_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
            'binary_sha256': sha256(staged_bin.read_bytes()).hexdigest(),
        }
        staged_bin.replace(binary)
        staged_receipt = Path(stage) / 'build.json'
        staged_receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
        staged_receipt.replace(receipt_path)
    return receipt


def build(target: Path = DEFAULT_BUILD) -> dict:
    """Compile ``fast_encode.cpp`` into ``target`` and write a content-hashed ``build.json``."""
    target = Path(target)
    with _build_lock(target):
        return _build_unlocked(target)


def verify_build(target: Path = DEFAULT_BUILD) -> dict:
    """Verify ``target / build.json`` matches current sources and the compiled binary."""
    target = Path(target)
    receipt_path = target / 'build.json'
    if not receipt_path.exists():
        raise FileNotFoundError(f'missing fast_encode build receipt at {receipt_path}')
    receipt = json.loads(receipt_path.read_text())
    if receipt.get('schema') != 'fast-encode-build-v1':
        raise ValueError(f'unexpected build receipt schema {receipt.get("schema")!r}')
    if receipt.get('binary') != BINARY_NAME:
        raise ValueError(f'binary name mismatch: {receipt.get("binary")!r} != {BINARY_NAME!r}')
    binary = target / BINARY_NAME
    if not binary.exists():
        raise FileNotFoundError(f'missing compiled binary {binary}')
    if sha256(CPP_SOURCE.read_bytes()).hexdigest() != receipt.get('cpp_sha256'):
        raise ValueError('fast_encode.cpp changed since build')
    if sha256(Path(__file__).read_bytes()).hexdigest() != receipt.get('py_sha256'):
        raise ValueError('fast_encode.py changed since build')
    if sha256(binary.read_bytes()).hexdigest() != receipt.get('binary_sha256'):
        raise ValueError('fast_encode binary sha256 mismatch (tampered or corrupt)')
    return receipt


def ensure_built(target: Path = DEFAULT_BUILD) -> dict:
    """Verify an existing build or compile once under an exclusive directory lock."""
    target = Path(target)
    try:
        return verify_build(target)
    except (FileNotFoundError, ValueError):
        pass
    with _build_lock(target):
        try:
            return verify_build(target)
        except (FileNotFoundError, ValueError):
            receipt_path = target / 'build.json'
            if receipt_path.exists():
                receipt_path.unlink()
            return _build_unlocked(target)


@functools.lru_cache(maxsize=4)
def _load_library_cached(binary_path: str, expected_sha256: str) -> ctypes.CDLL:
    if sha256(Path(binary_path).read_bytes()).hexdigest() != expected_sha256:
        raise ValueError('fast_encode binary changed before load')
    lib = ctypes.CDLL(binary_path)

    lib.fast_encode_create_board.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.fast_encode_create_board.restype = ctypes.c_void_p

    lib.fast_encode_destroy_board.argtypes = [ctypes.c_void_p]
    lib.fast_encode_destroy_board.restype = None

    lib.fast_encode_world_one.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.fast_encode_world_one.restype = ctypes.c_int

    lib.fast_encode_setup_spots.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.fast_encode_setup_spots.restype = ctypes.c_int
    return lib


def load_library(target: Path = DEFAULT_BUILD) -> tuple[ctypes.CDLL, dict]:
    target = Path(target)
    receipt = ensure_built(target)
    lib = _load_library_cached(str((target / BINARY_NAME).resolve()), receipt['binary_sha256'])
    return lib, receipt


# ---------------------------------------------------------------------------------------------
# Per-board native table cache
# ---------------------------------------------------------------------------------------------

class BoardTable:
    """Precomputed static board tables + native handle for ``fast_encode.cpp``."""

    def __init__(self, board, *, build_dir: Path = DEFAULT_BUILD):
        if len(board.tiles) != N_TILES or len(board.vertices) != N_VERTS or len(board.edges) != N_EDGES:
            raise ValueError('expected four-player base board (19 tiles, 54 vertices, 72 edges)')
        lib, receipt = load_library(build_dir)

        tmpl = np.zeros(TOTAL_SIZE, dtype=np.float64)
        vtile_cnt = np.zeros(N_VERTS, dtype=np.int32)
        vtile_id = np.zeros((N_VERTS, 3), dtype=np.int32)
        vtile_res = np.zeros((N_VERTS, 3), dtype=np.int32)
        vtile_pips = np.zeros((N_VERTS, 3), dtype=np.int32)
        vgrant_cnt = np.zeros((N_VERTS, N_RES), dtype=np.int32)
        vertex_pips = [0] * N_VERTS

        for i, tile in enumerate(board.tiles):
            kind = tile.resource if isinstance(tile.resource, Resource) else 'desert'
            pips = _pips(tile.number)
            base = i * 8
            for j, t in enumerate(TERRAIN):
                if kind == t:
                    tmpl[base + j] = 1.0
            tmpl[base + 6] = pips / 5.0
            w = _PIP_WEIGHTS.get(tile.number, 0)
            for v in tile.vertices:
                vertex_pips[v] += w
            if tile.number is not None and isinstance(tile.resource, Resource):
                ri = _RES_INDEX[tile.resource]
                for v in tile.vertices:
                    c = int(vtile_cnt[v])
                    vtile_id[v, c] = i
                    vtile_res[v, c] = ri
                    vtile_pips[v, c] = pips
                    vtile_cnt[v] = c + 1

        # Exact match for board._vertex_tiles used in Game._grant_adjacent / spot_row.
        for v in range(N_VERTS):
            for res in board._vertex_tiles[v]:
                vgrant_cnt[v, _RES_INDEX[res]] += 1

        port_at = {}
        port_masks_dict = {None: 0, _R_BRICK: 0, _R_LUMBER: 0, _R_WOOL: 0, _R_GRAIN: 0, _R_ORE: 0}
        for vertices, kind in board.ports:
            m = 0
            for v in vertices:
                port_at[v] = kind
                m |= 1 << v
            port_masks_dict[kind] = port_masks_dict.get(kind, 0) | m
        for v in range(N_VERTS):
            kind = port_at.get(v, 'none')
            if kind != 'none':
                vbase = N_TILES * 8 + v * 14 + 8
                for j, p in enumerate(PORTS):
                    if kind == p:
                        tmpl[vbase + j] = 1.0
        port_masks = np.array(
            [port_masks_dict[p] for p in PORTS],
            dtype=np.uint64,
        )

        adj_mask = np.zeros(N_VERTS, dtype=np.uint64)
        for v, nbrs in enumerate(board.neighbors):
            m = 1 << v
            for n in nbrs:
                m |= 1 << n
            adj_mask[v] = m

        edge_idx: dict[tuple[int, int], int] = {}
        edge_u = np.zeros(N_EDGES, dtype=np.int32)
        edge_v = np.zeros(N_EDGES, dtype=np.int32)
        for i, edge in enumerate(board.edges):
            u, v = (edge[0], edge[1]) if edge[0] <= edge[1] else (edge[1], edge[0])
            edge_idx[(u, v)] = i
            edge_u[i] = u
            edge_v[i] = v

        handle = lib.fast_encode_create_board(
            tmpl.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            adj_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            port_masks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            vtile_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            vtile_id.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            vtile_res.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            vtile_pips.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            vgrant_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            edge_u.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            edge_v.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        if not handle:
            raise RuntimeError('fast_encode_create_board returned null handle')

        self.board = board
        self._lib = lib
        self._handle = handle
        self.receipt = receipt
        self.edge_idx = edge_idx
        self.adj_mask_py = tuple(int(x) for x in adj_mask)
        self.vertex_pips = tuple(vertex_pips)
        self.signature = (
            tuple((str(t.resource), t.number) for t in board.tiles),
            tuple((tuple(vs), str(kind)) for vs, kind in board.ports),
        )
        self._vtile_py = tuple(
            tuple((int(vtile_id[v, c]), int(vtile_res[v, c]), int(vtile_pips[v, c]))
                  for c in range(int(vtile_cnt[v])))
            for v in range(N_VERTS)
        )

    def close(self) -> None:
        handle = getattr(self, '_handle', None)
        if handle:
            self._lib.fast_encode_destroy_board(handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


_BOARD_TABLES: dict[tuple[int, str], BoardTable] = {}


class _SetupBuildKey(str):
    """Absolute build directory pinned for the duration of one setup choice."""


def board_table(board, *, build_dir: Path = DEFAULT_BUILD) -> BoardTable:
    if build_dir is DEFAULT_BUILD:
        build_key = _DEFAULT_BUILD_KEY
    elif isinstance(build_dir, _SetupBuildKey):
        build_key = build_dir
    else:
        build_key = str(Path(build_dir).resolve())
    key = (id(board), build_key)
    hit = _BOARD_TABLES.get(key)
    if hit is not None and hit.board is board:
        return hit
    if len(_BOARD_TABLES) > 128:
        _BOARD_TABLES.clear()
    table = BoardTable(board, build_dir=build_dir)
    _BOARD_TABLES[key] = table
    return table


# ---------------------------------------------------------------------------------------------
# Direct-to-NumPy encoders & delta patchers
# ---------------------------------------------------------------------------------------------

def _pack_world(world, seat: int, table: BoardTable, opp_hands=None):
    if seat not in range(N_PLAYERS):
        raise ValueError(f'invalid seat {seat!r}')
    if world.robber_tile not in range(N_TILES):
        raise ValueError(f'invalid robber_tile {world.robber_tile!r}')
    wp = world.players
    sett_mask = np.zeros(N_PLAYERS, dtype=np.uint64)
    city_mask = np.zeros(N_PLAYERS, dtype=np.uint64)
    n_roads = np.zeros(N_PLAYERS, dtype=np.int32)
    road_eids = np.zeros((N_PLAYERS, 16), dtype=np.int32)
    pts = np.zeros(N_PLAYERS, dtype=np.int32)
    knights = np.zeros(N_PLAYERS, dtype=np.int32)
    dev_counts = np.zeros(N_PLAYERS, dtype=np.int32)
    res_counts = np.zeros(N_PLAYERS, dtype=np.float64)
    hands = np.zeros((N_PLAYERS, N_RES), dtype=np.float64)

    edge_idx = table.edge_idx
    hand_int_mask = 0
    for s in range(N_PLAYERS):
        p = wp[s]
        sm = 0
        for v in p.settlements:
            sm |= 1 << v
        cm = 0
        for v in p.cities:
            cm |= 1 << v
        sett_mask[s] = sm
        city_mask[s] = cm
        roads = p.roads
        nr = len(roads)
        if nr > 16:
            raise ValueError(f'seat {s} road count {nr} exceeds 16')
        n_roads[s] = nr
        for i, edge in enumerate(roads):
            e = edge if edge[0] <= edge[1] else (edge[1], edge[0])
            road_eids[s, i] = edge_idx[e]
        pts[s] = p.public_points
        knights[s] = p.knights
        dev_counts[s] = len(p.development)
        res_counts[s] = csum(p.resources.values())
        h = p.resources if (opp_hands is None or s == seat) else opp_hands[s]
        if (type(h[_R_BRICK]) is int and type(h[_R_LUMBER]) is int and type(h[_R_WOOL]) is int
                and type(h[_R_GRAIN]) is int and type(h[_R_ORE]) is int):
            hand_int_mask |= 1 << s
        hands[s, 0] = h[_R_BRICK]
        hands[s, 1] = h[_R_LUMBER]
        hands[s, 2] = h[_R_WOOL]
        hands[s, 3] = h[_R_GRAIN]
        hands[s, 4] = h[_R_ORE]

    own_dev = np.zeros(len(CARDS), dtype=np.int32)
    for card, _ in wp[seat].development:
        own_dev[_CARD_INDEX[card]] += 1

    lr_holder = -1 if world.longest_road_holder is None else int(world.longest_road_holder)
    la_holder = -1 if world.largest_army_holder is None else int(world.largest_army_holder)
    return (sett_mask, city_mask, n_roads, road_eids, pts, knights,
            dev_counts, res_counts, hands, own_dev, lr_holder, la_holder, hand_int_mask)


def _dtype_out_ptrs(out: np.ndarray, row_idx: int = 0):
    if out.dtype == np.float32:
        ptr = ctypes.cast(out.ctypes.data + row_idx * TOTAL_SIZE * 4, ctypes.POINTER(ctypes.c_float))
        return ptr, ctypes.POINTER(ctypes.c_double)()
    if out.dtype == np.float64:
        ptr = ctypes.cast(out.ctypes.data + row_idx * TOTAL_SIZE * 8, ctypes.POINTER(ctypes.c_double))
        return ctypes.POINTER(ctypes.c_float)(), ptr
    raise ValueError(f'unsupported output dtype {out.dtype}; expected float32 or float64')


def _encode_world_array(world, seat: int, *, dtype=np.float32, opp_hands=None,
                        build_dir: Path = DEFAULT_BUILD) -> np.ndarray:
    """Internal helper: encode ``(world, seat)`` into a contiguous 1D array of length 1324."""
    dt = np.dtype(dtype)
    if dt not in (np.float32, np.float64):
        raise ValueError(f'unsupported dtype {dt}')
    table = board_table(world.board, build_dir=build_dir)
    (sett_mask, city_mask, n_roads, road_eids, pts, knights,
     dev_counts, res_counts, hands, own_dev, lr_holder, la_holder, hand_int_mask) = _pack_world(
        world, seat, table, opp_hands,
    )

    out = np.empty(TOTAL_SIZE, dtype=dt)
    p32, p64 = _dtype_out_ptrs(out)
    rc = table._lib.fast_encode_world_one(
        table._handle,
        int(seat), int(world.robber_tile), int(world.turn), lr_holder, la_holder,
        sett_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        city_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        n_roads.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        road_eids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        pts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        knights.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        dev_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        res_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        hands.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        own_dev.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(hand_int_mask),
        p32, p64,
    )
    if rc != 0:
        raise RuntimeError(f'fast_encode_world_one failed with code {rc}')
    return out


def _encode_worlds_batch(pairs, *, dtype=np.float32, build_dir: Path = DEFAULT_BUILD) -> np.ndarray:
    """Internal helper: encode ``(world, seat)`` pairs into one contiguous ``(B, 1324)`` array."""
    dt = np.dtype(dtype)
    if dt not in (np.float32, np.float64):
        raise ValueError(f'unsupported dtype {dt}')
    n = len(pairs)
    out = np.empty((n, TOTAL_SIZE), dtype=dt)
    if n == 0:
        return out
    for idx, (world, seat) in enumerate(pairs):
        table = board_table(world.board, build_dir=build_dir)
        (sett_mask, city_mask, n_roads, road_eids, pts, knights,
         dev_counts, res_counts, hands, own_dev, lr_holder, la_holder, hand_int_mask) = _pack_world(world, seat, table)
        p32, p64 = _dtype_out_ptrs(out, idx)
        rc = table._lib.fast_encode_world_one(
            table._handle,
            int(seat), int(world.robber_tile), int(world.turn), lr_holder, la_holder,
            sett_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            city_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            n_roads.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            road_eids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            pts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            knights.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            dev_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            res_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            hands.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            own_dev.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(hand_int_mask),
            p32, p64,
        )
        if rc != 0:
            raise RuntimeError(f'fast_encode_world_one failed at row {idx} with code {rc}')
    return out


def encode_setup_spots(game, seat: int, vertices, *, dtype=np.float32,
                       build_dir: Path = DEFAULT_BUILD) -> np.ndarray:
    """Exact C++ delta-patcher matching ``[spot_row(game, seat, v, encode_world) for v in vertices]``."""
    dt = np.dtype(dtype)
    if dt not in (np.float32, np.float64):
        raise ValueError(f'unsupported dtype {dt}')
    if seat not in range(N_PLAYERS):
        raise ValueError(f'invalid seat {seat!r}')
    if not (0 <= game.setup_index < 8):
        raise ValueError(f'encode_setup_spots requires setup_index in [0, 8), got {game.setup_index}')
    verts_arr = np.asarray(vertices)
    if verts_arr.ndim != 1 or verts_arr.shape[0] < 1:
        raise ValueError(f'vertices shape {verts_arr.shape} must be (M>=1,)')
    if not np.issubdtype(verts_arr.dtype, np.integer):
        raise ValueError('vertices must be integers')
    if verts_arr.min() < 0 or verts_arr.max() >= N_VERTS:
        raise ValueError('vertex id out of [0, 54) range')
    verts_i32 = np.ascontiguousarray(verts_arr, dtype=np.int32)

    table = board_table(game.board, build_dir=build_dir)
    base_row = _encode_world_array(game, seat, dtype=np.float64, build_dir=build_dir)

    wp = game.players
    adj_py = table.adj_mask_py
    forbidden = 0
    road_verts = np.zeros(N_PLAYERS, dtype=np.uint64)
    n_sett = np.zeros(N_PLAYERS, dtype=np.int32)
    n_roads = np.zeros(N_PLAYERS, dtype=np.int32)
    hands = np.zeros((N_PLAYERS, N_RES), dtype=np.float64)
    for s in range(N_PLAYERS):
        p = wp[s]
        n_sett[s] = len(p.settlements)
        n_roads[s] = len(p.roads)
        for v in p.settlements:
            forbidden |= adj_py[v]
        for v in p.cities:
            forbidden |= adj_py[v]
        rv = 0
        for u, v in p.roads:
            rv |= (1 << u) | (1 << v)
        road_verts[s] = rv
        h = p.resources
        hands[s, 0] = h[_R_BRICK]
        hands[s, 1] = h[_R_LUMBER]
        hands[s, 2] = h[_R_WOOL]
        hands[s, 3] = h[_R_GRAIN]
        hands[s, 4] = h[_R_ORE]

    ps = wp[seat]
    bmask_seat = 0
    inc_seat = np.zeros(N_RES, dtype=np.float64)
    robber = int(game.robber_tile)
    vt_py = table._vtile_py
    for v in ps.settlements:
        bmask_seat |= 1 << v
        for ti, ri, pips in vt_py[v]:
            if ti != robber:
                inc_seat[ri] += pips
    for v in ps.cities:
        bmask_seat |= 1 << v
        for ti, ri, pips in vt_py[v]:
            if ti != robber:
                inc_seat[ri] += 2 * pips

    bank = np.array([int(game.bank[r]) for r in RESOURCES], dtype=np.int32)
    res_cnt_seat = float(csum(ps.resources.values()))

    n_cands = int(verts_i32.shape[0])
    out = np.empty((n_cands, TOTAL_SIZE), dtype=dt)
    p32, p64 = _dtype_out_ptrs(out)
    rc = table._lib.fast_encode_setup_spots(
        table._handle,
        base_row.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(seat), robber, int(game.setup_index),
        ctypes.c_uint64(forbidden), ctypes.c_uint64(bmask_seat),
        road_verts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        n_sett.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        n_roads.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(ps.public_points),
        ctypes.c_double(res_cnt_seat),
        hands.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        inc_seat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        bank.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        n_cands,
        verts_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        p32, p64,
    )
    if rc != 0:
        raise RuntimeError(f'fast_encode_setup_spots failed with code {rc}')
    return out


# ---------------------------------------------------------------------------------------------
# Fast setup lookahead (R16-VP / R16-VP+TO accelerator)
# ---------------------------------------------------------------------------------------------

def _net_dtype(net) -> np.dtype:
    dt = getattr(net, 'dtype', None)
    return np.dtype(dt) if dt in (np.float32, np.float64, 'float32', 'float64') else np.dtype(np.float64)


def _setup_state_key(game) -> tuple:
    return (
        game.setup_index,
        game.current,
        game.phase,
        tuple(
            (
                tuple(sorted(p.settlements)),
                tuple(sorted(tuple(e) for e in p.roads)),
                tuple(sorted((str(r), n) for r, n in p.resources.items())),
            )
            for p in game.players
        ),
    )


def _setup_stream_seed(game) -> str:
    board = [(str(t.resource), t.number) for t in game.board.tiles]
    return sha256(json.dumps([board, repr(_setup_state_key(game))]).encode()).hexdigest()


def _road_rule(game, seat: int, legal: list[dict]) -> dict:
    from catan_ai.bots import HeuristicBot

    return max(legal, key=lambda a: HeuristicBot._road_score(game, seat, a['edge']))


def _net_cache_key(net, dtype: np.dtype) -> tuple:
    meta = getattr(net, 'meta', None)
    sha = meta.get('npz_sha256') if isinstance(meta, dict) else None
    if isinstance(sha, str) and sha:
        return (type(net).__qualname__, 'sha256', sha, str(dtype))
    return (type(net).__qualname__, 'id', id(net), str(dtype))


class FastSetupRollouts:
    """Exact lockstep setup playouts using ``game.clone()``, O(1) vertex pips, C++ ``encode_setup_spots``,
    and optional per-game persistent P1 cache (eliminates ~42% duplicate P1 queries across setup turns)."""

    def __init__(self, planner, seat: int, *, tau: float = 0.2, m_support: int = 12,
                 persistent_cache: dict | None = None, build_dir: Path = DEFAULT_BUILD):
        self.planner = planner
        self.seat = seat
        self.tau = tau
        self.m_support = m_support
        self.cache = persistent_cache if persistent_cache is not None else {}
        self.build_dir = build_dir
        self.p1_rows = 0

    def _settle(self, games):
        setup_net = self.planner.setup_net
        p1_dt = _net_dtype(setup_net)
        net_key = _net_cache_key(setup_net, p1_dt)
        need: dict = {}
        out_keys = []
        blocks: list[np.ndarray] = []
        counts: list[int] = []
        for g in games:
            s = g.current
            table = board_table(g.board, build_dir=self.build_dir)
            # Scope by stable board content, setup state, acting vs opponent support, and net identity.
            menu_scope = None if s == self.seat else self.m_support
            key = (table.signature, _setup_state_key(g), menu_scope, net_key)
            out_keys.append(key)
            cached = self.cache.get(key)
            if cached is not None and (net_key[1] == 'sha256' or cached[2] is setup_net):
                continue
            if key in need:
                continue
            legal = g.legal_actions(s)
            if s != self.seat:
                vpips = table.vertex_pips
                legal = sorted(legal, key=lambda a: -vpips[a['vertex']])[:self.m_support]
            verts = [a['vertex'] for a in legal]
            arr = encode_setup_spots(g, s, verts, dtype=p1_dt, build_dir=self.build_dir)
            need[key] = legal
            blocks.append(arr)
            counts.append(len(legal))
        if need:
            batch = blocks[0] if len(blocks) == 1 else np.concatenate(blocks, axis=0)
            self.p1_rows += int(batch.shape[0])
            logits = [float(v) for v in setup_net.logits(batch)]
            offset = 0
            for (key, legal), cnt in zip(need.items(), counts):
                # Retain setup_net ref when keyed by id so object id reuse cannot collide.
                self.cache[key] = (legal, logits[offset:offset + cnt], setup_net)
                offset += cnt
        return [(self.cache[k][0], self.cache[k][1]) for k in out_keys]

    def finish(self, games, rngs):
        live = list(range(len(games)))
        while live:
            for i in live:
                g = games[i]
                while g.phase == 'setup_road':
                    g.apply(g.current, _road_rule(g, g.current, g.legal_actions(g.current)))
            live = [i for i in live if games[i].phase == 'setup_settlement']
            if not live:
                break
            picks = self._settle([games[i] for i in live])
            for i, (legal, logits) in zip(live, picks):
                g = games[i]
                s = g.current
                if s == self.seat:
                    j = max(range(len(legal)), key=logits.__getitem__)
                else:
                    top = max(logits)
                    w = [math.exp((v - top) / self.tau) for v in logits]
                    u, acc, j = rngs[i].random() * sum(w), 0.0, len(w) - 1
                    for k, wk in enumerate(w):
                        acc += wk
                        if u < acc:
                            j = k
                            break
                g.apply(s, legal[j])
        return games

    def score(self, games) -> list[float]:
        dt = _net_dtype(self.planner.net)
        batch = _encode_worlds_batch([(g, self.seat) for g in games], dtype=dt, build_dir=self.build_dir)
        return [_sigmoid(float(v)) for v in self.planner.net.logits(batch)]


def fast_lookahead(planner, view, seat: int, candidates, *,
                   n_rollouts: int = 6, tau: float = 0.2, m_support: int = 12,
                   persistent_cache: dict | None = None,
                   build_dir: Path = DEFAULT_BUILD) -> tuple[list[float], dict]:
    """Exact drop-in accelerator for ``value_placement.lookahead`` using ``game.clone()`` + C++ encoding."""
    world = planner._world(view)
    world.setup_index = view.setup_index
    world.pending_setup_vertex = view.pending_setup_vertex
    opp_left = sum(1 for s in world.setup_order[world.setup_index + 1:] if s != seat)
    n = n_rollouts if opp_left else 1
    seed = _setup_stream_seed(world)
    games, rngs = [], []
    for action in candidates:
        start = world.clone()
        start.apply(seat, action)
        for r in range(n):
            games.append(start.clone())
            rngs.append(random.Random(f'{seed}:{r}'))
    ro = FastSetupRollouts(
        planner, seat, tau=tau, m_support=m_support,
        persistent_cache=persistent_cache, build_dir=build_dir,
    )
    ro.finish(games, rngs)
    p = ro.score(games)
    means = [sum(p[i * n:(i + 1) * n]) / n for i in range(len(candidates))]
    return means, {'samples': n, 'p1_rows': ro.p1_rows, 'rollouts': len(games)}


def fast_choose_setup(planner, view, seat: int, *,
                      k_top: int = 8, n_rollouts: int = 6, tau: float = 0.2, m_support: int = 12,
                      persistent_cache: dict | None = None,
                      build_dir: Path = DEFAULT_BUILD, resolve_build_once: bool = False) -> tuple[dict, dict]:
    """Exact drop-in accelerator for ``value_placement.choose_setup``.

    Opt in to pin a custom build directory across all rollouts of this choice.
    Keep the resolved target intact during the choice. A cache miss can rebuild
    a missing library there. Symlink changes take effect on the next choice.
    """
    if resolve_build_once and build_dir is not DEFAULT_BUILD:
        build_dir = _SetupBuildKey(Path(build_dir).resolve())
    legal = view.legal_actions(seat)
    if view.phase == 'setup_settlement':
        world = planner._world(view)
        world.setup_index = view.setup_index
        world.pending_setup_vertex = view.pending_setup_vertex
        verts = [a['vertex'] for a in legal]
        rows = encode_setup_spots(world, seat, verts, dtype=_net_dtype(planner.setup_net), build_dir=build_dir)
        logits = [float(v) for v in planner.setup_net.logits(rows)]
        order = sorted(range(len(legal)), key=lambda i: (-logits[i], i))[:k_top]
        candidates = [legal[i] for i in order]
    else:
        candidates = list(legal)
    if len(candidates) == 1:
        return dict(candidates[0]), {'candidates': 1}
    means, diag = fast_lookahead(
        planner, view, seat, candidates,
        n_rollouts=n_rollouts, tau=tau, m_support=m_support,
        persistent_cache=persistent_cache, build_dir=build_dir,
    )
    best = max(range(len(candidates)), key=lambda i: (means[i], -i))
    diag.update(candidates=len(candidates), scores=[round(m, 6) for m in means], best=best)
    return dict(candidates[best]), diag


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Build and verify the fast_encode C++17 library.')
    parser.add_argument('--target', type=Path, default=DEFAULT_BUILD)
    parser.add_argument('--rebuild', action='store_true')
    args = parser.parse_args(argv)
    if args.rebuild and (args.target / 'build.json').exists():
        (args.target / 'build.json').unlink()
    receipt = ensure_built(args.target)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
