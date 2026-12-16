"""In-process FP32 GoodSettler engine using Apple Accelerate / C++17 (no PyTorch subprocess).

Build once (or automatically into ``DEFAULT_BUILD`` on first use):

    PYTHONPATH=src:. .venv/bin/python tools/openhex/goodsettler_accel.py

Use explicitly as an arena plugin (``plugin:tools.openhex.goodsettler_accel:make:uniform``)
so receipts and ``IDENTITY_KEYS`` keep this backend distinct from the pinned PyTorch worker.
Weights are mmap'd read-only directly from the pinned ``model.safetensors`` file so
concurrent arena workers share one physical copy.

Third-party notices / attribution (verbatim upstream NOTICE and full licenses in
repo root ``THIRD_PARTY_NOTICES``):
- Ported Good Settler model forward pass and 63-feature packing
  (commit ``4242928e2deba104fbcba6a7f01c069d6bb9ec54``):
  Copyright 2026 Good Start Labs — Apache License, Version 2.0.
- Fixed base-game topology tables (``HEX_TO_NODE``, ``EDGE_TO_NODE``, ``PORT_TO_NODE``)
  derived from fastCatan (bundled in Good Settler):
  Copyright (c) 2026 s1nbo — MIT License (permission notice in ``THIRD_PARTY_NOTICES``).
"""
from __future__ import annotations

import argparse
import atexit
from contextlib import contextmanager
import ctypes
import fcntl
import functools
from hashlib import sha256
import importlib.util
import json
import math
import mmap
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys
import tempfile
import time
import types
import uuid

import numpy as np

from . import goodsettler as stock_goodsettler
from .state import pending_decision

ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT / 'runs/external/good-settler'
SOURCE_COMMIT = '4242928e2deba104fbcba6a7f01c069d6bb9ec54'
CONFIG_SHA256 = 'f1ebb4b77bf265d2b076b63fabc534e8421b8701242641ded4c5330a8bc9e220'
WEIGHTS_SHA256 = '3750c35be178cdac7cd15d375d4a4477984f6f597a85174d85b68bffc8e85c07'

CPP_SOURCE = Path(__file__).with_suffix('.cpp')
DEFAULT_BUILD = ROOT / 'runs/goodsettler-accel-v1'
BINARY_NAME = 'libgoodsettler_accel.dylib' if platform.system() == 'Darwin' else 'libgoodsettler_accel.so'

RES = ('brick', 'wood', 'sheep', 'wheat', 'ore')
DEV = ('knight', 'victoryPoint', 'roadBuilding', 'yearOfPlenty', 'monopoly')
STANDARD_DEV = (14, 5, 2, 2, 2)
TERRAIN = {'hills': 0, 'forest': 1, 'pasture': 2, 'fields': 3, 'mountains': 4, 'desert': 5}
S3 = math.sqrt(3)

SETTLE, CITY, ROAD, ROLL, END, DISCARD, ROBBER, STEAL, BANK = 0, 54, 108, 180, 181, 182, 187, 206, 210
BUY, KNIGHT, RB, YOP, MONO, GIVE, WANT, OPEN, ACCEPT, DECLINE, CONFIRM, CANCEL = (
    235, 236, 237, 238, 263, 268, 273, 278, 279, 280, 281, 285)
NUM_ACTIONS = 286
OBS_SIZE = 1084
GRU_HIDDEN = 256

# Exact tensor order expected by gs_accel_create in goodsettler_accel.cpp (79 tensors).
TENSOR_SPECS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ('in_node.weight', (192, 26)),
    ('in_node.bias', (192,)),
    ('in_hex.weight', (192, 8)),
    ('in_hex.bias', (192,)),
    ('in_seat.weight', (192, 32)),
    ('in_seat.bias', (192,)),
    ('in_global.weight', (192, 141)),
    ('in_global.bias', (192,)),
    ('pos', (78, 192)),
    ('rel_bias', (50, 6)),
    *(
        item
        for layer in range(4)
        for item in (
            (f'layers.{layer}.ln1.weight', (192,)),
            (f'layers.{layer}.ln1.bias', (192,)),
            (f'layers.{layer}.qkv.weight', (576, 192)),
            (f'layers.{layer}.qkv.bias', (576,)),
            (f'layers.{layer}.proj.weight', (192, 192)),
            (f'layers.{layer}.proj.bias', (192,)),
            (f'layers.{layer}.ln2.weight', (192,)),
            (f'layers.{layer}.ln2.bias', (192,)),
            (f'layers.{layer}.ff1.weight', (768, 192)),
            (f'layers.{layer}.ff1.bias', (768,)),
            (f'layers.{layer}.ff2.weight', (192, 768)),
            (f'layers.{layer}.ff2.bias', (192,)),
        )
    ),
    ('out_norm.weight', (192,)),
    ('out_norm.bias', (192,)),
    ('readout.weight', (768, 768)),
    ('readout.bias', (768,)),
    ('read_norm.weight', (768,)),
    ('read_norm.bias', (768,)),
    ('gru.weight_ih', (768, 768)),
    ('gru.bias_ih', (768,)),
    ('gru.weight_hh', (768, 256)),
    ('gru.bias_hh', (768,)),
    ('policy_head.weight', (286, 1024)),
    ('policy_head.bias', (286,)),
    ('q_settle.weight', (192, 1024)),
    ('q_settle.bias', (192,)),
    ('q_city.weight', (192, 1024)),
    ('q_city.bias', (192,)),
    ('q_road.weight', (192, 1024)),
    ('q_road.bias', (192,)),
    ('q_robber.weight', (192, 1024)),
    ('q_robber.bias', (192,)),
    ('logit_scale', (4,)),
)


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
    """Query ``gs_accel_has_accelerate()`` in a short-lived subprocess so the builder never holds a dlopen handle."""
    out = subprocess.check_output(
        [
            sys.executable, '-I', '-c',
            'import ctypes, sys; lib = ctypes.CDLL(sys.argv[1]); '
            'lib.gs_accel_has_accelerate.restype = ctypes.c_int; '
            'print(lib.gs_accel_has_accelerate())',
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
    with tempfile.TemporaryDirectory(dir=target) as stage:
        staged_bin = Path(stage) / BINARY_NAME
        subprocess.run(
            ['c++', '-std=c++17', '-O3', *flags, CPP_SOURCE.name, '-o', str(staged_bin)],
            cwd=CPP_SOURCE.parent,
            check=True,
        )
        os.replace(staged_bin, binary)
    receipt = {
        'source_sha256': sha256(CPP_SOURCE.read_bytes()).hexdigest(),
        'binary_sha256': sha256(binary.read_bytes()).hexdigest(),
        'accelerate': _probe_binary_accelerate(binary),
        'platform': platform.platform(),
    }
    with tempfile.NamedTemporaryFile('w', dir=target, delete=False) as tmp:
        tmp.write(json.dumps(receipt, indent=2) + '\n')
        tmp_path = Path(tmp.name)
    os.replace(tmp_path, receipt_path)
    return receipt


def build(target: Path = DEFAULT_BUILD) -> dict:
    """Compile goodsettler_accel.cpp into ``target`` and publish a reproducible, hash-pinned build receipt."""
    target = Path(target)
    with _build_lock(target):
        return _build_unlocked(target)


def verify(target: Path = DEFAULT_BUILD) -> tuple[Path, dict]:
    """Verify the compiled binary and receipt match the current C++ source."""
    target = Path(target)
    receipt = json.loads((target / 'build.json').read_bytes())
    binary = target / BINARY_NAME
    if (receipt['source_sha256'] != sha256(CPP_SOURCE.read_bytes()).hexdigest()
            or receipt['binary_sha256'] != sha256(binary.read_bytes()).hexdigest()):
        raise ValueError('GoodSettler accel binary differs from its local build receipt')
    return binary, receipt


def ensure_built(target: Path = DEFAULT_BUILD) -> tuple[Path, dict]:
    """Return a verified binary in ``target``, serializing first-build across concurrent workers."""
    target = Path(target)
    with _build_lock(target):
        if not (target / 'build.json').exists():
            _build_unlocked(target)
        return verify(target)


def load_accel_lib(target: Path = DEFAULT_BUILD) -> tuple[ctypes.CDLL, dict]:
    path, receipt = ensure_built(target)
    lib = ctypes.CDLL(str(path))
    lib.gs_accel_create.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.gs_accel_create.restype = ctypes.c_void_p
    lib.gs_accel_destroy.argtypes = [ctypes.c_void_p]
    lib.gs_accel_destroy.restype = None
    lib.gs_accel_pack_features.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.gs_accel_pack_features.restype = None
    lib.gs_accel_forward_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.gs_accel_forward_batch.restype = None
    lib.gs_accel_has_accelerate.restype = ctypes.c_int
    return lib, receipt


# ---------------------------------------------------------------------------------------------
# Pinned GoodSettler source / weights / C++ game engine loader (no torch)
# ---------------------------------------------------------------------------------------------

def _verify_goodsettler_home(home: Path) -> tuple[Path, Path]:
    def git(*args):
        return subprocess.check_output(['git', '-C', home / 'src', *args], text=True).strip()

    if git('rev-parse', 'HEAD') != SOURCE_COMMIT or git('status', '--porcelain'):
        raise RuntimeError('unexpected GoodSettler source')
    weights = home / 'weights'
    if sha256((weights / 'config.json').read_bytes()).hexdigest() != CONFIG_SHA256:
        raise RuntimeError('unexpected GoodSettler model config')
    got_weights = sha256((weights / 'model.safetensors').read_bytes()).hexdigest()
    if got_weights != WEIGHTS_SHA256:
        raise RuntimeError(f'GoodSettler weights sha256 {got_weights} differs from the pin')
    libs = list((home / '.venv/lib').glob('python*/site-packages/goodsettler/_engine*.so'))
    if len(libs) != 1:
        raise RuntimeError(f'expected 1 compiled goodsettler._engine library under {home / ".venv"}, found {len(libs)}')
    src_pkg = home / 'src/src/goodsettler'
    site_pkg = libs[0].parent
    for file in src_pkg.glob('*.py'):
        installed = site_pkg / file.name
        if not installed.exists() or file.read_bytes() != installed.read_bytes():
            raise RuntimeError(f'installed GoodSettler differs from pin in {file.name}')
    return weights, libs[0]


def _import_pinned_pure(home: Path):
    """Import GoodSettler's torch-free topology, engine, and rules modules without triggering __init__.py."""
    pkg_dir = (home / 'src/src/goodsettler').resolve()
    pkg_name = '_pinned_goodsettler'
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(pkg_dir)]
        sys.modules[pkg_name] = pkg

    def load_sub(name: str):
        full = f'{pkg_name}.{name}'
        if full in sys.modules:
            return sys.modules[full]
        spec = importlib.util.spec_from_file_location(full, pkg_dir / f'{name}.py')
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
        return mod

    return load_sub('topology'), load_sub('engine'), load_sub('rules')


def _mmap_safetensors(path: Path) -> tuple[int, mmap.mmap, list[np.ndarray]]:
    """Memory-map ``model.safetensors`` read-only (shared pages across worker processes)."""
    fd = os.open(str(path), os.O_RDONLY)
    try:
        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
    except Exception:
        os.close(fd)
        raise
    header_len = struct.unpack_from('<Q', mm, 0)[0]
    header = json.loads(mm[8:8 + header_len].decode('utf-8'))
    data_off = 8 + header_len
    views: list[np.ndarray] = []
    for name, expected_shape in TENSOR_SPECS:
        meta = header.get(name)
        if meta is None:
            mm.close()
            os.close(fd)
            raise RuntimeError(f'safetensors missing tensor {name!r}')
        if meta.get('dtype') != 'F32' or tuple(meta.get('shape', ())) != expected_shape:
            mm.close()
            os.close(fd)
            raise RuntimeError(f'unexpected spec for {name}: {meta}')
        start, end = meta['data_offsets']
        abs_start = data_off + start
        if abs_start % 4 != 0:
            mm.close()
            os.close(fd)
            raise RuntimeError(f'tensor {name} is not 4-byte aligned (offset {abs_start})')
        count = (end - start) // 4
        arr = np.frombuffer(mm, dtype=np.float32, count=count, offset=abs_start)
        views.append(arr)
    return fd, mm, views


class AccelPolicy:
    """In-process FP32 GoodSettler policy backed by C++ Accelerate and mmap'd weights."""

    def __init__(self, weights_path: Path, build_dir: Path = DEFAULT_BUILD):
        self.lib, self.build_receipt = load_accel_lib(build_dir)
        self._fd, self._mm, self._views = _mmap_safetensors(weights_path)
        self._ptrs = (ctypes.c_void_p * len(self._views))(*(v.ctypes.data for v in self._views))
        self._handle = self.lib.gs_accel_create(self._ptrs)
        if not self._handle:
            self.close()
            raise RuntimeError('gs_accel_create returned null')
        self._obs_buf = np.empty((1, OBS_SIZE), dtype=np.float32)
        self._logits_buf = np.empty((1, NUM_ACTIONS), dtype=np.float32)
        self._h_buf = np.empty((1, GRU_HIDDEN), dtype=np.float32)
        self._mask_buf = np.empty((1, NUM_ACTIONS), dtype=np.uint8)
        atexit.register(self.close)

    def close(self) -> None:
        handle = getattr(self, '_handle', None)
        if handle:
            self.lib.gs_accel_destroy(handle)
            self._handle = None
        if hasattr(self, '_views'):
            self._views = []
        mm = getattr(self, '_mm', None)
        if mm is not None:
            mm.close()
            self._mm = None
        fd = getattr(self, '_fd', None)
        if fd is not None:
            os.close(fd)
            self._fd = None

    def initial(self) -> np.ndarray:
        return np.zeros((1, GRU_HIDDEN), dtype=np.float32)

    def pack_features(self, obs: np.ndarray) -> np.ndarray:
        obs_c = np.ascontiguousarray(obs, dtype=np.float32)
        if obs_c.ndim == 1:
            if obs_c.shape != (OBS_SIZE,):
                raise ValueError(f'bad obs shape {obs_c.shape}, expected ({OBS_SIZE},)')
            obs_c = obs_c[None, :]
            single = True
        elif obs_c.ndim == 2:
            if obs_c.shape[0] < 1 or obs_c.shape[1] != OBS_SIZE:
                raise ValueError(f'bad obs shape {obs_c.shape}, expected (B>=1, {OBS_SIZE})')
            single = False
        else:
            raise ValueError(f'bad obs shape {obs_c.shape}')
        out = np.empty((obs_c.shape[0], 63), dtype=np.float32)
        self.lib.gs_accel_pack_features(obs_c.shape[0], obs_c.ctypes.data, out.ctypes.data)
        return out[0] if single else out

    def forward_batch(
        self,
        obs: np.ndarray,
        hidden: np.ndarray,
        legal_masks: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run batched FP32 inference for ``B`` observations -> ``(logits[B, 286], h_out[B, 256])``."""
        obs_c = np.ascontiguousarray(obs, dtype=np.float32)
        h_c = np.ascontiguousarray(hidden, dtype=np.float32)
        if obs_c.ndim != 2 or obs_c.shape[0] < 1 or obs_c.shape[1] != OBS_SIZE:
            raise ValueError(f'bad batch obs shape {obs_c.shape}, expected (B>=1, {OBS_SIZE})')
        B = obs_c.shape[0]
        if h_c.ndim != 2 or h_c.shape != (B, GRU_HIDDEN):
            raise ValueError(f'bad batch hidden shape {h_c.shape}, expected ({B}, {GRU_HIDDEN})')
        mask_ptr = None
        if legal_masks is not None:
            m_c = np.ascontiguousarray(legal_masks, dtype=np.uint8)
            if m_c.ndim != 2 or m_c.shape != (B, NUM_ACTIONS):
                raise ValueError(f'bad legal_masks shape {m_c.shape}, expected ({B}, {NUM_ACTIONS})')
            mask_ptr = m_c.ctypes.data
        logits_out = np.empty((B, NUM_ACTIONS), dtype=np.float32)
        h_out = np.empty((B, GRU_HIDDEN), dtype=np.float32)
        self.lib.gs_accel_forward_batch(
            self._handle, B, obs_c.ctypes.data, h_c.ctypes.data,
            mask_ptr, logits_out.ctypes.data, h_out.ctypes.data,
        )
        return logits_out, h_out

    def logits(
        self,
        obs: np.ndarray,
        hidden: np.ndarray,
        legal_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fast batch-1 path returning ``(logits[286] float32, h_next[1, 256] float32)``."""
        obs_c = np.ascontiguousarray(obs, dtype=np.float32)
        if obs_c.shape != (OBS_SIZE,):
            raise ValueError(f'bad obs shape {obs_c.shape}, expected ({OBS_SIZE},)')
        h_c = np.ascontiguousarray(hidden, dtype=np.float32)
        if h_c.shape not in ((1, GRU_HIDDEN), (GRU_HIDDEN,)):
            raise ValueError(f'bad hidden shape {h_c.shape}, expected (1, {GRU_HIDDEN}) or ({GRU_HIDDEN},)')
        mask_ptr = None
        if legal_mask is not None:
            m_c = np.ascontiguousarray(legal_mask, dtype=np.uint8)
            if m_c.shape != (NUM_ACTIONS,):
                raise ValueError(f'bad legal_mask shape {m_c.shape}, expected ({NUM_ACTIONS},)')
            self._mask_buf[0] = m_c
            mask_ptr = self._mask_buf.ctypes.data
        self._obs_buf[0] = obs_c
        h_out = np.empty((1, GRU_HIDDEN), dtype=np.float32)
        self.lib.gs_accel_forward_batch(
            self._handle, 1, self._obs_buf.ctypes.data, h_c.ctypes.data,
            mask_ptr, self._logits_buf.ctypes.data, h_out.ctypes.data,
        )
        return self._logits_buf[0].copy(), h_out


# ---------------------------------------------------------------------------------------------
# Fast in-process OpenHex <-> GoodSettler mirror & rollout (no JSON IPC, single gs_mask)
# ---------------------------------------------------------------------------------------------

def _key(p):
    return (round(p[0], 3) + 0.0, round(p[1], 3) + 0.0)


def _cube(p):
    return int(p['x']), int(p['y']), int(p['z'])


def _hex_xy(h):
    return S3 * (h[0] + h[1] / 2), 1.5 * h[1]


def _vertex_xy(v):
    x, y, z = v
    hs = ([(x - 1, y, z), (x, y - 1, z), (x, y, z - 1)] if sum(v) == 1
          else [(x - 1, y, z - 1), (x - 1, y - 1, z), (x, y - 1, z - 1)])
    pts = [_hex_xy(h) for h in hs]
    return sum(p[0] for p in pts) / 3, sum(p[1] for p in pts) / 3


def _counts(m):
    if not m:
        return [0, 0, 0, 0, 0]
    return [int(m.get(r, 0)) for r in RES]


def _apportion(weights, total):
    s = sum(weights)
    if total <= 0 or s <= 0:
        return [0] * len(weights)
    raw = [w * total / s for w in weights]
    out = [int(math.floor(x)) for x in raw]
    rem = total - sum(out)
    if rem:
        for i in sorted(range(len(raw)), key=lambda i: (-(raw[i] - out[i]), i))[:rem]:
            out[i] += 1
    return out


def _apportion_uniform5(total):
    q, r = divmod(total, 5)
    return [q + (1 if i < r else 0) for i in range(5)]


class BoardMap:
    """OpenHex cube coordinates <-> GoodSettler indices with O(1) reverse tables."""

    def __init__(self, board, gs_hex, gs_node, gs_edge, gs_port, edge_to_node):
        self._gs_edge = gs_edge
        self._edge_to_node = edge_to_node
        self.hex = {}
        self.hex_cube = {}
        layout = np.zeros(47, dtype=np.uint8)
        for t in board['tiles']:
            c = _cube(t.get('hex') or t.get('location'))
            h = gs_hex[_key(_hex_xy(c))]
            self.hex[c] = h
            self.hex_cube[h] = {'x': c[0], 'y': c[1], 'z': c[2]}
            layout[h] = TERRAIN[t['terrain']]
            layout[19 + h] = int(t.get('number') or 0)
        if len(self.hex) != 19:
            raise ValueError('not a 19-hex base board')
        self.node = {}
        for c in self.hex:
            x, y, z = c
            for v in ((x + 1, y, z + 1), (x + 1, y, z), (x + 1, y + 1, z),
                      (x, y + 1, z), (x, y + 1, z + 1), (x, y, z + 1)):
                self.node[v] = gs_node[_key(_vertex_xy(v))]
        if len(set(self.node.values())) != 54:
            raise ValueError('vertex mapping is not 1:1')
        node_cube = {n: v for v, n in self.node.items()}
        self.vpoints = [{'x': node_cube[n][0], 'y': node_cube[n][1], 'z': node_cube[n][2]} for n in range(54)]
        self.epoints_tbl = [[self.vpoints[a], self.vpoints[b]] for a, b in edge_to_node]
        self.port_nodes = {}
        seen_ports = set()
        for p in board['ports']:
            vs = p.get('edge') or p.get('vertices')
            nodes = frozenset(self.node[_cube(v)] for v in vs)
            slot = gs_port[nodes]
            seen_ports.add(slot)
            kind = 5 if int(p.get('rate', 3)) == 3 or not p.get('resource') else RES.index(p['resource'])
            layout[38 + slot] = kind
            for n in nodes:
                self.port_nodes[n] = kind
        if len(seen_ports) != 9:
            raise ValueError('ports do not land on the 9 GoodSettler harbours')
        self.layout = layout.tobytes()

    def edge(self, pair):
        return self._gs_edge[frozenset((self.node[_cube(pair[0])], self.node[_cube(pair[1])]))]


def _build_counter(trade, view, me, pvp_by_color):
    if trade.get('counterTo') is not None or pvp_by_color[trade['proposer']] >= 8:
        return None
    mine = [t for t in view.get('trades') or [] if t['proposer'] == me]
    if len(mine) >= 2:
        return None
    hand = next(p['hand'] for p in view['players'] if p['color'] == me)
    give = trade['requesting']
    if any(hand.get(r, 0) < n for r, n in give.items()):
        return None
    for cost in ({'wheat': 2, 'ore': 3}, {'wood': 1, 'brick': 1, 'sheep': 1, 'wheat': 1}):
        if all(hand.get(r, 0) >= n for r, n in cost.items()):
            continue
        for extra in RES:
            if give.get(extra):
                continue
            want = dict(trade['offering'])
            want[extra] = want.get(extra, 0) + 1
            if any(hand.get(r, 0) - give.get(r, 0) + want.get(r, 0) < n for r, n in cost.items()):
                continue
            if any(t['offering'] == give and t['requesting'] == want for t in mine):
                continue
            return {'type': 'proposeTrade', 'counterTo': trade['tradeId'], 'offering': give, 'requesting': want}
    return None


class AccelRuntime:
    """One shared in-process C++ Accelerate GoodSettler runtime per arena worker."""

    def __init__(self, home: Path = HOME, build_dir: Path = DEFAULT_BUILD):
        weights_dir, engine_so = _verify_goodsettler_home(home)
        os.environ['GOODSETTLER_ENGINE_LIB'] = str(engine_so)
        self.T, self.E, self.R = _import_pinned_pure(home)
        self.policy = AccelPolicy(weights_dir / 'model.safetensors', build_dir=build_dir)

        hexes = [(S3 * (c - (n - 1) / 2), 1.5 * (r - 2))
                 for r, n in enumerate((3, 4, 5, 4, 3)) for c in range(n)]
        offsets = [(-S3 / 2, -.5), (0, -1), (S3 / 2, -.5), (-S3 / 2, .5), (0, 1), (S3 / 2, .5)]
        nodes = {}
        for h, ns in enumerate(self.T.HEX_TO_NODE):
            for n, (dx, dy) in zip(ns, offsets):
                nodes[n] = (hexes[h][0] + dx, hexes[h][1] + dy)
        self.gs_hex = {_key(p): h for h, p in enumerate(hexes)}
        self.gs_node = {_key(p): n for n, p in nodes.items()}
        self.gs_edge = {frozenset(e): i for i, e in enumerate(self.T.EDGE_TO_NODE)}
        self.gs_port = {frozenset(p): i for i, p in enumerate(self.T.PORT_TO_NODE)}

        self.identity = {
            'backend': 'accel-fp32',
            'source': SOURCE_COMMIT,
            'weights_sha256': WEIGHTS_SHA256,
            'config_sha256': CONFIG_SHA256,
            'engine_sha256': sha256(engine_so.read_bytes()).hexdigest(),
            'accel_source_sha256': self.policy.build_receipt['source_sha256'],
            'accel_binary_sha256': self.policy.build_receipt['binary_sha256'],
            'accelerate': bool(self.policy.lib.gs_accel_has_accelerate()),
            'threads': 1,
        }

    def make_board_map(self, board: dict) -> BoardMap:
        return BoardMap(board, self.gs_hex, self.gs_node, self.gs_edge, self.gs_port, self.T.EDGE_TO_NODE)

    def make_game(self, bmap: BoardMap):
        return self.E.Game.from_bytes(bytes(384), bmap.layout)

    def mirror_into(self, g, view, bmap: BoardMap, me: str, *, mode='turn', trade=None, compose_count=0):
        """Populate reusable ``Game`` ``g`` from filtered seat view in a single pass."""
        E = self.E
        order = view['turnOrder']
        seat = {c: i for i, c in enumerate(order)}
        i_me = seat[me]
        st, O = g._state, g.O
        st[:] = 0

        players = {p['color']: p for p in view['players']}
        board = view['board']
        node = [0] * 54
        ports = [0, 0, 0, 0]
        n_settle = [0, 0, 0, 0]
        n_city = [0, 0, 0, 0]
        n_road = [0, 0, 0, 0]
        member = [0, 0, 0, 0]
        port_nodes = bmap.port_nodes
        node_map = bmap.node

        for b in board.get('settlements') or ():
            s = seat[b['player']]
            n = node_map[_cube(b['vertex'])]
            node[n] = 1 | (s << 2)
            n_settle[s] += 1
            member[s] |= 1 << n
            pt = port_nodes.get(n)
            if pt is not None:
                ports[s] |= 1 << pt
        for b in board.get('cities') or ():
            s = seat[b['player']]
            n = node_map[_cube(b['vertex'])]
            node[n] = 2 | (s << 2)
            n_city[s] += 1
            member[s] |= 1 << n
            pt = port_nodes.get(n)
            if pt is not None:
                ports[s] |= 1 << pt

        no_p = E.NO_PLAYER
        edge = [no_p] * 72
        edge_to_node = self.T.EDGE_TO_NODE
        for r in board.get('roads') or ():
            s = seat[r['player']]
            e = bmap.edge(r['edge'])
            edge[e] = s
            n_road[s] += 1
            a, b_n = edge_to_node[e]
            if not node[a] or (node[a] >> 2) == s:
                member[s] |= 1 << a
            if not node[b_n] or (node[b_n] >> 2) == s:
                member[s] |= 1 << b_n

        st[O['node']:O['node'] + 54] = node
        st[O['edge']:O['edge'] + 72] = edge
        st[O['robber_hex']] = bmap.hex[_cube(board['robberHex'])]
        dice = view.get('dice')
        st[O['dice_roll']] = int(dice['die1']) + int(dice['die2']) if dice else 0
        setup = bool(view.get('isSetupPhase'))
        turn = 0 if setup else max(int(view.get('turnNumber') or 1) - 1, 0)
        turn = min(turn, 65535)
        st[O['turn_count']] = turn & 0xFF
        st[O['turn_count'] + 1] = (turn >> 8) & 0xFF
        st[O['trade_compose_count']] = min(int(compose_count), 255)

        pending = view.get('pendingAction') or {}
        kind = pending.get('type')
        current = view['currentPlayer']
        i_cur = seat[current]
        if setup:
            if kind == 'placeInitialRoad':
                phase = E.PHASE_SETUP_1 if n_settle[i_cur] == 1 else E.PHASE_SETUP_2
            else:
                phase = E.PHASE_SETUP_1 if sum(n_settle) < 4 else E.PHASE_SETUP_2
        else:
            phase = E.PHASE_MAIN
        flag = {
            'discardResources': E.FLAG_DISCARD,
            'moveRobber': E.FLAG_MOVE_ROBBER,
            'stealFromPlayer': E.FLAG_STEAL,
            'placeFreeRoad': E.FLAG_PLACE_ROAD,
        }.get(kind, E.FLAG_NONE)
        if mode in ('respond', 'confirm'):
            flag = E.FLAG_TRADE_PENDING
        st[O['phase']] = phase
        st[O['flag']] = flag
        st[O['start_player']] = 0

        mine = players[me]
        hand_me = _counts(mine.get('hand'))
        dev_held = [int((mine.get('devCards') or {}).get(d, 0)) for d in DEV]
        dev_new = [int((mine.get('devCardsBoughtThisTurn') or {}).get(d, 0)) for d in DEV]
        o_res = O['player_resources']
        handsize = [0, 0, 0, 0]
        accepting = (trade.get('accepting') or ()) if (trade is not None and mode == 'confirm') else ()
        want_trade = _counts(trade['requesting']) if accepting else None
        sum_want = sum(want_trade) if want_trade else 0
        for i, c in enumerate(order):
            if i == i_me:
                hs = sum(hand_me)
                res = hand_me
            else:
                hs = int(players[c].get('handSize', 0))
                if accepting and c in accepting and sum_want <= hs:
                    extra = _apportion_uniform5(hs - sum_want)
                    res = [want_trade[k] + extra[k] for k in range(5)]
                else:
                    res = _apportion_uniform5(hs)
            handsize[i] = hs
            st[o_res + 5 * i:o_res + 5 * i + 5] = res

        o_dev = O['player_dev'] + 5 * i_me
        st[o_dev:o_dev + 5] = [dev_held[k] - (dev_new[k] if k != 1 else 0) for k in range(5)]
        o_dnew = O['player_dev_bought_this_turn'] + 5 * i_me
        st[o_dnew:o_dnew + 5] = [dev_new[k] if k != 1 else 0 for k in range(5)]

        lr_owner = view.get('longestRoadPlayer')
        la_owner = view.get('largestArmyPlayer')
        pvp = [
            n_settle[i] + 2 * n_city[i] + 2 * (c == lr_owner) + 2 * (c == la_owner)
            for i, c in enumerate(order)
        ]
        pvp_by_color = {c: pvp[i] for i, c in enumerate(order)}
        st[O['player_vp']:O['player_vp'] + 4] = [pvp[i] + (dev_held[1] if i == i_me else 0) for i in range(4)]
        st[O['player_ports']:O['player_ports'] + 4] = ports
        st[O['player_knights_played']:O['player_knights_played'] + 4] = [
            int(players[c].get('knightsPlayed', 0)) for c in order
        ]
        st[O['player_road_length']:O['player_road_length'] + 4] = [
            int(players[c].get('longestRoadLength', 0)) for c in order
        ]
        st[O['player_settlement_count']:O['player_settlement_count'] + 4] = [5 - n_settle[i] for i in range(4)]
        st[O['player_city_count']:O['player_city_count'] + 4] = [4 - n_city[i] for i in range(4)]
        st[O['player_road_count']:O['player_road_count'] + 4] = [15 - n_road[i] for i in range(4)]
        st[O['longest_road_owner']] = seat.get(lr_owner, no_p)
        st[O['largest_army_owner']] = seat.get(la_owner, no_p)
        st[O['dev_card_played']] = int(bool(view.get('playedDevCardThisTurn')))
        st[O['current_player']] = i_me if mode == 'respond' else i_cur
        st[O['discarding_player']] = i_me if kind == 'discardResources' else 0
        st[O['free_roads_remaining']] = int(pending.get('remaining') or 0) if kind == 'placeFreeRoad' else 0
        st[O['player_handsize']:O['player_handsize'] + 4] = [min(hs, 255) for hs in handsize]
        st[O['player_total_dev']:O['player_total_dev'] + 4] = [
            sum(dev_held) if i == i_me else int(players[c].get('devCardCount', 0)) for i, c in enumerate(order)
        ]
        st[O['player_vp_without_dev']:O['player_vp_without_dev'] + 4] = pvp
        owed = pending.get('players') or {} if kind == 'discardResources' else {}
        st[O['player_discard_remaining']:O['player_discard_remaining'] + 4] = [int(owed.get(c, 0)) for c in order]
        st[O['bank']:O['bank'] + 5] = _counts(view.get('bank'))

        remaining = int((view.get('devCardDeck') or {}).get('remaining', 0))
        played = [sum(int((players[c].get('playedDevCards') or {}).get(d, 0)) for c in order) for d in DEV]
        unseen = [max(STANDARD_DEV[k] - played[k] - dev_held[k], 0) for k in range(5)]
        st[O['dev_deck']:O['dev_deck'] + 5] = _apportion(unseen, remaining) if sum(unseen) else [0, 0, 0, 0, 0]

        if trade is not None:
            st[O['trade_give']:O['trade_give'] + 5] = _counts(trade['offering'])
            st[O['trade_want']:O['trade_want'] + 5] = _counts(trade['requesting'])
            proposer = seat[trade['proposer']]
            acc_set = trade.get('accepting') or ()
            rej_set = trade.get('rejected') or ()
            resp = 0
            for i, c in enumerate(order):
                v = 3 if i == proposer else (1 if c in acc_set else 2 if (c in rej_set or mode == 'confirm') else 0)
                resp |= v << (2 * i)
            st[O['trade_response']] = resp
            st[O['trade_proposer']] = proposer
            st[O['trade_turn_owner']] = i_cur
        else:
            st[O['trade_proposer']] = no_p
            st[O['trade_turn_owner']] = no_p

        o_rm = O['road_node_member']
        st[o_rm:o_rm + 32] = np.frombuffer(np.array(member, dtype=np.uint64).tobytes(), dtype=np.uint8)

        # Single gs_mask call updates action_mask in state AND returns unpacked bool[286].
        g._lib.lib.gs_mask(st.ctypes.data, g._board.ctypes.data, g._words.ctypes.data)
        o_am = O['action_mask']
        st[o_am:o_am + 40] = g._words.view(np.uint8)
        gs_legal = np.unpackbits(g._words.view(np.uint8), bitorder='little')[:NUM_ACTIONS].astype(bool)
        return i_me, seat, pvp_by_color, gs_legal

    def openhex_filter(self, g, view, me, legal, mode, trade):
        E = self.E
        legal = legal.copy()
        flag = int(g._state[g.O['flag']])
        if flag == E.FLAG_STEAL:
            targets = set((view.get('pendingAction') or {}).get('targets') or ())
            order = view['turnOrder']
            cur = order.index(view['currentPlayer'])
            for k in range(3):
                if order[(cur + k + 1) % 4] not in targets:
                    legal[STEAL + k] = False
        if legal[OPEN]:
            give = g._u8('trade_give', 5)
            want = g._u8('trade_want', 5)
            if any(give[r] and want[r] for r in range(5)):
                legal[OPEN] = False
            else:
                g_dict = {RES[r]: int(give[r]) for r in range(5) if give[r]}
                w_dict = {RES[r]: int(want[r]) for r in range(5) if want[r]}
                for t in view.get('trades') or ():
                    if t['proposer'] == me and t.get('counterTo') is None:
                        if ({r: n for r, n in t['offering'].items() if n} == g_dict
                                and {r: n for r, n in t['requesting'].items() if n} == w_dict):
                            legal[OPEN] = False
                            break
        if mode == 'turn' and (view.get('trades') or ()):
            if any(t['proposer'] == me for t in view['trades']):
                legal[GIVE:OPEN + 1] = False
        return legal

    def translate(self, g, a, view, bmap: BoardMap, me, seat, trade):
        E = self.E
        phase = int(g._state[g.O['phase']])
        flag = int(g._state[g.O['flag']])
        if a < CITY:
            return {'type': 'placeInitialSettlement' if phase != E.PHASE_MAIN else 'buildSettlement',
                    'vertex': bmap.vpoints[a]}
        if a < ROAD:
            return {'type': 'buildCity', 'vertex': bmap.vpoints[a - CITY]}
        if a < ROLL:
            kind = ('placeInitialRoad' if phase != E.PHASE_MAIN else 'placeFreeRoad' if flag == E.FLAG_PLACE_ROAD
                    else 'buildRoad')
            return {'type': kind, 'vertices': bmap.epoints_tbl[a - ROAD]}
        if a == ROLL:
            return {'type': 'rollDice'}
        if a == END:
            return {'type': 'endTurn'}
        if ROBBER <= a < STEAL:
            return {'type': 'moveRobber', 'location': bmap.hex_cube[a - ROBBER]}
        if STEAL <= a < BANK:
            order = view['turnOrder']
            return {'type': 'stealFromPlayer', 'target': order[(seat[view['currentPlayer']] + a - STEAL + 1) % 4]}
        if BANK <= a < BUY:
            give, get = divmod(a - BANK, 5)
            ports = int(g._state[g.O['player_ports'] + seat[me]])
            rate = 2 if ports & (1 << give) else 3 if ports & 32 else 4
            return {'type': 'tradeWithBank', 'offering': {RES[give]: rate}, 'requesting': {RES[get]: 1}}
        if a == BUY:
            return {'type': 'buyDevCard'}
        if a == RB:
            return {'type': 'playRoadBuilding'}
        if YOP <= a < MONO:
            r1, r2 = divmod(a - YOP, 5)
            return {'type': 'playYearOfPlenty', 'resources': [RES[r1], RES[r2]]}
        if MONO <= a < GIVE:
            return {'type': 'playMonopoly', 'resource': RES[a - MONO]}
        if a == OPEN:
            give = g._u8('trade_give', 5).tolist()
            want = g._u8('trade_want', 5).tolist()
            return {'type': 'proposeTrade',
                    'offering': {RES[r]: n for r, n in enumerate(give) if n},
                    'requesting': {RES[r]: n for r, n in enumerate(want) if n}}
        if a == ACCEPT:
            if trade.get('counterTo') is not None:
                return {'type': 'confirmTrade', 'tradeId': trade['tradeId']}
            return {'type': 'acceptTrade', 'tradeId': trade['tradeId']}
        if a == DECLINE:
            return {'type': 'rejectTrade', 'tradeId': trade['tradeId']}
        if CONFIRM <= a < CANCEL:
            return {'type': 'confirmTrade', 'tradeId': trade['tradeId'], 'partner': view['turnOrder'][a - CONFIRM]}
        if a == CANCEL and flag == E.FLAG_TRADE_PENDING:
            return {'type': 'cancelTrade', 'tradeId': trade['tradeId']}
        return None

    def _model_counter(self, g, hidden, trade, view, me, seat):
        if trade.get('counterTo') is not None or not g.legal_mask()[ACCEPT]:
            return None
        original = trade['offering']
        if sum(original.values()) >= int(g.handsize[seat[trade['proposer']]]):
            return None
        mask_ad = np.zeros(NUM_ACTIONS, dtype=bool)
        mask_ad[ACCEPT] = True
        mask_ad[DECLINE] = True
        for i, resource in enumerate(RES):
            if trade['requesting'].get(resource):
                continue
            requested = dict(original)
            requested[resource] = requested.get(resource, 0) + 1
            if any(t['proposer'] == me and t['offering'] == trade['requesting'] and t['requesting'] == requested
                   for t in view.get('trades') or ()):
                continue
            trial = g.copy()
            trial._state[trial.O['trade_give'] + i] += 1
            obs = trial.observation(seat[me])
            logits, _ = self.policy.logits(obs, hidden, mask_ad)
            if logits[ACCEPT] > logits[DECLINE]:
                return {'type': 'proposeTrade', 'counterTo': trade['tradeId'],
                        'offering': trade['requesting'], 'requesting': requested}
        return None

    def decide(self, seat_state: dict, view: dict, mode: str, trade: dict | None, me: str):
        """Play GoodSettler sub-steps in-process until one OpenHex action results."""
        started = time.perf_counter()
        bmap = seat_state['map']
        g = seat_state['game']
        rules = seat_state.get('rules')
        turn = (view.get('turnNumber'), view.get('currentPlayer'))
        if turn != seat_state['turn']:
            seat_state['turn'] = turn
            seat_state['compose'] = 0

        i_me, seat, pvp_by_color, gs_legal = self.mirror_into(
            g, view, bmap, me, mode=mode, trade=trade, compose_count=seat_state['compose'],
        )
        E = self.E
        hidden = seat_state['hidden']
        initial = hidden
        fallbacks = 0
        discard = [0, 0, 0, 0, 0]
        prev_action = None
        compose_delta = 0

        for step_idx in range(120):
            if step_idx > 0:
                gs_legal = g.compute_mask()
            oh_legal = self.openhex_filter(g, view, me, gs_legal, mode, trade)
            if rules is not None:
                legal = rules.filter(g, i_me, oh_legal)
                if rules.variant in ('build', 'uniform') and mode == 'respond' and pvp_by_color[trade['proposer']] >= 8:
                    legal[ACCEPT] = False
            else:
                legal = oh_legal

            obs = g.observation(i_me)
            if rules is not None and rules.variant == 'uniform':
                deck = obs[1037:1042]
                deck[:] = deck.mean()

            # Use exact mask-gated head pruning: if openhex_filter removed any action from gs_legal,
            # score gs_legal so exact fallback counting matches the reference worker; otherwise score legal.
            eval_mask = gs_legal if not np.array_equal(gs_legal, oh_legal) else legal
            logits, hidden = self.policy.logits(obs, hidden, eval_mask)

            if eval_mask is gs_legal and gs_legal.any():
                gs_idx = np.flatnonzero(gs_legal)
                raw = int(gs_idx[int(np.argmax(logits[gs_idx]))])
                if not oh_legal[raw]:
                    fallbacks += 1

            idx = np.flatnonzero(legal)
            if idx.size == 0:
                raise ValueError('no legal action')
            a = int(idx[int(np.argmax(logits[idx]))])

            if rules is not None:
                if not rules.admit(g, i_me, a)[0]:
                    legal[a] = False
                    idx = np.flatnonzero(legal)
                    if idx.size == 0:
                        raise ValueError('no legal action after rule refusal')
                    # If the refused action was the only one initially evaluated (impossible for TRADE_OPEN
                    # since END is always legal alongside OPEN), recompute on remaining legal moves.
                    a = int(idx[int(np.argmax(logits[idx]))])
                rules.observe(g, i_me, a)
                if a == DECLINE and rules.variant in ('online', 'build', 'uniform'):
                    proposal = (_build_counter(trade, view, me, pvp_by_color)
                                if rules.variant in ('build', 'uniform')
                                else self._model_counter(g, initial, trade, view, me, seat))
                    if proposal:
                        seat_state['hidden'] = hidden
                        seat_state['compose'] += compose_delta
                        return proposal, fallbacks, (time.perf_counter() - started) * 1000

            if GIVE <= a <= OPEN:
                compose_delta += 1

            if DISCARD <= a < ROBBER:
                discard[a - DISCARD] += 1
                g.step(a)
                if int(g._state[g.O['player_discard_remaining'] + i_me]) == 0:
                    seat_state['hidden'] = hidden
                    seat_state['compose'] += compose_delta
                    return ({'type': 'discardResources',
                             'resources': {RES[r]: n for r, n in enumerate(discard) if n}},
                            fallbacks, (time.perf_counter() - started) * 1000)
                prev_action = a
                continue
            if a == KNIGHT:
                if g.step(a):
                    g._state[g.O['phase']] = E.PHASE_MAIN
                    g._lib.lib.gs_mask(g._state.ctypes.data, g._board.ctypes.data, g._words.ctypes.data)
                    o_am = g.O['action_mask']
                    g._state[o_am:o_am + 40] = g._words.view(np.uint8)
                prev_action = a
                continue
            if ROBBER <= a < STEAL and prev_action == KNIGHT:
                seat_state['hidden'] = hidden
                seat_state['compose'] += compose_delta
                return ({'type': 'playKnight', 'location': bmap.hex_cube[a - ROBBER]},
                        fallbacks, (time.perf_counter() - started) * 1000)
            if GIVE <= a < OPEN or (a == CANCEL and int(g._state[g.O['flag']]) == E.FLAG_NONE):
                g.step(a)
                prev_action = a
                continue

            action = self.translate(g, a, view, bmap, me, seat, trade)
            seat_state['hidden'] = hidden
            seat_state['compose'] += compose_delta
            return action, fallbacks, (time.perf_counter() - started) * 1000

        raise RuntimeError('GoodSettler did not reach an OpenHex action within 120 sub-steps')


@functools.cache
def runtime(pid: int) -> AccelRuntime:
    return AccelRuntime()


class AccelSeat:
    """In-process OpenHex arena seat backed by ``AccelRuntime``."""

    def __init__(self, client, color, rt: AccelRuntime, online=None):
        self.online = online
        self.answered = set()
        self.client, self.color, self.rt = client, color, rt
        self.gid = uuid.uuid4().hex
        self.board = None
        self._state = None
        self.stats = {'errors': 0, 'decisions': 0, 'actions': 0, 'native_fallbacks': 0}
        self.poll_ms: list[float] = []
        self.upstream_ms: list[float] = []

    def _init_state(self):
        self.board = self.client.get_board(self.gid)['board']
        bmap = self.rt.make_board_map(self.board)
        rules = None
        if self.online:
            rules = self.rt.R.OnlineRules()
            rules.variant = self.online
        self._state = {
            'map': bmap,
            'game': self.rt.make_game(bmap),
            'hidden': self.rt.policy.initial(),
            'turn': None,
            'compose': 0,
            'rules': rules,
        }

    def step(self):
        reply = self.client.get_state(self.gid)
        if reply['game']['status'] != 'active':
            return 'over'
        state = reply['state']
        decision, offer = pending_decision(state, self.color, self.answered)
        if not decision:
            return 'waiting'
        if self._state is None:
            self._init_state()
        mode = 'respond' if offer else 'turn'
        if decision == 'actions':
            offer = next((t for t in state.get('trades') or () if t['proposer'] == self.color), None)
            if offer:
                mode = 'confirm'
        start = time.perf_counter()
        try:
            view = stock_goodsettler.request(
                self.gid, self.color, state, self.board, mode,
                offer['tradeId'] if offer else None,
            )['view']
            trade = None
            if offer is not None:
                tid = offer['tradeId']
                trade = next(t for t in view.get('trades') or () if t['tradeId'] == tid)
            action, fallbacks, upstream_ms = self.rt.decide(self._state, view, mode, trade, self.color)
            self.poll_ms.append((time.perf_counter() - start) * 1000)
            self.upstream_ms.append(upstream_ms)
            self.stats['decisions'] += 1
            self.stats['native_fallbacks'] += fallbacks
            outcome = self.client.submit_action(self.gid, action)
            if not outcome['success']:
                raise RuntimeError(f'GoodSettler {action} rejected: {outcome["error"]}')
        except Exception:
            self.stats['errors'] += 1
            raise
        self.stats['actions'] += 1
        if decision == 'trade_response':
            self.answered.add(offer['tradeId'])
        elif action['type'] == 'proposeTrade':
            self.client.sleep(1)
        return 'acted'

    def close(self):
        self._state = None

    def arena_diagnostics(self):
        return {**self.stats, 'runtime': self.rt.identity, 'poll_ms': self.poll_ms, 'upstream_ms': self.upstream_ms}


def make(*, client, color, seed, arg=None):
    if arg not in (None, 'online', 'rules', 'build', 'uniform'):
        raise ValueError('unknown GoodSettler option')
    return AccelSeat(client, color, runtime(os.getpid()), arg)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Build and verify the GoodSettler C++ Accelerate library.')
    parser.add_argument('--out', type=Path, default=DEFAULT_BUILD)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args(argv)
    if args.verify_only:
        _, receipt = verify(args.out)
    else:
        receipt = build(args.out)
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
