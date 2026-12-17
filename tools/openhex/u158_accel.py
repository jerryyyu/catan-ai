"""In-process FP32 Apple Accelerate / C++17 engine for JointModel (u158, width=64).

Eliminates PyTorch CPU overhead and the ~400 MB ``torch==2.15.0`` runtime dependency
for served and arena hybrid seats (Release 13, 14, 15, 16, and R16-VP+TO).

Build once (or automatically into ``DEFAULT_BUILD`` on first use):

    PYTHONPATH=src:. .venv/bin/python tools/openhex/u158_accel.py

Opt-in only: no production default, release pin, or ``hybrid_serving.DEPENDENCIES``
entry is modified.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
from dataclasses import replace
import fcntl
import functools
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import platform
import random
import subprocess
import sys
import tempfile

import numpy as np

from catan_ai.hybrid_serving import CHECKPOINTS, PICKER, PRIMARY, RELEASES
from catan_ai.unified_graph_features import (
    EDGE_START,
    EDGES,
    FEATURES,
    GLOBAL,
    HEXES,
    PLAYER_START,
    VERTEX_START,
)
from catan_ai.unified_history import HISTORY, VOCAB

ROOT = Path(__file__).resolve().parents[2]
CPP_SOURCE = Path(__file__).with_suffix('.cpp')
DEFAULT_BUILD = ROOT / 'runs/u158-accel-v1'
BINARY_NAME = 'libu158_accel.dylib' if platform.system() == 'Darwin' else 'libu158_accel.so'

N_NODES = GLOBAL + 1  # 150
WIDTH = 64
N_KINDS = 15
N_RES = 6
N_CARDS = 6
N_HEADS = 5
ACTION_COLS = 16

# Exact 51-tensor order expected by u158_accel_create in u158_accel.cpp.
def _layer_specs(prefix: str) -> tuple[tuple[str, tuple[int, ...]], ...]:
    return (
        (f'{prefix}.self_attn.in_proj_weight', (3 * WIDTH, WIDTH)),
        (f'{prefix}.self_attn.in_proj_bias', (3 * WIDTH,)),
        (f'{prefix}.self_attn.out_proj.weight', (WIDTH, WIDTH)),
        (f'{prefix}.self_attn.out_proj.bias', (WIDTH,)),
        (f'{prefix}.linear1.weight', (2 * WIDTH, WIDTH)),
        (f'{prefix}.linear1.bias', (2 * WIDTH,)),
        (f'{prefix}.linear2.weight', (WIDTH, 2 * WIDTH)),
        (f'{prefix}.linear2.bias', (WIDTH,)),
        (f'{prefix}.norm1.weight', (WIDTH,)),
        (f'{prefix}.norm1.bias', (WIDTH,)),
        (f'{prefix}.norm2.weight', (WIDTH,)),
        (f'{prefix}.norm2.bias', (WIDTH,)),
    )


TENSOR_SPECS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ('node_position', (N_NODES, WIDTH)),
    ('history_position', (HISTORY, WIDTH)),
    ('project.weight', (WIDTH, FEATURES)),
    ('project.bias', (WIDTH,)),
    ('kind.weight', (5, WIDTH)),
    ('history.weight', (VOCAB, WIDTH)),
    *_layer_specs('local.0'),
    *_layer_specs('local.1'),
    *_layer_specs('global_attention'),
    ('action_kind.weight', (N_KINDS, WIDTH)),
    ('resources.weight', (N_RES, WIDTH)),
    ('second_resource.weight', (N_RES, WIDTH)),
    ('card.weight', (N_CARDS, WIDTH)),
    ('bundle.weight', (WIDTH, 10)),
    ('policy.0.weight', (WIDTH, 2 * WIDTH)),
    ('policy.0.bias', (WIDTH,)),
    ('policy.2.weight', (N_HEADS, WIDTH)),
    ('policy.2.bias', (N_HEADS,)),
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
    """Query ``u158_accel_has_accelerate()`` in a short-lived subprocess (no lingering dlopen handle)."""
    out = subprocess.check_output(
        [
            sys.executable, '-I', '-c',
            'import ctypes, sys; lib = ctypes.CDLL(sys.argv[1]); '
            'lib.u158_accel_has_accelerate.restype = ctypes.c_int; '
            'print(lib.u158_accel_has_accelerate())',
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
        has_accel = _probe_binary_accelerate(staged_bin)
        receipt = {
            'schema': 'u158-accel-build-v1',
            'platform': platform.system(),
            'machine': platform.machine(),
            'binary': BINARY_NAME,
            'accelerate': has_accel,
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
    """Compile ``u158_accel.cpp`` into ``target`` and write a content-hashed ``build.json``."""
    target = Path(target)
    with _build_lock(target):
        return _build_unlocked(target)


def verify_build(target: Path = DEFAULT_BUILD) -> dict:
    """Verify ``target / build.json`` matches current sources and the compiled binary."""
    target = Path(target)
    receipt_path = target / 'build.json'
    if not receipt_path.exists():
        raise FileNotFoundError(f'missing u158 accel build receipt at {receipt_path}')
    receipt = json.loads(receipt_path.read_text())
    if receipt.get('schema') != 'u158-accel-build-v1':
        raise ValueError(f'unexpected build receipt schema {receipt.get("schema")!r}')
    if receipt.get('binary') != BINARY_NAME:
        raise ValueError(f'binary name mismatch: {receipt.get("binary")!r} != {BINARY_NAME!r}')
    binary = target / BINARY_NAME
    if not binary.exists():
        raise FileNotFoundError(f'missing compiled binary {binary}')
    if sha256(CPP_SOURCE.read_bytes()).hexdigest() != receipt.get('cpp_sha256'):
        raise ValueError('u158_accel.cpp changed since build')
    if sha256(Path(__file__).read_bytes()).hexdigest() != receipt.get('py_sha256'):
        raise ValueError('u158_accel.py changed since build')
    if sha256(binary.read_bytes()).hexdigest() != receipt.get('binary_sha256'):
        raise ValueError('u158 accel binary sha256 mismatch (tampered or corrupt)')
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
        raise ValueError('u158 accel binary changed before load')
    lib = ctypes.CDLL(binary_path)
    lib.u158_accel_has_accelerate.argtypes = []
    lib.u158_accel_has_accelerate.restype = ctypes.c_int

    lib.u158_accel_create.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.u158_accel_create.restype = ctypes.c_void_p

    lib.u158_accel_destroy.argtypes = [ctypes.c_void_p]
    lib.u158_accel_destroy.restype = None

    lib.u158_accel_clear_cache.argtypes = [ctypes.c_void_p]
    lib.u158_accel_clear_cache.restype = None

    lib.u158_accel_cache_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.u158_accel_cache_stats.restype = None

    lib.u158_accel_policy_log_probs.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.u158_accel_policy_log_probs.restype = ctypes.c_int

    lib.u158_accel_encode_all.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.u158_accel_encode_all.restype = ctypes.c_int
    return lib


def load_library(target: Path = DEFAULT_BUILD) -> tuple[ctypes.CDLL, dict]:
    """Ensure ``target`` is built and verified, then return ``(cdll, receipt)``."""
    target = Path(target)
    receipt = ensure_built(target)
    lib = _load_library_cached(str((target / BINARY_NAME).resolve()), receipt['binary_sha256'])
    return lib, receipt


# ---------------------------------------------------------------------------------------------
# Torch-free board topology & release weight loading
# ---------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def base_board_layout() -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, int], ...]]:
    """Torch-free copy of ``scripts.t13_policy_data.board_layout()``."""
    from catan_ai.engine import Game
    from catan_ai.unified_graph_features import topology

    return topology(Game.new(['a', 'b', 'c', 'd'], 0).board)


def adjacency_connected(layout) -> np.ndarray:
    """Return ``(150, 150)`` uint8 matrix where 1 means attended (exact inverse of ``unified_graph.adjacency``)."""
    tiles, edges = layout
    if len(tiles) != HEXES or len(edges) != EDGES:
        raise ValueError('expected the four-player base board')
    connected = np.eye(N_NODES, dtype=np.uint8)
    for tile, vertices in enumerate(tiles):
        for vertex in vertices:
            v = VERTEX_START + vertex
            connected[tile, v] = 1
            connected[v, tile] = 1
    for index, (first, second) in enumerate(edges):
        e = EDGE_START + index
        v1 = VERTEX_START + first
        v2 = VERTEX_START + second
        connected[e, v1] = connected[v1, e] = 1
        connected[e, v2] = connected[v2, e] = 1
        connected[v1, v2] = connected[v2, v1] = 1
    connected[GLOBAL, PLAYER_START:GLOBAL] = 1
    connected[PLAYER_START:GLOBAL, GLOBAL] = 1
    return connected


def _validate_weights(weights: dict[str, np.ndarray]) -> list[np.ndarray]:
    ordered: list[np.ndarray] = []
    for name, expected_shape in TENSOR_SPECS:
        if name not in weights:
            raise ValueError(f'missing u158 tensor {name!r}')
        arr = np.ascontiguousarray(weights[name], dtype=np.float32)
        if arr.shape != expected_shape:
            raise ValueError(f'tensor {name!r} shape {arr.shape} != expected {expected_shape}')
        if not np.isfinite(arr).all():
            raise ValueError(f'tensor {name!r} contains non-finite values')
        ordered.append(arr)
    return ordered


def load_weights_from_bytes(raw: bytes) -> dict[str, np.ndarray]:
    """Load and validate all required ``JointModel`` tensors from ``.npz`` bytes."""
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        missing = [name for name, _ in TENSOR_SPECS if name not in data.files]
        if missing:
            raise ValueError(f'missing u158 tensors: {missing[:5]}')
        return {name: np.ascontiguousarray(data[name], dtype=np.float32) for name, _ in TENSOR_SPECS}


@functools.lru_cache(maxsize=4)
def load_release_weights(name: str = PRIMARY, checkpoints_dir: str = str(CHECKPOINTS)) -> tuple[dict[str, np.ndarray], str]:
    """Verify pinned ``u158``/``field-172`` export digests (fail-closed) and return ``(weights, npz_sha256)``."""
    if name not in RELEASES:
        raise ValueError(f'unknown hybrid release {name!r}')
    stem, digest, meta_digest = RELEASES[name]
    cp = Path(checkpoints_dir)
    raw = (cp / f'{stem}.npz').read_bytes()
    meta = (cp / f'{stem}.meta.json').read_bytes()
    if (sha256(raw).hexdigest() != digest
            or sha256(meta).hexdigest() != meta_digest
            or json.loads(meta).get('npz_sha256') != digest):
        raise ValueError(f'{name}: release hash mismatch')
    return load_weights_from_bytes(raw), digest


# ---------------------------------------------------------------------------------------------
# Native wrapper with strict input validation
# ---------------------------------------------------------------------------------------------

class AccelJointModel:
    """In-process FP32 C++17 / Accelerate runner for ``JointModel`` (``u158``, width=64)."""

    def __init__(self, weights: dict[str, np.ndarray], *,
                 connected: np.ndarray | None = None,
                 build_dir: Path = DEFAULT_BUILD,
                 digest: str | None = None):
        ordered = _validate_weights(weights)
        if connected is None:
            connected = adjacency_connected(base_board_layout())
        else:
            connected = np.ascontiguousarray(connected, dtype=np.uint8)
            if connected.shape != (N_NODES, N_NODES):
                raise ValueError(f'connected mask shape {connected.shape} != {(N_NODES, N_NODES)}')
            if not np.all(connected.any(axis=1)):
                raise ValueError('connected mask has an isolated row')

        lib, receipt = load_library(build_dir)
        ptr_array = (ctypes.c_void_p * len(ordered))(*(a.ctypes.data for a in ordered))
        handle = lib.u158_accel_create(
            connected.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ptr_array,
        )
        if not handle:
            raise RuntimeError('u158_accel_create returned null handle')

        self._lib = lib
        self._handle = handle
        self._keepalive = (connected, ordered)
        self.receipt = receipt
        self.digest = digest
        self.has_accelerate = bool(lib.u158_accel_has_accelerate())

    @classmethod
    def from_npz(cls, npz_path: Path, *, build_dir: Path = DEFAULT_BUILD,
                 connected: np.ndarray | None = None) -> AccelJointModel:
        raw = Path(npz_path).read_bytes()
        return cls(load_weights_from_bytes(raw), connected=connected,
                   build_dir=build_dir, digest=sha256(raw).hexdigest())

    @classmethod
    def from_release(cls, name: str = PRIMARY, *, build_dir: Path = DEFAULT_BUILD,
                     checkpoints_dir: Path = CHECKPOINTS) -> AccelJointModel:
        weights, digest = load_release_weights(name, str(Path(checkpoints_dir).resolve()))
        return cls(weights, build_dir=build_dir, digest=digest)

    def close(self) -> None:
        handle = getattr(self, '_handle', None)
        if handle:
            self._lib.u158_accel_destroy(handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def clear_cache(self) -> None:
        if self._handle:
            self._lib.u158_accel_clear_cache(self._handle)

    def cache_stats(self) -> tuple[int, int]:
        if not self._handle:
            raise RuntimeError('AccelJointModel is closed')
        hits = ctypes.c_uint64(0)
        misses = ctypes.c_uint64(0)
        self._lib.u158_accel_cache_stats(self._handle, ctypes.byref(hits), ctypes.byref(misses))
        return int(hits.value), int(misses.value)

    @staticmethod
    def _validate_inputs(graph, history, actions=None) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        g = np.asarray(graph, dtype=np.float32)
        if g.ndim != 2 or g.shape != (N_NODES, FEATURES):
            raise ValueError(f'graph shape {g.shape} != {(N_NODES, FEATURES)}')
        if not np.isfinite(g).all():
            raise ValueError('graph contains non-finite values')
        g = np.ascontiguousarray(g, dtype=np.float32)

        h_raw = np.asarray(history)
        if h_raw.ndim != 1 or h_raw.shape != (HISTORY,):
            raise ValueError(f'history shape {h_raw.shape} != {(HISTORY,)}')
        if not np.issubdtype(h_raw.dtype, np.integer):
            raise ValueError(f'history dtype {h_raw.dtype} must be integer')
        if h_raw.min() < 0 or h_raw.max() >= VOCAB:
            raise ValueError('history token id out of [0, VOCAB) range')
        h = np.ascontiguousarray(h_raw, dtype=np.int32)

        if actions is None:
            return g, h, None

        a_raw = np.asarray(actions)
        if a_raw.ndim != 2 or a_raw.shape[1] != ACTION_COLS or a_raw.shape[0] < 1:
            raise ValueError(f'actions shape {a_raw.shape} must be (N>=1, {ACTION_COLS})')
        if not np.issubdtype(a_raw.dtype, np.integer):
            raise ValueError(f'actions dtype {a_raw.dtype} must be integer')
        # Bounds check all 6 categorical columns before native dispatch.
        bounds = (N_NODES, N_KINDS, N_RES, N_RES, N_CARDS, N_HEADS)
        for col, upper in enumerate(bounds):
            col_vals = a_raw[:, col]
            if col_vals.min() < 0 or col_vals.max() >= upper:
                raise ValueError(f'actions column {col} out of [0, {upper}) range')
        a = np.ascontiguousarray(a_raw, dtype=np.int32)
        return g, h, a

    def policy_log_probs(self, graph, history, actions) -> np.ndarray:
        """Return exact ``log_softmax(policy_logits)`` over ``actions`` (shape ``(N,)``, float32)."""
        if not self._handle:
            raise RuntimeError('AccelJointModel is closed')
        g, h, a = self._validate_inputs(graph, history, actions)
        assert a is not None
        n = int(a.shape[0])
        out = np.empty(n, dtype=np.float32)
        rc = self._lib.u158_accel_policy_log_probs(
            self._handle,
            g.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            h.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            n,
            a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f'u158_accel_policy_log_probs failed with code {rc}')
        return out

    def encode_all(self, graph, history) -> np.ndarray:
        """Return all 150 encoded node tokens (shape ``(150, 64)``, float32)."""
        if not self._handle:
            raise RuntimeError('AccelJointModel is closed')
        g, h, _ = self._validate_inputs(graph, history, None)
        out = np.empty((N_NODES, WIDTH), dtype=np.float32)
        rc = self._lib.u158_accel_encode_all(
            self._handle,
            g.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            h.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f'u158_accel_encode_all failed with code {rc}')
        return out


# ---------------------------------------------------------------------------------------------
# Torch-free ServingPlanner, attach helper, and opt-in arena seats
# ---------------------------------------------------------------------------------------------

def model_scores(engine: AccelJointModel, view, options, offer=None, *, encoder=None) -> list[float]:
    """Drop-in torch-free replacement for ``scripts.joint_beam.model_scores``."""
    from scripts.joint_inputs import joint_inputs

    inputs = joint_inputs(view, candidates=options, settlement_offer=offer, encoder=encoder)
    if not inputs['actions']:
        raise ValueError('empty action candidates')
    return engine.policy_log_probs(inputs['graph'], inputs['history'], inputs['actions']).tolist()


def _screened_context(view):
    if view.phase in ('setup_settlement', 'setup_road') or view.setup_index == 0:
        return view
    return replace(view, setup_index=0)


def _first_action(seq):
    return seq[0] if seq else {'type': 'end_turn'}


def _adjust(scored, moves, scores, cfg):
    if len(moves) != len(scores) or not all(map(math.isfinite, scores)):
        raise ValueError('invalid policy scores')
    if not scored:
        return []
    priors = [scores[moves.index(_first_action(seq))] for seq, _, _ in scored]
    peak = max(priors)
    return [(seq, value - min(cfg['max_penalty'], cfg['prior_weight'] * (peak - prior)), world)
            for (seq, value, world), prior in zip(scored, priors, strict=True)]


def _eligible(action):
    from scripts.joint_beam import predictable

    return predictable(action) or action['type'] == 'buy_development'


def _union_paths(view, base, history, scorer, rank, width, depth):
    from scripts.joint_beam import continuations

    def policy(obs, moves):
        context = replace(obs, events=history + obs.events[len(view.events):])
        return rank(context, moves)

    moves = [a for a in view.actions if _eligible(a)]
    if not moves:
        return base
    scores = policy(view, moves)
    _, extra, _ = continuations(view, moves, scores, policy, scorer, width, depth)
    result = list(base)
    for plan in extra:
        if plan and plan not in result:
            result.append(plan)
    return result


def _make_accel_serving_planner_class():
    from catan_ai.openhex_tuned import OpenHexTunedP1T12sPlanner
    from scripts.joint_inputs import BoardEncoder

    class AccelServingPlanner(OpenHexTunedP1T12sPlanner):
        """Torch-free exact equivalent of ``scripts.joint_rank.ServingPlanner`` backed by ``AccelJointModel``."""

        E = T = True
        A = False
        ranking = True
        prior = None

        def __init__(self, rng, model: AccelJointModel, cfg: dict, read_history=None):
            super().__init__(rng)
            self.model = model
            self.cfg = cfg
            self.read_history = read_history
            self.enabled = True
            self._board_encoder = BoardEncoder()

        def admission_identity(self):
            ident = super().admission_identity()
            ident.update(
                u158_backend='accel-fp32',
                u158_accelerate=self.model.has_accelerate,
                u158_binary_sha256=self.model.receipt['binary_sha256'],
            )
            return ident

        def _prior_scores(self, context, moves):
            return model_scores(self.model, _screened_context(context), moves, encoder=self._board_encoder)

        def _beam_scores(self, obs, moves):
            return model_scores(self.model, _screened_context(obs), moves, encoder=self._board_encoder)

        def _openhex_sequences(self, view, seat):
            base = super()._openhex_sequences(view, seat)
            if not self.enabled:
                return base
            return self._extend(view, base)

        def _extend(self, view, base):
            history = view.events if self.read_history is None else self.read_history()
            return _union_paths(view, base, history, self, self._beam_scores, self.cfg['width'], self.cfg['depth'])

        def _pick(self, view, seat, fixed=True):
            if not fixed or not self.ranking:
                return super()._pick(view, seat, fixed)
            context = view if self.read_history is None else replace(view, events=self.read_history())
            self.prior = (view.actions, self._prior_scores(context, view.actions))
            try:
                return super()._pick(view, seat, fixed)
            finally:
                self.prior = None

        def _argmax(self, scored):
            if self.prior is not None:
                scored = _adjust(scored, *self.prior, self.cfg)
            return super()._argmax(scored)

    return AccelServingPlanner


@functools.lru_cache(maxsize=1)
def accel_serving_planner_class():
    return _make_accel_serving_planner_class()


@functools.lru_cache(maxsize=8)
def _accel_devcard_class(switches: str):
    from catan_ai.devcard_planner import SWITCHES, DevCardMixin

    flags = {k: False for k in SWITCHES}
    if switches and switches != 'off':
        for part in switches.split('+'):
            if part not in flags:
                raise ValueError(f'unknown devcard switch {part!r}')
            flags[part] = True
    base = accel_serving_planner_class()
    return type(f'AccelDevCard_{switches.replace("+", "_")}', (DevCardMixin, base), flags)


def make_accel_hybrid(name: str = PRIMARY, rng=None, read_history=None, *,
                      build_dir: Path = DEFAULT_BUILD):
    """Torch-free drop-in replacement for ``catan_ai.hybrid_serving.make_hybrid``."""
    engine = AccelJointModel.from_release(name, build_dir=build_dir)
    cls = accel_serving_planner_class()
    bot = cls(rng if rng is not None else random.Random(0), engine, PICKER.copy(), read_history)
    bot.joint_sha256 = engine.digest
    return bot


def make_accel_devcard(switches: str = 'D1+D2', rng=None, *,
                       base_name: str = PRIMARY, read_history=None,
                       build_dir: Path = DEFAULT_BUILD):
    """Torch-free drop-in replacement for ``catan_ai.devcard_planner.make`` (Release 14 base)."""
    from catan_ai.local_checkpoint import select_parameter_checkpoint

    select_parameter_checkpoint()
    engine = AccelJointModel.from_release(base_name, build_dir=build_dir)
    cls = _accel_devcard_class(switches)
    bot = cls(rng if rng is not None else random.Random(0), engine, PICKER.copy(), read_history)
    bot.joint_sha256 = engine.digest
    return bot


_DIGEST_TO_RELEASE: dict[str, str] = {digest: name for name, (_, digest, _) in RELEASES.items()}


def attach_u158_accel(bot, engine: AccelJointModel | None = None, *,
                      release: str | None = None, build_dir: Path = DEFAULT_BUILD):
    """Replace ``_prior_scores`` / ``_beam_scores`` on an existing hybrid planner in place.

    Fail-closed on checkpoint identity: resolves ``release`` from ``bot.joint_sha256`` when
    omitted, and rejects missing or conflicting ``bot.joint_sha256`` / ``release`` /
    ``engine.digest`` before mutating ``bot``. Also records the attached backend in
    ``bot.admission_identity()``.
    """
    from scripts.joint_inputs import BoardEncoder

    bot_digest = getattr(bot, 'joint_sha256', None)
    if not isinstance(bot_digest, str) or not bot_digest:
        raise ValueError('attach_u158_accel requires bot.joint_sha256 to match checkpoint identity')

    if release is not None:
        if release not in RELEASES:
            raise ValueError(f'unknown hybrid release {release!r}')
        expected_digest = RELEASES[release][1]
        if expected_digest != bot_digest:
            raise ValueError(
                f'release {release!r} digest {expected_digest[:12]} does not match bot.joint_sha256 {bot_digest[:12]}'
            )

    if engine is None:
        resolved_release = release if release is not None else _DIGEST_TO_RELEASE.get(bot_digest)
        if resolved_release is None:
            raise ValueError(f'unknown bot.joint_sha256 {bot_digest[:12]}; supply matching engine explicitly')
        engine = AccelJointModel.from_release(resolved_release, build_dir=build_dir)
    else:
        if not isinstance(engine.digest, str) or not engine.digest:
            raise ValueError('attach_u158_accel requires engine.digest to verify checkpoint identity')
        if engine.digest != bot_digest:
            raise ValueError(
                f'engine.digest {engine.digest[:12]} does not match bot.joint_sha256 {bot_digest[:12]}'
            )

    encoder = BoardEncoder()
    bot.model = engine
    bot._board_encoder = encoder

    def _accel_scores(obs, moves):
        return model_scores(engine, _screened_context(obs), moves, encoder=encoder)

    bot._prior_scores = _accel_scores
    bot._beam_scores = _accel_scores

    orig_admission = getattr(bot, '_u158_accel_orig_admission', None)
    if orig_admission is None:
        orig_admission = getattr(bot, 'admission_identity', None)
        if callable(orig_admission):
            bot._u158_accel_orig_admission = orig_admission

    def _admission_identity():
        ident = dict(orig_admission()) if callable(orig_admission) else {}
        ident.update(
            u158_backend='accel-fp32',
            u158_accelerate=engine.has_accelerate,
            u158_binary_sha256=engine.receipt['binary_sha256'],
        )
        return ident

    bot.admission_identity = _admission_identity
    return bot


def make_r14_accel_seat(*, client, color, seed, arg='checkpoints/u158', counting: bool = True,
                        build_dir: Path = DEFAULT_BUILD):
    """Opt-in torch-free arena seat for Release 14 (``planner_hybrid_158k_d12`` + ``CountedBridge``)."""
    from tools.openhex.decide_counted import R14_POLICY, R14_STEM, policy_seat

    if arg not in ('', R14_STEM):
        raise ValueError(f'make_r14_accel_seat takes {R14_STEM!r} (or empty), not {arg!r}')
    ensure_built(build_dir)
    load_release_weights(PRIMARY)

    def factory(derived_seed):
        return make_accel_devcard('D1+D2', random.Random(derived_seed), build_dir=build_dir)

    return policy_seat(R14_POLICY, client=client, color=color, seed=seed, counting=counting, factory=factory)


def _make_swapped_accel_planner(stem: str, rng, *, trade_answer_arm: str | None = None,
                                dtype: str | None = None, build_dir: Path = DEFAULT_BUILD):
    from catan_ai.arena_tiles import attest, bound_dtype
    from catan_ai.local_checkpoint import select_parameter_checkpoint
    from catan_ai.tiles_value import use_tiles_dtype
    from scripts.value_swap_seat import load_net, verify

    select_parameter_checkpoint()

    def _build():
        arm = verify(stem)
        bot = make_accel_devcard('D1+D2', rng, build_dir=build_dir)
        if trade_answer_arm is not None:
            from scripts.trade_answers_r15 import attach
            attach(bot, trade_answer_arm)
        bot.net = load_net(stem)
        bot.VALUE_ARM = arm
        return bot

    if dtype is not None:
        with use_tiles_dtype(dtype):
            return _build()
    bound = bound_dtype()
    if bound is None:
        return _build()
    with use_tiles_dtype(bound):
        return attest(_build())


def make_r15_accel_seat(*, client, color, seed, arg='checkpoints/value-t15c',
                        counting: bool = True, build_dir: Path = DEFAULT_BUILD):
    """Opt-in torch-free arena seat for Release 15 (R14 + pinned swapped value net)."""
    from tools.openhex.decide_counted import R14_POLICY, policy_seat

    _make_swapped_accel_planner(arg, random.Random(0), build_dir=build_dir)

    def factory(derived_seed):
        return _make_swapped_accel_planner(arg, random.Random(derived_seed), build_dir=build_dir)

    return policy_seat(R14_POLICY, client=client, color=color, seed=seed, counting=counting, factory=factory)


def make_r16_accel_seat(*, client, color, seed, arg='checkpoints/value-t15c',
                        counting: bool = True, build_dir: Path = DEFAULT_BUILD):
    """Opt-in torch-free arena seat for Release 16 (R15 + value-net trade answers)."""
    from tools.openhex.decide_counted import R14_POLICY, policy_seat

    _make_swapped_accel_planner(arg, random.Random(0), trade_answer_arm='value', build_dir=build_dir)

    def factory(derived_seed):
        return _make_swapped_accel_planner(arg, random.Random(derived_seed),
                                           trade_answer_arm='value', build_dir=build_dir)

    return policy_seat(R14_POLICY, client=client, color=color, seed=seed, counting=counting, factory=factory)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Build and verify the u158 C++17 / Accelerate engine.')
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
