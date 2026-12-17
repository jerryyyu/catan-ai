"""Batched GoodSettler client, arena plugin seat, and in-worker interleaved game runner.

Pairs with ``tools/openhex/goodsettler_mps_server.py`` (Clean-MPS GPU or CPU batched inference over
a binary Unix domain socket) and also accepts any ``forward_batch(obs, hidden)`` backend (including
in-process synthetic backends in CI tests).

Two batching modes are supported without changing ``arena.py`` or ``goodsettler_worker.py``:
  1. **Cross-worker dynamic batching** (drop-in arena plugin):
     Launch ``goodsettler_mps_server.py --sock /tmp/gs.sock``, set ``GOODSETTLER_MPS_SOCK=/tmp/gs.sock``
     and pass ``plugin:tools.openhex.goodsettler_batch:make:uniform`` to ``openhex_arena.py``.
     Multiple arena workers share one GPU server that coalesces requests into MPS batches.
  2. **In-worker interleaved multi-game batching** (``play_games_batched``):
     Advances ``K`` ``LocalTable`` games concurrently in waves, flushing one ``forward_batch`` call
     per wave (``B <= K``) to saturate Apple Silicon MPS even from a single Python process.
"""
from __future__ import annotations

import atexit
from contextlib import contextmanager
import functools
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
import socket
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
SERVER_SCRIPT = Path(__file__).resolve().with_name('goodsettler_mps_server.py')

SOURCE_COMMIT = '4242928e2deba104fbcba6a7f01c069d6bb9ec54'
CONFIG_SHA256 = 'f1ebb4b77bf265d2b076b63fabc534e8421b8701242641ded4c5330a8bc9e220'
WEIGHTS_SHA256 = '3750c35be178cdac7cd15d375d4a4477984f6f597a85174d85b68bffc8e85c07'

OBS_DIM = 1084
GRU_HIDDEN = 256
NUM_ACTIONS = 286

OP_PROBE = 1
OP_FORWARD = 2
OP_SHUTDOWN = 3

REQ_HDR = struct.Struct('<IIII')
REP_HDR = struct.Struct('<III')

RES = ('brick', 'wood', 'sheep', 'wheat', 'ore')
TERRAIN = {'hills': 0, 'forest': 1, 'pasture': 2, 'fields': 3, 'mountains': 4, 'desert': 5}
DEV = ('knight', 'victoryPoint', 'roadBuilding', 'yearOfPlenty', 'monopoly')
STANDARD_DEV = (14, 5, 2, 2, 2)
S3 = math.sqrt(3)

SETTLE, CITY, ROAD, ROLL, END, DISCARD, ROBBER, STEAL, BANK = 0, 54, 108, 180, 181, 182, 187, 206, 210
BUY, KNIGHT, RB, YOP, MONO, GIVE, WANT, OPEN, ACCEPT, DECLINE, CONFIRM, CANCEL = (
    235, 236, 237, 238, 263, 268, 273, 278, 279, 280, 281, 285
)

VALID_OPTIONS = (None, 'online', 'rules', 'build', 'uniform')


# ---------------------------------------------------------------------------------------------
# Binary Unix-domain socket client & server lifecycle helper
# ---------------------------------------------------------------------------------------------

def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        chunk = sock.recv_into(view[got:], n - got)
        if chunk == 0:
            raise EOFError(f'inference server closed connection ({got}/{n} bytes received)')
        got += chunk
    return bytes(buf)


class MPSBatchClient:
    """Persistent binary Unix-domain socket client for ``goodsettler_mps_server.py``."""

    def __init__(
        self,
        sock_path: Path | str | None,
        timeout_s: float = 60.0,
        *,
        sock: socket.socket | None = None,
    ):
        self.sock_path = Path(sock_path) if sock_path is not None else None
        self.timeout_s = timeout_s
        self._sock: socket.socket | None = sock
        self._next_req_id = 0
        self._expected_identity: dict | None = None
        if self._sock is None:
            if self.sock_path is None:
                raise ValueError('either sock_path or sock must be provided')
            self._connect()
        else:
            self._sock.settimeout(self.timeout_s)
        atexit.register(self.close)

    def _next_id(self) -> int:
        req_id = (getattr(self, '_next_req_id', 0) + 1) & 0xFFFFFFFF
        if req_id == 0:
            req_id = 1
        self._next_req_id = req_id
        return req_id

    def _connect(self) -> None:
        if self.sock_path is None:
            raise ConnectionError('inference client stream invalidated and cannot reconnect')
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout_s)
        sock.connect(str(self.sock_path))
        self._sock = sock
        expected = getattr(self, '_expected_identity', None)
        if expected is not None:
            got = self._probe_on(sock)
            if got != expected:
                self.close()
                raise RuntimeError('inference server identity changed across reconnect')

    def _ensure(self) -> socket.socket:
        if self._sock is None:
            self._connect()
        assert self._sock is not None
        return self._sock

    def initial(self) -> np.ndarray:
        return np.zeros((1, GRU_HIDDEN), dtype=np.float32)

    def _probe_on(self, sock: socket.socket) -> dict:
        req_id = self._next_id()
        try:
            sock.sendall(REQ_HDR.pack(OP_PROBE, 0, 0, req_id))
            status, nbytes, rep_id = REP_HDR.unpack(_recv_exact(sock, REP_HDR.size))
            if rep_id != req_id:
                raise RuntimeError(f'server probe req_id mismatch: got {rep_id}, expected {req_id}')
            payload = _recv_exact(sock, nbytes)
            if status != 0:
                raise RuntimeError(f'server probe failed: {payload.decode("utf-8", "replace")}')
            return json.loads(payload.decode('utf-8'))
        except BaseException:
            self.close()
            raise

    def probe(self) -> dict:
        sock = self._ensure()
        ident = self._probe_on(sock)
        expected = getattr(self, '_expected_identity', None)
        if expected is None:
            self._expected_identity = ident
        elif ident != expected:
            self.close()
            raise RuntimeError('inference server identity changed')
        return ident

    def forward_batch(
        self,
        obs: np.ndarray,
        hidden: np.ndarray,
        legal_masks: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        obs_c = np.ascontiguousarray(obs, dtype=np.float32)
        h_c = np.ascontiguousarray(hidden, dtype=np.float32)
        if obs_c.ndim != 2 or obs_c.shape[0] < 1 or obs_c.shape[1] != OBS_DIM:
            raise ValueError(f'bad batch obs shape {obs_c.shape}, expected (B>=1, {OBS_DIM})')
        b_sz = obs_c.shape[0]
        if h_c.ndim != 2 or h_c.shape != (b_sz, GRU_HIDDEN):
            raise ValueError(f'bad batch hidden shape {h_c.shape}, expected ({b_sz}, {GRU_HIDDEN})')
        if legal_masks is not None:
            m_c = np.ascontiguousarray(legal_masks, dtype=np.uint8)
            if m_c.ndim != 2 or m_c.shape != (b_sz, NUM_ACTIONS):
                raise ValueError(f'bad legal_masks shape {m_c.shape}, expected ({b_sz}, {NUM_ACTIONS})')
        sock = self._ensure()
        req_id = self._next_id()
        try:
            sock.sendall(REQ_HDR.pack(OP_FORWARD, b_sz, 0, req_id) + obs_c.tobytes() + h_c.tobytes())
            status, out_val, rep_id = REP_HDR.unpack(_recv_exact(sock, REP_HDR.size))
            if rep_id != req_id:
                raise RuntimeError(f'server reply req_id mismatch: got {rep_id}, expected {req_id}')
            if status != 0:
                msg = _recv_exact(sock, out_val).decode('utf-8', 'replace')
                raise RuntimeError(f'server forward failed: {msg}')
            if out_val != b_sz:
                raise RuntimeError(f'server replied with batch size {out_val}, expected {b_sz}')
            n_logits = b_sz * NUM_ACTIONS * 4
            n_h = b_sz * GRU_HIDDEN * 4
            raw = _recv_exact(sock, n_logits + n_h)
            logits = np.frombuffer(raw, dtype=np.float32, count=b_sz * NUM_ACTIONS, offset=0).reshape(b_sz, NUM_ACTIONS).copy()
            h_out = np.frombuffer(raw, dtype=np.float32, count=b_sz * GRU_HIDDEN, offset=n_logits).reshape(b_sz, GRU_HIDDEN).copy()
            return logits, h_out
        except BaseException:
            self.close()
            raise

    def logits(
        self,
        obs: np.ndarray,
        hidden: np.ndarray,
        legal_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        obs_c = np.ascontiguousarray(obs, dtype=np.float32)
        if obs_c.shape != (OBS_DIM,):
            raise ValueError(f'bad obs shape {obs_c.shape}, expected ({OBS_DIM},)')
        h_c = np.ascontiguousarray(hidden, dtype=np.float32)
        if h_c.shape == (GRU_HIDDEN,):
            h_c = h_c[None, :]
        elif h_c.shape != (1, GRU_HIDDEN):
            raise ValueError(f'bad hidden shape {h_c.shape}, expected (1, {GRU_HIDDEN}) or ({GRU_HIDDEN},)')
        m_b = None
        if legal_mask is not None:
            m_c = np.ascontiguousarray(legal_mask, dtype=np.uint8)
            if m_c.shape != (NUM_ACTIONS,):
                raise ValueError(f'bad legal_mask shape {m_c.shape}, expected ({NUM_ACTIONS},)')
            m_b = m_c[None, :]
        logits_b, h_b = self.forward_batch(obs_c[None, :], h_c, m_b)
        return logits_b[0], h_b

    def shutdown(self) -> None:
        if self._sock is None:
            return
        try:
            req_id = self._next_id()
            self._sock.sendall(REQ_HDR.pack(OP_SHUTDOWN, 0, 0, req_id))
            REP_HDR.unpack(_recv_exact(self._sock, REP_HDR.size))
        except OSError:
            pass
        finally:
            self.close()

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def __enter__(self) -> MPSBatchClient:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


@contextmanager
def start_server(
    *,
    sock_path: Path | None = None,
    home: Path = HOME,
    device: str = 'auto',
    dtype: str = 'fp32',
    max_batch: int = 128,
    coalesce_ms: float = 0.5,
    timeout_s: float = 45.0,
):
    """Launch ``goodsettler_mps_server.py`` in the pinned GoodSettler venv and yield ``(sock_path, identity)``."""
    py = home / '.venv/bin/python'
    if not py.exists():
        raise FileNotFoundError(f'GoodSettler venv python not found at {py}')
    tmp_dir = None
    if sock_path is None:
        tmp_dir = tempfile.TemporaryDirectory(prefix='gs-mps-')
        sock_path = Path(tmp_dir.name) / 'gs.sock'
    else:
        sock_path = Path(sock_path)
        if sock_path.exists() or sock_path.is_symlink():
            raise FileExistsError(f'refusing to start over existing path {sock_path}')

    instance_token = uuid.uuid4().hex
    env = dict(os.environ)
    env.update(
        HF_HUB_OFFLINE='1',
        OMP_NUM_THREADS='1',
        MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',
        VECLIB_MAXIMUM_THREADS='1',
    )
    env.pop('GOODSETTLER_ENGINE_LIB', None)
    proc = subprocess.Popen(
        [
            str(py), '-I', '-u', str(SERVER_SCRIPT),
            '--sock', str(sock_path),
            '--home', str(home),
            '--device', device,
            '--dtype', dtype,
            '--max-batch', str(max_batch),
            '--coalesce-ms', str(coalesce_ms),
            '--instance-token', instance_token,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    deadline = time.perf_counter() + timeout_s
    identity = None
    owned = False
    try:
        while time.perf_counter() < deadline:
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=2)
                raise RuntimeError(f'goodsettler_mps_server exited ({proc.returncode}): {err or out}')
            if sock_path.exists():
                try:
                    with MPSBatchClient(sock_path, timeout_s=10.0) as client:
                        cand = client.probe()
                    if cand.get('pid') == proc.pid and cand.get('instance_token') == instance_token:
                        identity = cand
                        owned = True
                        break
                except (OSError, RuntimeError, EOFError):
                    pass
            time.sleep(0.05)
        if not owned or identity is None:
            proc.terminate()
            out, err = proc.communicate(timeout=5)
            raise TimeoutError(
                f'goodsettler_mps_server (pid={proc.pid}) did not bind and pass ownership probe within {timeout_s}s: '
                f'{err or out}'
            )
        yield sock_path, identity
    finally:
        if proc.poll() is None:
            if owned:
                try:
                    with MPSBatchClient(sock_path, timeout_s=5.0) as client:
                        cand = client.probe()
                        if cand.get('pid') == proc.pid and cand.get('instance_token') == instance_token:
                            client.shutdown()
                except (OSError, RuntimeError, EOFError):
                    pass
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
        if tmp_dir is not None:
            tmp_dir.cleanup()


# ---------------------------------------------------------------------------------------------
# Pinned torch-free GoodSettler mirror + split step/wave engine
# ---------------------------------------------------------------------------------------------

def _verify_goodsettler_home(home: Path) -> Path:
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
    return libs[0]


def _import_pinned_pure(home: Path):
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


class BatchRuntime:
    """Torch-free GoodSettler mirror paired with a ``forward_batch`` inference backend."""

    def __init__(self, policy, *, home: Path = HOME, identity: dict | None = None):
        engine_so = _verify_goodsettler_home(home)
        os.environ['GOODSETTLER_ENGINE_LIB'] = str(engine_so)
        self.T, self.E, self.R = _import_pinned_pure(home)
        self.policy = policy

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

        if identity is not None:
            self.identity = dict(identity)
        elif hasattr(policy, 'probe'):
            self.identity = policy.probe()
        else:
            self.identity = {'backend': type(policy).__name__}
        self.identity['client_engine_sha256'] = sha256(engine_so.read_bytes()).hexdigest()

    def make_board_map(self, board: dict) -> BoardMap:
        return BoardMap(board, self.gs_hex, self.gs_node, self.gs_edge, self.gs_port, self.T.EDGE_TO_NODE)

    def make_game(self, bmap: BoardMap):
        return self.E.Game.from_bytes(bytes(384), bmap.layout)

    def mirror_into(self, g, view, bmap: BoardMap, me: str, *, mode='turn', trade=None, compose_count=0):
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
        candidates = []
        obs_list = []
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
            obs_list.append(trial.observation(seat[me]))
            candidates.append(requested)
        if not obs_list:
            return None
        obs_b = np.stack(obs_list, axis=0)
        h_b = np.repeat(hidden, len(obs_list), axis=0)
        logits_b, _ = self.policy.forward_batch(obs_b, h_b)
        for idx, requested in enumerate(candidates):
            if logits_b[idx, ACCEPT] > logits_b[idx, DECLINE]:
                return {'type': 'proposeTrade', 'counterTo': trade['tradeId'],
                        'offering': trade['requesting'], 'requesting': requested}
        return None


class BatchSeat:
    """OpenHex arena seat supporting both synchronous ``step()`` and wave-batched ``prepare_step()``/``finish_eval()``."""

    def __init__(self, client, color, rt: BatchRuntime, online=None):
        self.online = online
        self.answered = set()
        self.client, self.color, self.rt = client, color, rt
        self.gid = uuid.uuid4().hex
        self.board = None
        self._state = None
        self._pending = None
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

    def _next_obs_and_masks(self, p: dict):
        g = self._state['game']
        rules = self._state.get('rules')
        if p['step_idx'] > 0:
            gs_legal = g.compute_mask()
        else:
            gs_legal = p['gs_legal']
        oh_legal = self.rt.openhex_filter(g, p['view'], self.color, gs_legal, p['mode'], p['trade'])
        if rules is not None:
            legal = rules.filter(g, p['i_me'], oh_legal)
            if rules.variant in ('build', 'uniform') and p['mode'] == 'respond' and p['pvp'][p['trade']['proposer']] >= 8:
                legal[ACCEPT] = False
        else:
            legal = oh_legal
        obs = g.observation(p['i_me'])
        if rules is not None and rules.variant == 'uniform':
            deck = obs[1037:1042]
            deck[:] = deck.mean()
        p['gs_legal'] = gs_legal
        p['oh_legal'] = oh_legal
        p['legal'] = legal
        eval_mask = gs_legal if not np.array_equal(gs_legal, oh_legal) else legal
        return ('eval', obs, p['hidden'][0], eval_mask)

    def prepare_step(self):
        """Begin one seat step; returns ``('done', status)`` or ``('eval', obs[1084], h[256], eval_mask[286])``."""
        reply = self.client.get_state(self.gid)
        if reply['game']['status'] != 'active':
            return ('done', 'over')
        state = reply['state']
        decision, offer = pending_decision(state, self.color, self.answered)
        if not decision:
            return ('done', 'waiting')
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

            turn = (view.get('turnNumber'), view.get('currentPlayer'))
            if turn != self._state['turn']:
                self._state['turn'] = turn
                self._state['compose'] = 0

            up_start = time.perf_counter()
            i_me, seat, pvp, gs_legal = self.rt.mirror_into(
                self._state['game'], view, self._state['map'], self.color,
                mode=mode, trade=trade, compose_count=self._state['compose'],
            )
            p = {
                'start': start,
                'up_start': up_start,
                'decision': decision,
                'offer': offer,
                'mode': mode,
                'view': view,
                'trade': trade,
                'i_me': i_me,
                'seat': seat,
                'pvp': pvp,
                'gs_legal': gs_legal,
                'hidden': self._state['hidden'],
                'initial': self._state['hidden'],
                'fallbacks': 0,
                'discard': [0, 0, 0, 0, 0],
                'prev_action': None,
                'compose_delta': 0,
                'step_idx': 0,
            }
            self._pending = p
            return self._next_obs_and_masks(p)
        except Exception:
            self._pending = None
            self.stats['errors'] += 1
            raise

    def _finish_action(self, p: dict, action: dict):
        self._state['hidden'] = p['hidden']
        self._state['compose'] += p['compose_delta']
        upstream_ms = (time.perf_counter() - p['up_start']) * 1000
        self.poll_ms.append((time.perf_counter() - p['start']) * 1000)
        self.upstream_ms.append(upstream_ms)
        self.stats['decisions'] += 1
        self.stats['native_fallbacks'] += p['fallbacks']
        self._pending = None
        outcome = self.client.submit_action(self.gid, action)
        if not outcome['success']:
            raise RuntimeError(f'GoodSettler {action} rejected: {outcome["error"]}')
        self.stats['actions'] += 1
        if p['decision'] == 'trade_response':
            self.answered.add(p['offer']['tradeId'])
        elif action['type'] == 'proposeTrade':
            self.client.sleep(1)
        return ('done', 'acted')

    def finish_eval(self, logits: np.ndarray, h_next: np.ndarray):
        """Consume one model evaluation; returns ``('done', 'acted')`` or another ``('eval', ...)``."""
        p = self._pending
        if p is None:
            raise RuntimeError('finish_eval called with no pending step')
        try:
            g = self._state['game']
            E = self.rt.E
            rules = self._state.get('rules')
            p['hidden'] = h_next.reshape(1, GRU_HIDDEN)

            gs_legal = p['gs_legal']
            oh_legal = p['oh_legal']
            legal = p['legal']
            if gs_legal.any():
                gs_idx = np.flatnonzero(gs_legal)
                raw = int(gs_idx[int(np.argmax(logits[gs_idx]))])
                if not oh_legal[raw]:
                    p['fallbacks'] += 1

            idx = np.flatnonzero(legal)
            if idx.size == 0:
                raise ValueError('no legal action')
            a = int(idx[int(np.argmax(logits[idx]))])

            if rules is not None:
                if not rules.admit(g, p['i_me'], a)[0]:
                    legal[a] = False
                    idx = np.flatnonzero(legal)
                    if idx.size == 0:
                        raise ValueError('no legal action after rule refusal')
                    a = int(idx[int(np.argmax(logits[idx]))])
                rules.observe(g, p['i_me'], a)
                if a == DECLINE and rules.variant in ('online', 'build', 'uniform'):
                    proposal = (
                        _build_counter(p['trade'], p['view'], self.color, p['pvp'])
                        if rules.variant in ('build', 'uniform')
                        else self.rt._model_counter(g, p['initial'], p['trade'], p['view'], self.color, p['seat'])
                    )
                    if proposal:
                        return self._finish_action(p, proposal)

            if GIVE <= a <= OPEN:
                p['compose_delta'] += 1

            if DISCARD <= a < ROBBER:
                p['discard'][a - DISCARD] += 1
                g.step(a)
                if int(g._state[g.O['player_discard_remaining'] + p['i_me']]) == 0:
                    return self._finish_action(p, {
                        'type': 'discardResources',
                        'resources': {RES[r]: n for r, n in enumerate(p['discard']) if n},
                    })
                p['prev_action'] = a
                p['step_idx'] += 1
                if p['step_idx'] >= 120:
                    raise RuntimeError('GoodSettler did not reach an OpenHex action within 120 sub-steps')
                return self._next_obs_and_masks(p)

            if a == KNIGHT:
                if g.step(a):
                    g._state[g.O['phase']] = E.PHASE_MAIN
                    g._lib.lib.gs_mask(g._state.ctypes.data, g._board.ctypes.data, g._words.ctypes.data)
                    o_am = g.O['action_mask']
                    g._state[o_am:o_am + 40] = g._words.view(np.uint8)
                p['prev_action'] = a
                p['step_idx'] += 1
                if p['step_idx'] >= 120:
                    raise RuntimeError('GoodSettler did not reach an OpenHex action within 120 sub-steps')
                return self._next_obs_and_masks(p)

            if ROBBER <= a < STEAL and p['prev_action'] == KNIGHT:
                return self._finish_action(p, {
                    'type': 'playKnight', 'location': self._state['map'].hex_cube[a - ROBBER],
                })

            if GIVE <= a < OPEN or (a == CANCEL and int(g._state[g.O['flag']]) == E.FLAG_NONE):
                g.step(a)
                p['prev_action'] = a
                p['step_idx'] += 1
                if p['step_idx'] >= 120:
                    raise RuntimeError('GoodSettler did not reach an OpenHex action within 120 sub-steps')
                return self._next_obs_and_masks(p)

            action = self.rt.translate(g, a, p['view'], self._state['map'], self.color, p['seat'], p['trade'])
            return self._finish_action(p, action)
        except Exception:
            self._pending = None
            self.stats['errors'] += 1
            raise

    def step(self):
        res = self.prepare_step()
        while res[0] == 'eval':
            _, obs, h_vec, eval_mask = res
            logits, h_out = self.rt.policy.logits(obs, h_vec.reshape(1, GRU_HIDDEN), eval_mask)
            res = self.finish_eval(logits, h_out[0])
        return res[1]

    def close(self):
        self._state = None
        self._pending = None

    def arena_diagnostics(self):
        return {**self.stats, 'runtime': self.rt.identity, 'poll_ms': self.poll_ms, 'upstream_ms': self.upstream_ms}


def parse_arg(arg: str | None) -> tuple[str | None, str | None]:
    """Parse ``[option][@sock_path]`` -> ``(option, sock_path_or_none)``."""
    if arg is None:
        return None, None
    if '@' in arg:
        opt_str, sock = arg.split('@', 1)
        opt = opt_str if opt_str else None
        if not sock:
            raise ValueError('empty socket path after @')
    else:
        opt, sock = arg, None
    if opt not in VALID_OPTIONS:
        raise ValueError('unknown GoodSettler option')
    return opt, sock


@functools.cache
def _runtime_for_sock(pid: int, sock_path: str) -> BatchRuntime:
    del pid
    return BatchRuntime(MPSBatchClient(sock_path))


def make(*, client, color, seed, arg=None):
    del seed
    opt, sock = parse_arg(arg)
    sock_path = sock or os.environ.get('GOODSETTLER_MPS_SOCK')
    if not sock_path:
        raise RuntimeError(
            'GOODSETTLER_MPS_SOCK is not set (or pass <option>@<sock_path>); '
            'launch tools/openhex/goodsettler_mps_server.py first'
        )
    return BatchSeat(client, color, _runtime_for_sock(os.getpid(), sock_path), opt)


# ---------------------------------------------------------------------------------------------
# In-worker interleaved multi-game batched runner (exact LocalTable / arena.play_game parity)
# ---------------------------------------------------------------------------------------------

class _BatchedGame:
    """State wrapper for one ``LocalTable`` advancing in interleaved waves."""

    def __init__(self, index: int, seed: int, rotation: int, specs: list[str], max_actions: int):
        from . import arena
        from .client import LocalTable

        self.index = index
        self.seed = seed
        self.rotation = rotation
        self.specs = specs
        self.max_actions = max_actions
        self.t0 = time.perf_counter()

        table = LocalTable(seed, max_actions=max_actions)
        limits = {k: getattr(table.state.config, k) for k in arena.PIECE_LIMITS}
        if limits != arena.PIECE_LIMITS:
            raise RuntimeError(f'reference engine piece limits {limits} differ from the ladder {arena.PIECE_LIMITS}')
        self.table = table
        self.colors = table.colors
        self.refused = dict.fromkeys(self.colors, 0)
        submit = table.submit

        def counted(color, action):
            result = submit(color, action)
            if not result['success']:
                self.refused[color] += 1
            return result

        table.submit = counted
        self.by_position = arena.seat_assignment(specs, rotation)
        self.seats = {}
        for position, color in enumerate(self.colors):
            slot = (position - rotation) % 4
            game_id = f'arena-{seed}-r{rotation}-{color}'
            table.seats[color] = self.seats[color] = arena.make_seat(
                self.by_position[position], table, color,
                arena.participant_seed(seed, rotation, slot), game_id,
            )

        self.stalls = 0
        self.round_before_actions = 0
        self.pending_actors: list[str] = []
        self.active_seat = None
        self.crash: str | None = None
        self.done = False

    def is_over(self) -> bool:
        return self.done or self.table.state.winner is not None or self.table.actions >= self.max_actions

    def advance_until_eval(self):
        """Advance synchronous steps until this game finishes or yields an NN ``('eval', ...)`` request."""
        while not self.done:
            if not self.pending_actors:
                if self.table.state.winner is not None or self.table.actions >= self.max_actions:
                    self.done = True
                    return None
                self.round_before_actions = self.table.actions
                self.pending_actors = list(self.table.actors())
            color = self.pending_actors[0]
            seat = self.seats[color]
            try:
                if hasattr(seat, 'prepare_step') and hasattr(seat, 'finish_eval'):
                    res = seat.prepare_step()
                    if res[0] == 'eval':
                        self.active_seat = seat
                        return (seat, res[1], res[2], res[3])
                else:
                    seat.step()
            except Exception as exc:  # noqa: BLE001
                self.crash = f'{type(exc).__name__}: {exc}'
                self.done = True
                return None
            self._finish_actor()
        return None

    def deliver_eval(self, logits: np.ndarray, h_next: np.ndarray):
        """Deliver one wave's NN result; returns another ``(seat, obs, h, mask)`` if multi-substep, else advances."""
        seat = self.active_seat
        self.active_seat = None
        try:
            res = seat.finish_eval(logits, h_next)
        except Exception as exc:  # noqa: BLE001
            self.crash = f'{type(exc).__name__}: {exc}'
            self.done = True
            return None
        if res[0] == 'eval':
            self.active_seat = seat
            return (seat, res[1], res[2], res[3])
        self._finish_actor()
        return self.advance_until_eval()

    def _finish_actor(self) -> None:
        self.pending_actors.pop(0)
        if not self.pending_actors:
            self.stalls = self.stalls + 1 if self.table.actions == self.round_before_actions else 0
            if self.stalls > 3:
                self.crash = f'RuntimeError: game stalled at {self.table.state.pending_action} for {self.table.actors()}'
                self.done = True
            elif self.table.state.winner is not None or self.table.actions >= self.max_actions:
                self.done = True

    def finalize(self, capture_replay=None) -> tuple[dict, list[float]]:
        from .client import SeatDriver

        table = self.table
        winner = table.state.winner.value if (table.state.winner and self.crash is None) else None
        outcome = {
            'winner': winner,
            'actions': table.actions,
            'turns': table.state.turn_number,
            'vp': {c.value: table.state.compute_vp(c) for c in table.state.turn_order},
        }
        colors = self.colors
        rejected = [self.refused[c] for c in colors]
        errors = [0] * 4
        fallbacks = [0] * 4
        defaults = [0] * 4
        audit_failures = 0
        diagnostics: list[list[dict]] = [[] for _ in range(4)]
        plugin_diagnostics = {}
        reply_fallbacks = [0] * 4
        think: list[float] = []
        crash = self.crash
        for position, color in enumerate(colors):
            seat = self.seats[color]
            if isinstance(seat, SeatDriver):
                audit = seat.audit()
                if audit['timeouts'] != 0 or not audit['log_verified']:
                    audit_failures += 1
                errors[position] = seat.stats.get('errors', 0)
                fallbacks[position] = seat.stats['fallbacks']
                defaults[position] = seat.stats['defaults']
                think += seat.stats['think_ms']
                diagnostics[position] = seat.bridge.diagnostics
                reply_fallbacks[position] = seat.bridge.reply_fallbacks
                seat.bridge.end_game(seat.game_id)
            else:
                errors[position] = int((getattr(seat, 'stats', None) or {}).get('errors', 0))
                details = getattr(seat, 'arena_diagnostics', None)
                if callable(details):
                    plugin_diagnostics[str(position)] = details()
                close = getattr(seat, 'close', None)
                if callable(close):
                    try:
                        close()
                    except Exception as exc:  # noqa: BLE001
                        crash = crash or f'{type(exc).__name__}: {exc}'
        winner_position = colors.index(winner) if winner else None
        row = {
            'seed': self.seed, 'rotation': self.rotation, 'candidate_position': self.rotation,
            'turn_order': colors, 'seats': self.by_position, 'winner_position': winner_position,
            'winner_spec': self.by_position[winner_position] if winner_position is not None else None,
            'candidate_won': winner_position == self.rotation,
            'vp': [outcome['vp'][c] for c in colors], 'turns': outcome['turns'], 'actions': outcome['actions'],
            'truncated': winner is None and crash is None, 'rejected': rejected, 'bridge_errors': errors,
            'fallbacks': fallbacks, 'defaults': defaults, 'audit_failures': audit_failures, 'crash': crash,
            'decisions_ours': len(think), 'reply_fallbacks': reply_fallbacks, 'diagnostics': diagnostics,
        }
        row['healthy'] = not (sum(rejected) or sum(errors) or audit_failures or crash)
        if plugin_diagnostics:
            row['plugin_diagnostics'] = plugin_diagnostics
        if table._events is not None:
            events = table.client(colors[self.rotation]).get_events(-1)
            color = colors[self.rotation]
            row['action_trace_sha256'] = sha256(
                json.dumps(table.log, sort_keys=True, separators=(',', ':')).encode()
            ).hexdigest()
            row['candidate_builds_and_trades'] = {
                'settlements': sum(
                    e['event']['type'] == 'settlementBuilt' and e['event'].get('player') == color for e in events
                ),
                'completed_trades': sum(
                    e['event']['type'] == 'tradeExecuted'
                    and color in (e['event'].get('player'), e['event'].get('partner')) for e in events
                ),
            }
        if capture_replay is not None and row['healthy'] and winner is not None:
            capture_replay(table)
        row['seconds'] = round(time.perf_counter() - self.t0, 3)
        return row, think


def play_games_batched(
    tasks: list[tuple[int, int, list[str], int]],
    *,
    batch_games: int = 16,
    capture_replay=None,
) -> list[tuple[dict, list[float]]]:
    """Play ``tasks`` in interleaved waves of up to ``batch_games`` concurrent ``LocalTable`` games.

    Every ``BatchSeat`` (or any seat exposing ``prepare_step`` / ``finish_eval`` + ``rt.policy.forward_batch``)
    has its neural evaluations coalesced into a single ``forward_batch`` call per wave. Results are
    returned in exact ``tasks`` order with the same per-game row schema as ``arena.play_game``.
    """
    if batch_games < 1:
        raise ValueError('batch_games must be >= 1')
    results: list[tuple[dict, list[float]] | None] = [None] * len(tasks)
    next_idx = 0
    # Waiting tuples: (game, seat, obs[1084], h[256], eval_mask[286])
    wave: list[tuple[_BatchedGame, object, np.ndarray, np.ndarray, np.ndarray]] = []

    def refill():
        nonlocal next_idx
        while len(wave) < batch_games and next_idx < len(tasks):
            seed, rotation, specs, max_actions = tasks[next_idx]
            game = _BatchedGame(next_idx, seed, rotation, specs, max_actions)
            next_idx += 1
            req = game.advance_until_eval()
            if req is None:
                results[game.index] = game.finalize(capture_replay=capture_replay)
            else:
                seat, obs, h_vec, eval_mask = req
                wave.append((game, seat, obs, h_vec, eval_mask))

    refill()
    while wave:
        # Group by inference backend instance so distinct policies never mix.
        groups: dict[int, tuple[object, list[int]]] = {}
        for pos, (_game, seat, _obs, _h, _m) in enumerate(wave):
            policy = seat.rt.policy
            pid = id(policy)
            if pid not in groups:
                groups[pid] = (policy, [])
            groups[pid][1].append(pos)

        eval_outputs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for policy, indices in groups.values():
            obs_b = np.stack([wave[i][2] for i in indices], axis=0)
            h_b = np.stack([wave[i][3] for i in indices], axis=0)
            mask_b = np.stack([wave[i][4] for i in indices], axis=0)
            logits_b, h_out_b = policy.forward_batch(obs_b, h_b, mask_b)
            for k, i in enumerate(indices):
                eval_outputs[i] = (logits_b[k], h_out_b[k])

        next_wave = []
        for pos, (game, _seat, _obs, _h, _m) in enumerate(wave):
            logits, h_out = eval_outputs[pos]
            req = game.deliver_eval(logits, h_out)
            if req is None:
                results[game.index] = game.finalize(capture_replay=capture_replay)
            else:
                seat, obs, h_vec, eval_mask = req
                next_wave.append((game, seat, obs, h_vec, eval_mask))
        wave = next_wave
        refill()

    return [r for r in results if r is not None]
