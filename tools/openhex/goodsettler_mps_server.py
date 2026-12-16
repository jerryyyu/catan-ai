"""Batched Clean-MPS (or CPU) inference server for GoodSettler over a binary Unix domain socket.

Runs inside the pinned GoodSettler Python environment (``runs/external/good-settler/.venv``).
All 63 structural features are computed on CPU in one vectorized batch before a single host->MPS
upload (eliminating per-call CPU->MPS tensor copies in ``goodsettler.features``), ``rel_bias`` is
precomputed once on device, and ``value_head`` is skipped.

Binary framing (little-endian):
  Request:  struct('<IIII', op, B, flags, req_id)
            - op == 1 (PROBE):    no payload -> reply struct('<III', 0, len(json), req_id) + utf8 json
            - op == 2 (FORWARD):  float32[B, 1084] obs + float32[B, 256] hidden
                                  -> reply struct('<III', 0, B, req_id) + float32[B, 286] logits + float32[B, 256] h_out
            - op == 3 (SHUTDOWN): no payload -> reply struct('<III', 0, 0, req_id) and exit
  On error: reply struct('<III', 1, len(msg), req_id) + utf8 error message.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import selectors
import signal
import socket
import struct
import subprocess
import time
import uuid

import numpy as np
import torch
from torch.nn import functional as F

from goodsettler import features as FT
from goodsettler import topology as T
from goodsettler.engine import _library_path
from goodsettler.model import load_model

OBS_DIM = 1084
GRU_HIDDEN = 256
N_ACT = 286

OP_PROBE = 1
OP_FORWARD = 2
OP_SHUTDOWN = 3

SOURCE_COMMIT = '4242928e2deba104fbcba6a7f01c069d6bb9ec54'
CONFIG_SHA256 = 'f1ebb4b77bf265d2b076b63fabc534e8421b8701242641ded4c5330a8bc9e220'
WEIGHTS_SHA256 = '3750c35be178cdac7cd15d375d4a4477984f6f597a85174d85b68bffc8e85c07'

REQ_HDR = struct.Struct('<IIII')
REP_HDR = struct.Struct('<III')


def verify_pinned(home: Path) -> tuple[Path, dict]:
    def git(*args):
        return subprocess.check_output(['git', '-C', home / 'src', *args], text=True).strip()

    if git('rev-parse', 'HEAD') != SOURCE_COMMIT or git('status', '--porcelain'):
        raise RuntimeError('unexpected GoodSettler source')
    weights = home / 'weights'
    if sha256((weights / 'config.json').read_bytes()).hexdigest() != CONFIG_SHA256:
        raise RuntimeError('unexpected GoodSettler model config')
    got_w = sha256((weights / 'model.safetensors').read_bytes()).hexdigest()
    if got_w != WEIGHTS_SHA256:
        raise RuntimeError(f'GoodSettler weights sha256 {got_w} differs from the pin')
    src_pkg = home / 'src/src/goodsettler'
    pkg_dir = Path(T.__file__).parent
    for file in src_pkg.glob('*.py'):
        if file.read_bytes() != (pkg_dir / file.name).read_bytes():
            raise RuntimeError(f'installed GoodSettler differs from pin in {file.name}')
    return weights, {
        'source': SOURCE_COMMIT,
        'weights_sha256': got_w,
        'config_sha256': CONFIG_SHA256,
        'engine_sha256': sha256(Path(_library_path()).read_bytes()).hexdigest(),
        'torch': torch.__version__,
        'numpy': np.__version__,
    }


class CleanGoodSettlerModel:
    """Clean batched forward pass: CPU feature packing, precomputed rel_bias, no value_head."""

    def __init__(self, weights: Path, device: str, dtype_name: str):
        if device == 'auto':
            device = 'mps' if torch.backends.mps.is_available() else 'cpu'
        if device == 'mps' and not torch.backends.mps.is_available():
            raise RuntimeError('MPS requested but torch.backends.mps.is_available() is False')
        dtype = {'fp32': torch.float32, 'fp16': torch.float16}[dtype_name]
        if device == 'cpu' and dtype == torch.float16:
            raise ValueError('fp16 is supported on MPS only; use fp32 on CPU')

        self.device = torch.device(device)
        self.dtype = dtype
        self.dtype_name = dtype_name
        self.net = load_model(str(weights), device='cpu').eval().to(device=self.device, dtype=self.dtype)
        with torch.inference_mode():
            self.bias = (
                self.net.rel_bias[self.net.rel]
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(device=self.device, dtype=self.dtype)
                .contiguous()
            )
            self.sc = self.net.logit_scale.clamp(0.0, 15.0).to(device=self.device, dtype=self.dtype)
            self.edge_a = self.net.edge_nodes[:, 0].to(self.device)
            self.edge_b = self.net.edge_nodes[:, 1].to(self.device)
            # Warm up device kernels once.
            self.forward_batch(
                np.zeros((1, OBS_DIM), dtype=np.float32),
                np.zeros((1, GRU_HIDDEN), dtype=np.float32),
            )

    @torch.inference_mode()
    def forward_batch(self, obs_np: np.ndarray, h_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        B = obs_np.shape[0]
        # Compute 63 structural features on CPU in one vectorized batch before a single device upload.
        x_cpu = FT.pack_torch(torch.from_numpy(obs_np))
        x = x_cpu.to(device=self.device, dtype=self.dtype, non_blocking=False)
        h = torch.from_numpy(h_np).to(device=self.device, dtype=self.dtype, non_blocking=False)

        net = self.net
        t = net.tokens(x)
        for blk in net.layers:
            q, k, v = blk['qkv'](blk['ln1'](t)).view(B, 78, 3, 6, 32).permute(2, 0, 3, 1, 4)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=self.bias)
            t = t + blk['proj'](a.transpose(1, 2).reshape(B, 78, 192))
            t = t + blk['ff2'](F.gelu(blk['ff1'](blk['ln2'](t))))
        t = net.out_norm(t)

        t_node, t_hex, t_self, t_glob = t[:, :54], t[:, 54:73], t[:, 73], t[:, -1]
        t_edge = t_node[:, self.edge_a] + t_node[:, self.edge_b]
        pooled = torch.cat([t_glob, t_self, t_node.mean(1), t_hex.mean(1)], -1)
        z = net.read_norm(torch.relu(net.readout(pooled)))
        h_next = net.gru(z, h)
        c = torch.cat([z, h_next], -1)
        logits = net.policy_head(c)

        tn_n = F.normalize(t_node, dim=-1)
        te_n = F.normalize(t_edge, dim=-1)
        th_n = F.normalize(t_hex, dim=-1)
        sc = self.sc
        e0 = torch.einsum('bnd,bd->bn', tn_n, F.normalize(net.q_settle(c), dim=-1)) * sc[0]
        e1 = torch.einsum('bnd,bd->bn', tn_n, F.normalize(net.q_city(c), dim=-1)) * sc[1]
        e2 = torch.einsum('bnd,bd->bn', te_n, F.normalize(net.q_road(c), dim=-1)) * sc[2]
        e3 = torch.einsum('bnd,bd->bn', th_n, F.normalize(net.q_robber(c), dim=-1)) * sc[3]
        logits = torch.cat(
            [logits[:, :180] + torch.cat([e0, e1, e2], -1), logits[:, 180:187], logits[:, 187:206] + e3, logits[:, 206:]],
            -1,
        )
        return (
            np.ascontiguousarray(logits.float().cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(h_next.float().cpu().numpy(), dtype=np.float32),
        )


def _recv_exact(conn: socket.socket, n: int) -> bytes | None:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        chunk = conn.recv_into(view[got:], n - got)
        if chunk == 0:
            return None if got == 0 else (_raise_eof(got, n))
        got += chunk
    return bytes(buf)


def _raise_eof(got: int, n: int):
    raise EOFError(f'truncated message: got {got}/{n} bytes')


def _bind_exclusive_unix_socket(sock_path: Path) -> socket.socket:
    """Bind ``sock_path`` exclusively without unlinking any pre-existing file or socket."""
    if sock_path.exists() or sock_path.is_symlink():
        raise FileExistsError(f'refusing to bind over existing path {sock_path}')
    sock_path.parent.mkdir(parents=True, exist_ok=True)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        srv.bind(str(sock_path))
        srv.listen(128)
        srv.setblocking(False)
    except Exception:
        srv.close()
        raise
    return srv


def serve(
    sock_path: Path,
    home: Path,
    device: str,
    dtype_name: str,
    max_batch: int,
    coalesce_ms: float,
    instance_token: str | None = None,
) -> None:
    if sock_path.exists() or sock_path.is_symlink():
        raise FileExistsError(f'refusing to bind over existing path {sock_path}')
    torch.set_num_threads(1)
    weights, pin = verify_pinned(home)
    model = CleanGoodSettlerModel(weights, device=device, dtype_name=dtype_name)
    token = instance_token or uuid.uuid4().hex
    identity = {
        **pin,
        'backend': f'batch-{model.device.type}-{dtype_name}',
        'device': model.device.type,
        'dtype': dtype_name,
        'max_batch': max_batch,
        'coalesce_ms': coalesce_ms,
        'threads': torch.get_num_threads(),
        'pid': os.getpid(),
        'instance_token': token,
    }
    identity_bytes = json.dumps(identity, separators=(',', ':')).encode('utf-8')

    srv = _bind_exclusive_unix_socket(sock_path)
    bound = True

    sel = selectors.DefaultSelector()
    sel.register(srv, selectors.EVENT_READ, data=None)
    coalesce_s = max(0.0, coalesce_ms / 1000.0)
    running = True

    def _stop(_signum, _frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    def close_conn(conn):
        try:
            sel.unregister(conn)
        except Exception:  # noqa: BLE001
            pass
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass

    def drain_ready(ev_list, pending_fwd, total_b, deadline):
        nonlocal running
        for key, _ in ev_list:
            conn = key.fileobj
            if conn is srv:
                client, _ = srv.accept()
                client.setblocking(True)
                sel.register(client, selectors.EVENT_READ, data='client')
                continue
            req_id = 0
            try:
                hdr = _recv_exact(conn, REQ_HDR.size)
                if hdr is None:
                    close_conn(conn)
                    continue
                op, b_sz, _flags, req_id = REQ_HDR.unpack(hdr)
                if op == OP_PROBE:
                    conn.sendall(REP_HDR.pack(0, len(identity_bytes), req_id) + identity_bytes)
                elif op == OP_SHUTDOWN:
                    conn.sendall(REP_HDR.pack(0, 0, req_id))
                    running = False
                    close_conn(conn)
                elif op == OP_FORWARD:
                    if b_sz <= 0 or b_sz > 4096:
                        raise ValueError(f'invalid batch size {b_sz}')
                    n_obs = b_sz * OBS_DIM * 4
                    n_h = b_sz * GRU_HIDDEN * 4
                    raw = _recv_exact(conn, n_obs + n_h)
                    if raw is None:
                        close_conn(conn)
                        continue
                    obs = np.frombuffer(raw, dtype=np.float32, count=b_sz * OBS_DIM, offset=0).reshape(b_sz, OBS_DIM)
                    hin = np.frombuffer(raw, dtype=np.float32, count=b_sz * GRU_HIDDEN, offset=n_obs).reshape(b_sz, GRU_HIDDEN)
                    pending_fwd.append((conn, b_sz, req_id, obs, hin))
                    total_b += b_sz
                    if deadline is None and coalesce_s > 0.0:
                        deadline = time.perf_counter() + coalesce_s
                else:
                    raise ValueError(f'unknown op {op}')
            except Exception as exc:  # noqa: BLE001
                msg = f'{type(exc).__name__}: {exc}'.encode('utf-8')
                try:
                    conn.sendall(REP_HDR.pack(1, len(msg), req_id) + msg)
                except OSError:
                    pass
                close_conn(conn)
        return total_b, deadline

    try:
        while running:
            events = sel.select(timeout=0.5)
            if not events:
                continue
            pending_fwd = []
            total_b, deadline = drain_ready(events, pending_fwd, 0, None)
            while running and pending_fwd and total_b < max_batch and deadline is not None:
                rem = deadline - time.perf_counter()
                if rem <= 0:
                    break
                more = sel.select(timeout=rem)
                if not more:
                    break
                total_b, deadline = drain_ready(more, pending_fwd, total_b, deadline)

            if pending_fwd:
                if len(pending_fwd) == 1:
                    obs_batch = np.array(pending_fwd[0][3], dtype=np.float32, copy=True)
                    h_batch = np.array(pending_fwd[0][4], dtype=np.float32, copy=True)
                else:
                    obs_batch = np.ascontiguousarray(np.concatenate([x[3] for x in pending_fwd], axis=0))
                    h_batch = np.ascontiguousarray(np.concatenate([x[4] for x in pending_fwd], axis=0))
                try:
                    n_total = obs_batch.shape[0]
                    if n_total <= max_batch:
                        logits_all, hout_all = model.forward_batch(obs_batch, h_batch)
                    else:
                        l_parts, h_parts = [], []
                        for start in range(0, n_total, max_batch):
                            end = min(start + max_batch, n_total)
                            l_chunk, h_chunk = model.forward_batch(obs_batch[start:end], h_batch[start:end])
                            l_parts.append(l_chunk)
                            h_parts.append(h_chunk)
                        logits_all = np.concatenate(l_parts, axis=0)
                        hout_all = np.concatenate(h_parts, axis=0)
                except Exception as exc:  # noqa: BLE001
                    msg = f'{type(exc).__name__}: {exc}'.encode('utf-8')
                    for conn, _, req_id, _, _ in pending_fwd:
                        try:
                            conn.sendall(REP_HDR.pack(1, len(msg), req_id) + msg)
                        except OSError:
                            pass
                        close_conn(conn)
                    continue
                off = 0
                for conn, b_sz, req_id, _, _ in pending_fwd:
                    l_slice = np.ascontiguousarray(logits_all[off:off + b_sz], dtype=np.float32)
                    h_slice = np.ascontiguousarray(hout_all[off:off + b_sz], dtype=np.float32)
                    off += b_sz
                    try:
                        conn.sendall(REP_HDR.pack(0, b_sz, req_id) + l_slice.tobytes() + h_slice.tobytes())
                    except OSError:
                        close_conn(conn)
    finally:
        for key in list(sel.get_map().values()):
            try:
                key.fileobj.close()
            except OSError:
                pass
        sel.close()
        if bound and sock_path.exists():
            try:
                sock_path.unlink()
            except OSError:
                pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='Batched Clean-MPS/CPU GoodSettler inference server.')
    ap.add_argument('--sock', type=Path, required=True)
    ap.add_argument('--home', type=Path, default=Path(__file__).resolve().parents[2] / 'runs/external/good-settler')
    ap.add_argument('--device', choices=('auto', 'mps', 'cpu'), default='auto')
    ap.add_argument('--dtype', choices=('fp32', 'fp16'), default='fp32')
    ap.add_argument('--max-batch', type=int, default=128)
    ap.add_argument('--coalesce-ms', type=float, default=0.5)
    ap.add_argument('--instance-token', type=str, default=None)
    args = ap.parse_args(argv)
    serve(args.sock, args.home, args.device, args.dtype, args.max_batch, args.coalesce_ms, args.instance_token)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
