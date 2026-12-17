"""Tests for the batched Clean-MPS GoodSettler server, binary client, and interleaved runner."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import selectors
import socket
import subprocess
import tempfile
import threading
import time

import numpy as np
import pytest

from tools.openhex import goodsettler_batch as gsb

ROOT = Path(__file__).resolve().parents[1]
GS_HOME = ROOT / 'runs/external/good-settler'
GS_VENV_PY = GS_HOME / '.venv/bin/python'
HAS_GS = (GS_HOME / 'weights/model.safetensors').exists() and GS_VENV_PY.exists()
HAS_OPENHEX = (ROOT / 'runs/external/openhex/firebase/functions/openhex/engine.py').exists()


def _synthetic_model(obs: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic stateless batch function for CI-safe protocol & coalescing tests."""
    idx_l = np.arange(gsb.NUM_ACTIONS, dtype=np.float32) * 0.01
    idx_h = np.arange(gsb.GRU_HIDDEN, dtype=np.float32) * 0.02
    s_obs = obs.mean(axis=1, keepdims=True)
    s_h = h.mean(axis=1, keepdims=True)
    logits = np.sin(s_obs + idx_l[None, :]) + 0.5 * s_h
    h_out = np.tanh(h * 0.5 + s_obs * 0.25 + idx_h[None, :] * 0.01)
    return logits.astype(np.float32), h_out.astype(np.float32)


def _run_mock_server(
    sock_path: Path,
    seen_batches: list[int],
    ready: threading.Event,
    coalesce_ms: float = 20.0,
    identity: dict | None = None,
):
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(32)
    srv.setblocking(False)
    sel = selectors.DefaultSelector()
    sel.register(srv, selectors.EVENT_READ)
    ident_obj = identity if identity is not None else {'backend': 'mock-batch', 'dtype': 'fp32', 'pid': 1, 'instance_token': 'mock'}
    identity_bytes = json.dumps(ident_obj).encode('utf-8')
    ready.set()
    running = True
    coalesce_s = coalesce_ms / 1000.0

    def recv_exact(conn, n):
        buf = bytearray(n)
        view = memoryview(buf)
        got = 0
        while got < n:
            chunk = conn.recv_into(view[got:], n - got)
            if chunk == 0:
                return None if got == 0 else (_ for _ in ()).throw(EOFError('eof'))
            got += chunk
        return bytes(buf)

    def drain(ev_list, pending, deadline):
        nonlocal running
        for key, _ in ev_list:
            conn = key.fileobj
            if conn is srv:
                c, _ = srv.accept()
                c.setblocking(True)
                sel.register(c, selectors.EVENT_READ)
                continue
            hdr = recv_exact(conn, gsb.REQ_HDR.size)
            if hdr is None:
                sel.unregister(conn)
                conn.close()
                continue
            op, b_sz, _flags, req_id = gsb.REQ_HDR.unpack(hdr)
            if op == gsb.OP_PROBE:
                conn.sendall(gsb.REP_HDR.pack(0, len(identity_bytes), req_id) + identity_bytes)
            elif op == gsb.OP_SHUTDOWN:
                conn.sendall(gsb.REP_HDR.pack(0, 0, req_id))
                running = False
            elif op == gsb.OP_FORWARD:
                n_obs = b_sz * gsb.OBS_DIM * 4
                n_h = b_sz * gsb.GRU_HIDDEN * 4
                raw = recv_exact(conn, n_obs + n_h)
                obs = np.frombuffer(raw, dtype=np.float32, count=b_sz * gsb.OBS_DIM, offset=0).reshape(b_sz, gsb.OBS_DIM)
                hin = np.frombuffer(raw, dtype=np.float32, count=b_sz * gsb.GRU_HIDDEN, offset=n_obs).reshape(b_sz, gsb.GRU_HIDDEN)
                pending.append((conn, b_sz, req_id, obs, hin))
                if deadline is None:
                    deadline = time.perf_counter() + coalesce_s
        return deadline

    try:
        while running:
            events = sel.select(timeout=0.1)
            if not events:
                continue
            pending = []
            deadline = drain(events, pending, None)
            while running and pending and deadline is not None:
                rem = deadline - time.perf_counter()
                if rem <= 0:
                    break
                more = sel.select(timeout=rem)
                if not more:
                    break
                deadline = drain(more, pending, deadline)

            if pending:
                obs_b = np.concatenate([x[3] for x in pending], axis=0)
                h_b = np.concatenate([x[4] for x in pending], axis=0)
                seen_batches.append(obs_b.shape[0])
                l_all, h_all = _synthetic_model(obs_b, h_b)
                off = 0
                for conn, b_sz, req_id, _, _ in pending:
                    ls = np.ascontiguousarray(l_all[off:off + b_sz], dtype=np.float32)
                    hs = np.ascontiguousarray(h_all[off:off + b_sz], dtype=np.float32)
                    off += b_sz
                    try:
                        conn.sendall(gsb.REP_HDR.pack(0, b_sz, req_id) + ls.tobytes() + hs.tobytes())
                    except OSError:
                        pass
    finally:
        for key in list(sel.get_map().values()):
            key.fileobj.close()
        sel.close()
        if sock_path.exists():
            sock_path.unlink()


def test_parse_arg_and_make_validation(monkeypatch):
    assert gsb.parse_arg(None) == (None, None)
    assert gsb.parse_arg('uniform') == ('uniform', None)
    assert gsb.parse_arg('uniform@/tmp/gs.sock') == ('uniform', '/tmp/gs.sock')
    assert gsb.parse_arg('@/tmp/gs.sock') == (None, '/tmp/gs.sock')

    with pytest.raises(ValueError, match='unknown GoodSettler option'):
        gsb.parse_arg('bogus')
    with pytest.raises(ValueError, match='unknown GoodSettler option'):
        gsb.parse_arg('bogus@/tmp/gs.sock')
    with pytest.raises(ValueError, match='empty socket path'):
        gsb.parse_arg('uniform@')

    monkeypatch.delenv('GOODSETTLER_MPS_SOCK', raising=False)
    with pytest.raises(RuntimeError, match='GOODSETTLER_MPS_SOCK'):
        gsb.make(client=None, color='red', seed=0, arg='uniform')


def test_binary_socket_protocol_and_dynamic_coalescing():
    with tempfile.TemporaryDirectory(prefix='gs-mock-') as tmp:
        sock = Path(tmp) / 'mock.sock'
        seen_batches: list[int] = []
        ready = threading.Event()
        t = threading.Thread(target=_run_mock_server, args=(sock, seen_batches, ready), daemon=True)
        t.start()
        assert ready.wait(timeout=5.0)

        rng = np.random.default_rng(7)
        with gsb.MPSBatchClient(sock) as c0:
            ident = c0.probe()
            assert ident['backend'] == 'mock-batch'

            # Explicit multi-row batch B=5.
            obs5 = rng.standard_normal((5, gsb.OBS_DIM)).astype(np.float32)
            h5 = rng.standard_normal((5, gsb.GRU_HIDDEN)).astype(np.float32)
            l_got, h_got = c0.forward_batch(obs5, h5)
            l_ref, h_ref = _synthetic_model(obs5, h5)
            np.testing.assert_allclose(l_got, l_ref, atol=0.0, rtol=0.0)
            np.testing.assert_allclose(h_got, h_ref, atol=0.0, rtol=0.0)

        # Concurrent clients coalesce into a shared server batch.
        barrier = threading.Barrier(4)
        inputs = [
            (rng.standard_normal((1, gsb.OBS_DIM)).astype(np.float32),
             rng.standard_normal((1, gsb.GRU_HIDDEN)).astype(np.float32))
            for _ in range(4)
        ]

        def worker(idx: int):
            obs_i, h_i = inputs[idx]
            with gsb.MPSBatchClient(sock) as client:
                barrier.wait()
                return client.forward_batch(obs_i, h_i)

        with ThreadPoolExecutor(max_workers=4) as pool:
            outs = list(pool.map(worker, range(4)))
        for idx, (l_got, h_got) in enumerate(outs):
            l_ref, h_ref = _synthetic_model(*inputs[idx])
            np.testing.assert_allclose(l_got, l_ref, atol=0.0, rtol=0.0)
            np.testing.assert_allclose(h_got, h_ref, atol=0.0, rtol=0.0)
        assert max(seen_batches) >= 2

        with gsb.MPSBatchClient(sock) as c_end:
            c_end.shutdown()
        t.join(timeout=5.0)
        assert not t.is_alive()


def test_play_games_batched_validation():
    assert gsb.play_games_batched([], batch_games=4) == []
    with pytest.raises(ValueError, match='batch_games'):
        gsb.play_games_batched([], batch_games=0)


def test_client_rejects_malformed_shapes_without_sending():
    sent = []

    class SpySock:
        def sendall(self, data):
            sent.append(data)

    client = gsb.MPSBatchClient.__new__(gsb.MPSBatchClient)
    client._sock = SpySock()
    ok_obs = np.zeros(gsb.OBS_DIM, dtype=np.float32)
    ok_h = np.zeros((1, gsb.GRU_HIDDEN), dtype=np.float32)

    for bad_obs, bad_h, bad_mask in (
        (ok_obs, np.zeros(1, dtype=np.float32), None),
        (ok_obs, np.zeros((1, 1), dtype=np.float32), None),
        (np.zeros(1, dtype=np.float32), ok_h, None),
        (np.zeros((1, gsb.OBS_DIM), dtype=np.float32), ok_h, None),
        (ok_obs, ok_h, np.ones(1, dtype=np.uint8)),
    ):
        with pytest.raises(ValueError):
            client.logits(bad_obs, bad_h, bad_mask)

    for bad_obs, bad_h, bad_mask in (
        (np.zeros((0, gsb.OBS_DIM), dtype=np.float32), np.zeros((0, gsb.GRU_HIDDEN), dtype=np.float32), None),
        (ok_obs, ok_h, None),
        (np.zeros((2, gsb.OBS_DIM), dtype=np.float32), ok_h, None),
        (np.zeros((1, gsb.OBS_DIM), dtype=np.float32), ok_h, np.ones((1, 1), dtype=np.uint8)),
    ):
        with pytest.raises(ValueError):
            client.forward_batch(bad_obs, bad_h, bad_mask)

    assert sent == []


def test_timeout_invalidates_stream_and_blocks_delayed_reply():
    obs1 = np.full((1, gsb.OBS_DIM), 1.0, dtype=np.float32)
    obs2 = np.full((1, gsb.OBS_DIM), 2.0, dtype=np.float32)
    h1 = np.zeros((1, gsb.GRU_HIDDEN), dtype=np.float32)
    h2 = np.ones((1, gsb.GRU_HIDDEN), dtype=np.float32) * 0.25

    # Part A: non-reconnectable socketpair fails closed after timeout; delayed sentinel 11.0 is never read.
    s_cli, s_srv = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        client = gsb.MPSBatchClient(None, timeout_s=0.05, sock=s_cli)
        with pytest.raises(TimeoutError):
            client.forward_batch(obs1, h1)
        assert client._sock is None
        # Server tries to send delayed sentinel 11.0 on old peer; client already closed its end.
        hdr = gsb._recv_exact(s_srv, gsb.REQ_HDR.size)
        _op, b_sz, _flags, req_id = gsb.REQ_HDR.unpack(hdr)
        _ = gsb._recv_exact(s_srv, b_sz * (gsb.OBS_DIM + gsb.GRU_HIDDEN) * 4)
        sentinel_l = np.full((1, gsb.NUM_ACTIONS), 11.0, dtype=np.float32)
        sentinel_h = np.full((1, gsb.GRU_HIDDEN), 11.0, dtype=np.float32)
        try:
            s_srv.sendall(gsb.REP_HDR.pack(0, 1, req_id) + sentinel_l.tobytes() + sentinel_h.tobytes())
        except OSError:
            pass
        with pytest.raises(ConnectionError):
            client.forward_batch(obs2, h2)
    finally:
        s_srv.close()

    # Part B: reconnectable Unix socket drops timed-out stream, verifies identity, and serves obs2 cleanly.
    with tempfile.TemporaryDirectory(prefix='gs-delay-') as tmp:
        sock = Path(tmp) / 'delay.sock'
        ready = threading.Event()
        ident_obj = {'backend': 'mock-delay', 'pid': 42, 'instance_token': 'tok-a'}
        ident_bytes = json.dumps(ident_obj).encode('utf-8')
        first_fwd_done = threading.Event()

        def delay_server():
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(str(sock))
            srv.listen(8)
            ready.set()
            fwd_count = 0
            try:
                while True:
                    conn, _ = srv.accept()
                    try:
                        while True:
                            try:
                                hdr = gsb._recv_exact(conn, gsb.REQ_HDR.size)
                            except EOFError:
                                break
                            op, b_sz, _flags, req_id = gsb.REQ_HDR.unpack(hdr)
                            if op == gsb.OP_PROBE:
                                conn.sendall(gsb.REP_HDR.pack(0, len(ident_bytes), req_id) + ident_bytes)
                            elif op == gsb.OP_SHUTDOWN:
                                conn.sendall(gsb.REP_HDR.pack(0, 0, req_id))
                                return
                            elif op == gsb.OP_FORWARD:
                                raw = gsb._recv_exact(conn, b_sz * (gsb.OBS_DIM + gsb.GRU_HIDDEN) * 4)
                                obs = np.frombuffer(raw, dtype=np.float32, count=b_sz * gsb.OBS_DIM, offset=0).reshape(b_sz, gsb.OBS_DIM)
                                hin = np.frombuffer(raw, dtype=np.float32, count=b_sz * gsb.GRU_HIDDEN, offset=b_sz * gsb.OBS_DIM * 4).reshape(b_sz, gsb.GRU_HIDDEN)
                                fwd_count += 1
                                if fwd_count == 1:
                                    # Wait until client times out, then write sentinel 11.0 to the stale stream.
                                    time.sleep(0.12)
                                    sent_l = np.full((b_sz, gsb.NUM_ACTIONS), 11.0, dtype=np.float32)
                                    sent_h = np.full((b_sz, gsb.GRU_HIDDEN), 11.0, dtype=np.float32)
                                    try:
                                        conn.sendall(gsb.REP_HDR.pack(0, b_sz, req_id) + sent_l.tobytes() + sent_h.tobytes())
                                    except OSError:
                                        pass
                                    first_fwd_done.set()
                                    break
                                l_out, h_out = _synthetic_model(obs, hin)
                                conn.sendall(gsb.REP_HDR.pack(0, b_sz, req_id) + l_out.tobytes() + h_out.tobytes())
                    finally:
                        conn.close()
            finally:
                srv.close()
                if sock.exists():
                    sock.unlink()

        t = threading.Thread(target=delay_server, daemon=True)
        t.start()
        assert ready.wait(timeout=5.0)
        with gsb.MPSBatchClient(sock, timeout_s=0.05) as c:
            assert c.probe() == ident_obj
            with pytest.raises(TimeoutError):
                c.forward_batch(obs1, h1)
            assert first_fwd_done.wait(timeout=2.0)
            c.timeout_s = 5.0
            l2, h2_out = c.forward_batch(obs2, h2)
            l2_ref, h2_ref = _synthetic_model(obs2, h2)
            assert not np.allclose(l2, 11.0)
            np.testing.assert_allclose(l2, l2_ref, atol=0.0, rtol=0.0)
            np.testing.assert_allclose(h2_out, h2_ref, atol=0.0, rtol=0.0)
            c.shutdown()
        t.join(timeout=5.0)

    # Part C: reconnect refuses if server identity changed.
    with tempfile.TemporaryDirectory(prefix='gs-drift-') as tmp:
        sock = Path(tmp) / 'drift.sock'
        ready1 = threading.Event()
        t1 = threading.Thread(
            target=_run_mock_server,
            args=(sock, [], ready1, 5.0, {'backend': 'mock-batch', 'dtype': 'fp32', 'pid': 10, 'instance_token': 'a'}),
            daemon=True,
        )
        t1.start()
        assert ready1.wait(timeout=5.0)
        c = gsb.MPSBatchClient(sock, timeout_s=5.0)
        assert c.probe()['instance_token'] == 'a'
        c.shutdown()
        t1.join(timeout=5.0)

        ready2 = threading.Event()
        t2 = threading.Thread(
            target=_run_mock_server,
            args=(sock, [], ready2, 5.0, {'backend': 'mock-batch', 'dtype': 'fp32', 'pid': 20, 'instance_token': 'b'}),
            daemon=True,
        )
        t2.start()
        assert ready2.wait(timeout=5.0)
        try:
            with pytest.raises(RuntimeError, match='identity changed'):
                c.forward_batch(obs2, h2)
        finally:
            with gsb.MPSBatchClient(sock, timeout_s=5.0) as stopper:
                stopper.shutdown()
            t2.join(timeout=5.0)


def test_start_server_refuses_occupied_path_and_does_not_stop_foreign_server(monkeypatch, tmp_path):
    fake_home = tmp_path / 'fake-gs'
    fake_py = fake_home / '.venv/bin/python'
    fake_py.parent.mkdir(parents=True, exist_ok=True)
    fake_py.write_text('#!/bin/sh\n')

    # 1) Pre-existing regular file at sock_path is refused and never unlinked.
    reg_file = tmp_path / 'keep-me.txt'
    reg_file.write_text('sentinel-file-contents')
    with pytest.raises(FileExistsError, match='existing path'):
        with gsb.start_server(sock_path=reg_file, home=fake_home, timeout_s=0.3):
            pass
    assert reg_file.read_text() == 'sentinel-file-contents'

    # 2) Already-listening server at sock_path is refused and left alive.
    with tempfile.TemporaryDirectory(prefix='gs-occ-') as short_tmp:
        sock = Path(short_tmp) / 'occ.sock'
        ready = threading.Event()
        t = threading.Thread(
            target=_run_mock_server,
            args=(sock, [], ready, 5.0, {'backend': 'mock-batch', 'dtype': 'fp32', 'pid': 111, 'instance_token': 'foreign'}),
            daemon=True,
        )
        t.start()
        assert ready.wait(timeout=5.0)
        try:
            with pytest.raises(FileExistsError, match='existing path'):
                with gsb.start_server(sock_path=sock, home=fake_home, device='mps', dtype='fp16', timeout_s=0.3):
                    pass
            # Existing mock server is still alive and serving its original identity.
            with gsb.MPSBatchClient(sock, timeout_s=2.0) as probe_c:
                assert probe_c.probe()['instance_token'] == 'foreign'
        finally:
            with gsb.MPSBatchClient(sock, timeout_s=2.0) as stopper:
                stopper.shutdown()
            t.join(timeout=5.0)

    # 3) Competing start where a foreign server binds sock_path after Popen starts:
    #    start_server must neither adopt the foreign identity nor send OP_SHUTDOWN to it.
    with tempfile.TemporaryDirectory(prefix='gs-race-') as short_tmp:
        sock = Path(short_tmp) / 'race.sock'
        foreign_ready = threading.Event()
        foreign_thread = None

        class FakeProc:
            pid = 999999

            def __init__(self, *_a, **_kw):
                nonlocal foreign_thread
                self._terminated = False
                foreign_thread = threading.Thread(
                    target=_run_mock_server,
                    args=(sock, [], foreign_ready, 5.0, {'backend': 'mock-batch', 'dtype': 'fp32', 'pid': 222, 'instance_token': 'other'}),
                    daemon=True,
                )
                foreign_thread.start()
                foreign_ready.wait(timeout=5.0)

            def poll(self):
                return 0 if self._terminated else None

            def terminate(self):
                self._terminated = True

            def kill(self):
                self._terminated = True

            def wait(self, timeout=None):
                del timeout
                return 0

            def communicate(self, timeout=None):
                del timeout
                return '', 'still starting'

        monkeypatch.setattr(gsb.subprocess, 'Popen', FakeProc)
        try:
            with pytest.raises(TimeoutError, match='ownership probe'):
                with gsb.start_server(sock_path=sock, home=fake_home, device='mps', dtype='fp16', timeout_s=0.25):
                    pass
            # Foreign server was NOT stopped by start_server's cleanup.
            with gsb.MPSBatchClient(sock, timeout_s=2.0) as probe_c:
                assert probe_c.probe()['instance_token'] == 'other'
        finally:
            if sock.exists():
                with gsb.MPSBatchClient(sock, timeout_s=2.0) as stopper:
                    stopper.shutdown()
            if foreign_thread is not None:
                foreign_thread.join(timeout=5.0)


def test_batch_seat_sanitizes_view_at_prepare_boundary():
    seen = {}

    class FakeClient:
        def get_board(self, _gid):
            return {'board': {'tiles': [], 'ports': []}}

        def get_state(self, _gid):
            return {
                'game': {'status': 'active'},
                'state': {
                    'currentPlayer': 'red',
                    'turnNumber': 5,
                    'turnOrder': ['red', 'blue', 'white', 'orange'],
                    'isSetupPhase': False,
                    'playedDevCardThisTurn': False,
                    'longestRoadPlayer': None,
                    'largestArmyPlayer': None,
                    'bank': {'wood': 19, 'brick': 19, 'sheep': 19, 'wheat': 19, 'ore': 19},
                    'dice': {'die1': 3, 'die2': 4},
                    'board': {'settlements': [], 'cities': [], 'roads': [], 'robberHex': {'x': 0, 'y': 0, 'z': 0}},
                    'trades': [],
                    'pendingAction': {'type': 'discardResources', 'players': {'red': 4}},
                    'devCardDeck': {'remaining': 12, 'cards': ['knight', 'victoryPoint']},
                    'private_marker': 42,
                    'players': [
                        {'color': 'red', 'hand': {'wood': 8}, 'handSize': 8, 'devCards': {'knight': 1}, 'devCardCount': 1},
                        {'color': 'blue', 'hand': {'ore': 5}, 'handSize': 5, 'devCards': {'victoryPoint': 2}, 'devCardCount': 2},
                    ],
                },
            }

    class FakePolicy:
        def initial(self):
            return np.zeros((1, gsb.GRU_HIDDEN), dtype=np.float32)

    class FakeGame:
        def observation(self, _i):
            return np.zeros(gsb.OBS_DIM, dtype=np.float32)

    class FakeRuntime:
        identity = {'backend': 'mock-batch'}
        policy = FakePolicy()

        def make_board_map(self, board):
            return board

        def make_game(self, _bmap):
            return FakeGame()

        def mirror_into(self, _g, view, _bmap, me, *, mode='turn', trade=None, compose_count=0):
            seen['view'] = view
            seen['mode'] = mode
            seen['me'] = me
            mask = np.zeros(gsb.NUM_ACTIONS, dtype=bool)
            mask[gsb.DISCARD] = True
            return 0, {'red': 0, 'blue': 1, 'white': 2, 'orange': 3}, {'red': 0, 'blue': 0, 'white': 0, 'orange': 0}, mask

        def openhex_filter(self, _g, _view, _me, legal, _mode, _trade):
            return legal

    seat = gsb.BatchSeat(FakeClient(), 'red', FakeRuntime(), online=None)
    res = seat.prepare_step()
    assert res[0] == 'eval'
    assert 'private_marker' not in seen['view']
    assert seen['view']['devCardDeck'] == {'remaining': 12}
    blue = next(p for p in seen['view']['players'] if p['color'] == 'blue')
    assert 'hand' not in blue
    assert 'devCards' not in blue


@pytest.mark.skipif(not HAS_GS, reason='pinned GoodSettler weights/venv not installed locally')
def test_mps_server_fp32_and_fp16_numerical_parity(tmp_path):
    rng = np.random.default_rng(123)
    obs = np.clip(rng.uniform(-0.2, 1.5, size=(8, gsb.OBS_DIM)), 0.0, 1.5).astype(np.float32)
    hin = rng.standard_normal((8, gsb.GRU_HIDDEN)).astype(np.float32) * 0.2

    in_path = tmp_path / 'in.npz'
    ref_path = tmp_path / 'ref.npz'
    np.savez(in_path, obs=obs, hin=hin)
    ref_code = f"""
import numpy as np, torch
from goodsettler.model import load_model
d = np.load({str(in_path)!r})
net = load_model({str(GS_HOME / 'weights')!r}, device='cpu').eval()
with torch.inference_mode():
    logits, _val, hout = net(torch.from_numpy(d['obs']), torch.from_numpy(d['hin']))
np.savez({str(ref_path)!r}, logits=logits.numpy(), hout=hout.numpy(), mps=int(torch.backends.mps.is_available()))
"""
    subprocess.run([str(GS_VENV_PY), '-I', '-c', ref_code], check=True)
    ref = np.load(ref_path)

    with gsb.start_server(home=GS_HOME, device='auto', dtype='fp32', max_batch=32, coalesce_ms=0.5) as (sock, ident):
        assert ident['source'] == gsb.SOURCE_COMMIT
        assert ident['weights_sha256'] == gsb.WEIGHTS_SHA256
        assert ident['config_sha256'] == gsb.CONFIG_SHA256
        assert isinstance(ident.get('pid'), int) and ident.get('instance_token')
        with gsb.MPSBatchClient(sock) as client:
            l_b, h_b = client.forward_batch(obs, hin)
            l_1, h_1 = client.forward_batch(obs[:1], hin[:1])

    # Real server subprocess must also refuse a pre-existing regular file without unlinking it.
    reg = tmp_path / 'existing.txt'
    reg.write_text('do-not-delete')
    res = subprocess.run(
        [str(GS_VENV_PY), '-I', str(gsb.SERVER_SCRIPT), '--sock', str(reg), '--home', str(GS_HOME), '--device', 'cpu'],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode != 0
    assert reg.read_text() == 'do-not-delete'
    assert float(np.max(np.abs(l_b - ref['logits']))) < 5e-5
    assert float(np.max(np.abs(h_b - ref['hout']))) < 5e-5
    assert float(np.max(np.abs(l_1 - ref['logits'][:1]))) < 5e-5
    assert float(np.max(np.abs(h_1 - ref['hout'][:1]))) < 5e-5

    if int(ref['mps']):
        with gsb.start_server(home=GS_HOME, device='mps', dtype='fp16', max_batch=32, coalesce_ms=0.5) as (sock16, ident16):
            assert ident16['dtype'] == 'fp16'
            with gsb.MPSBatchClient(sock16) as client16:
                l16, h16 = client16.forward_batch(obs, hin)
        assert float(np.max(np.abs(l16 - ref['logits']))) < 0.1
        assert float(np.max(np.abs(h16 - ref['hout']))) < 0.05


@pytest.mark.skipif(not (HAS_GS and HAS_OPENHEX), reason='GoodSettler or OpenHex not installed locally')
def test_openhex_arena_exact_action_parity_plugin_and_batched():
    from tools.openhex.arena import play_game

    seeds = [42, 18290000, 18290001]

    def log_hash(table) -> str:
        return hashlib.sha256(json.dumps(table.log, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

    ref_spec = 'plugin:tools.openhex.goodsettler:make:uniform'
    ref_rows = {}
    ref_hashes = {}
    for seed in seeds:
        cap = {}
        row, _ = play_game(seed, 0, [ref_spec] * 4, 5000, capture_replay=lambda t, c=cap: c.setdefault('h', log_hash(t)))
        assert row['healthy'] and not row['truncated']
        ref_rows[seed] = row
        ref_hashes[seed] = cap['h']

    with gsb.start_server(home=GS_HOME, device='auto', dtype='fp32', max_batch=64, coalesce_ms=0.5) as (sock, _ident):
        batch_spec = f'plugin:tools.openhex.goodsettler_batch:make:uniform@{sock}'

        # 1) Drop-in arena.play_game plugin seat.
        for seed in seeds:
            cap = {}
            row, _ = play_game(
                seed, 0, [batch_spec] * 4, 5000,
                capture_replay=lambda t, c=cap: c.setdefault('h', log_hash(t)),
            )
            assert row['healthy'] and not row['truncated']
            assert cap['h'] == ref_hashes[seed], f'drop-in plugin mismatch on seed {seed}'
            for key in ('winner_position', 'vp', 'turns', 'actions'):
                assert row[key] == ref_rows[seed][key]

        # 2) In-worker interleaved multi-game batching across all 3 seeds simultaneously.
        tasks = [(seed, 0, [batch_spec] * 4, 5000) for seed in seeds]
        captured_hashes: list[str] = []
        ordered = gsb.play_games_batched(
            tasks,
            batch_games=len(seeds),
            capture_replay=lambda t: captured_hashes.append(log_hash(t)),
        )
        assert len(ordered) == len(seeds)
        for seed, (row, _think) in zip(seeds, ordered):
            assert row['healthy'] and not row['truncated']
            for key in ('winner_position', 'vp', 'turns', 'actions'):
                assert row[key] == ref_rows[seed][key]
        assert set(captured_hashes) == set(ref_hashes.values())
