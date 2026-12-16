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


def _run_mock_server(sock_path: Path, seen_batches: list[int], ready: threading.Event, coalesce_ms: float = 20.0):
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(32)
    srv.setblocking(False)
    sel = selectors.DefaultSelector()
    sel.register(srv, selectors.EVENT_READ)
    identity_bytes = json.dumps({'backend': 'mock-batch', 'dtype': 'fp32'}).encode('utf-8')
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
            op, b_sz, _ = gsb.REQ_HDR.unpack(hdr)
            if op == gsb.OP_PROBE:
                conn.sendall(gsb.REP_HDR.pack(0, len(identity_bytes)) + identity_bytes)
            elif op == gsb.OP_SHUTDOWN:
                conn.sendall(gsb.REP_HDR.pack(0, 0))
                running = False
            elif op == gsb.OP_FORWARD:
                n_obs = b_sz * gsb.OBS_DIM * 4
                n_h = b_sz * gsb.GRU_HIDDEN * 4
                raw = recv_exact(conn, n_obs + n_h)
                obs = np.frombuffer(raw, dtype=np.float32, count=b_sz * gsb.OBS_DIM, offset=0).reshape(b_sz, gsb.OBS_DIM)
                hin = np.frombuffer(raw, dtype=np.float32, count=b_sz * gsb.GRU_HIDDEN, offset=n_obs).reshape(b_sz, gsb.GRU_HIDDEN)
                pending.append((conn, b_sz, obs, hin))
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
                obs_b = np.concatenate([x[2] for x in pending], axis=0)
                h_b = np.concatenate([x[3] for x in pending], axis=0)
                seen_batches.append(obs_b.shape[0])
                l_all, h_all = _synthetic_model(obs_b, h_b)
                off = 0
                for conn, b_sz, _, _ in pending:
                    ls = np.ascontiguousarray(l_all[off:off + b_sz], dtype=np.float32)
                    hs = np.ascontiguousarray(h_all[off:off + b_sz], dtype=np.float32)
                    off += b_sz
                    conn.sendall(gsb.REP_HDR.pack(0, b_sz) + ls.tobytes() + hs.tobytes())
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
        with gsb.MPSBatchClient(sock) as client:
            l_b, h_b = client.forward_batch(obs, hin)
            l_1, h_1 = client.forward_batch(obs[:1], hin[:1])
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
