"""Unit, build-receipt, numerical parity, and OpenHex arena parity tests for goodsettler_accel."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.openhex import goodsettler_accel as gsa  # noqa: E402
from tools.openhex.client import REFERENCE  # noqa: E402


def _make_synthetic_weights(seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    for name, shape in gsa.TENSOR_SPECS:
        if name == 'logit_scale':
            arr = np.array([4.5, 5.0, 5.5, 6.0], dtype=np.float32)
        elif 'ln' in name and name.endswith('weight') or name in ('out_norm.weight', 'read_norm.weight'):
            arr = np.ones(shape, dtype=np.float32)
        elif name.endswith('bias'):
            arr = rng.normal(0.0, 0.05, size=shape).astype(np.float32)
        else:
            arr = rng.normal(0.0, 0.05, size=shape).astype(np.float32)
        out.append(np.ascontiguousarray(arr, dtype=np.float32))
    return out


def test_build_verify_and_tamper_detection(tmp_path):
    target = tmp_path / 'accel-build'
    receipt = gsa.build(target)
    binary, verified = gsa.verify(target)
    assert binary.is_file()
    assert verified == receipt
    assert receipt['source_sha256'] == hashlib.sha256(gsa.CPP_SOURCE.read_bytes()).hexdigest()

    # Refuses rebuilding over an existing receipt.
    with pytest.raises(FileExistsError):
        gsa.build(target)

    # Tampering with the compiled binary fails closed (unlink first so an active inode is never mutated).
    raw = binary.read_bytes()
    binary.unlink()
    binary.write_bytes(raw[:-1] + bytes([raw[-1] ^ 0xFF]))
    with pytest.raises(ValueError, match='differs from its local build receipt'):
        gsa.verify(target)


def test_reproducible_binary_sha(tmp_path):
    r1 = gsa.build(tmp_path / 'build-a')
    r2 = gsa.build(tmp_path / 'build-b')
    assert r1['source_sha256'] == r2['source_sha256']
    assert r1['binary_sha256'] == r2['binary_sha256']
    assert r1['accelerate'] == r2['accelerate']


def test_concurrent_first_build_no_race(tmp_path):
    target = tmp_path / 'shared-first-build'

    def worker(_i: int):
        path, receipt = gsa.ensure_built(target)
        return str(path), receipt['binary_sha256']

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(worker, range(4)))
    assert len(set(results)) == 1
    assert (target / 'build.json').is_file()


def test_synthetic_masked_and_batched_parity(tmp_path):
    target = tmp_path / 'accel-synth'
    lib, _ = gsa.load_accel_lib(target)
    weights = _make_synthetic_weights(7)
    ptrs = (ctypes.c_void_p * len(weights))(*(w.ctypes.data for w in weights))
    handle = lib.gs_accel_create(ptrs)
    assert handle
    try:
        rng = np.random.default_rng(123)
        B = 4
        obs = np.ascontiguousarray(rng.uniform(0.0, 1.0, size=(B, gsa.OBS_SIZE)), dtype=np.float32)
        h_in = np.ascontiguousarray(rng.normal(0.0, 0.5, size=(B, gsa.GRU_HIDDEN)), dtype=np.float32)

        # Full unmasked batched forward
        logits_full = np.empty((B, gsa.NUM_ACTIONS), dtype=np.float32)
        h_full = np.empty((B, gsa.GRU_HIDDEN), dtype=np.float32)
        lib.gs_accel_forward_batch(handle, B, obs.ctypes.data, h_in.ctypes.data,
                                   None, logits_full.ctypes.data, h_full.ctypes.data)

        # Batch-1 unmasked must match batched rows closely
        for b in range(B):
            o1 = np.ascontiguousarray(obs[b:b + 1])
            h1 = np.ascontiguousarray(h_in[b:b + 1])
            l1 = np.empty((1, gsa.NUM_ACTIONS), dtype=np.float32)
            ho1 = np.empty((1, gsa.GRU_HIDDEN), dtype=np.float32)
            lib.gs_accel_forward_batch(handle, 1, o1.ctypes.data, h1.ctypes.data,
                                       None, l1.ctypes.data, ho1.ctypes.data)
            assert np.max(np.abs(l1[0] - logits_full[b])) < 1e-4
            assert np.max(np.abs(ho1[0] - h_full[b])) < 1e-4

        # Mask-gated pruning: exact match on every legal action + exact GRU hidden state.
        masks = np.zeros((B, gsa.NUM_ACTIONS), dtype=np.uint8)
        masks[0, [180]] = 1                             # forced move (n_legal == 1)
        masks[1, [181, 210, 235]] = 1                   # non-entity moves only
        masks[2, [5, 12, 60, 115, 190, 181]] = 1        # all 4 entity families active
        masks[3, [108, 120, 181]] = 1                   # roads + endTurn
        logits_masked = np.empty((B, gsa.NUM_ACTIONS), dtype=np.float32)
        h_masked = np.empty((B, gsa.GRU_HIDDEN), dtype=np.float32)
        lib.gs_accel_forward_batch(handle, B, obs.ctypes.data, h_in.ctypes.data,
                                   masks.ctypes.data, logits_masked.ctypes.data, h_masked.ctypes.data)

        assert np.allclose(h_masked, h_full, atol=1e-5)
        for b in range(1, B):
            legal_idx = np.flatnonzero(masks[b])
            assert np.max(np.abs(logits_masked[b, legal_idx] - logits_full[b, legal_idx])) < 1e-5
            assert int(legal_idx[np.argmax(logits_masked[b, legal_idx])]) == int(
                legal_idx[np.argmax(logits_full[b, legal_idx])]
            )
    finally:
        lib.gs_accel_destroy(handle)


def test_option_validation():
    with pytest.raises(ValueError, match='unknown GoodSettler option'):
        gsa.make(client=None, color='red', seed=0, arg='invalid')


def test_policy_rejects_malformed_shapes_without_native_dispatch():
    calls = []

    class SpyLib:
        def gs_accel_forward_batch(self, *args):
            calls.append(('forward', args))

        def gs_accel_pack_features(self, *args):
            calls.append(('pack', args))

    pol = gsa.AccelPolicy.__new__(gsa.AccelPolicy)
    pol.lib = SpyLib()
    pol._handle = 12345
    pol._obs_buf = np.empty((1, gsa.OBS_SIZE), dtype=np.float32)
    pol._logits_buf = np.empty((1, gsa.NUM_ACTIONS), dtype=np.float32)
    pol._h_buf = np.empty((1, gsa.GRU_HIDDEN), dtype=np.float32)
    pol._mask_buf = np.empty((1, gsa.NUM_ACTIONS), dtype=np.uint8)

    ok_obs = np.zeros(gsa.OBS_SIZE, dtype=np.float32)
    ok_h = np.zeros((1, gsa.GRU_HIDDEN), dtype=np.float32)
    ok_mask = np.ones(gsa.NUM_ACTIONS, dtype=np.uint8)

    # Batch-1 logits(): undersized hidden, broadcastable obs/mask, wrong ranks.
    for bad_obs, bad_h, bad_mask in (
        (ok_obs, np.zeros(1, dtype=np.float32), None),
        (ok_obs, np.zeros((1, 1), dtype=np.float32), None),
        (ok_obs, np.zeros((2, gsa.GRU_HIDDEN), dtype=np.float32), None),
        (np.zeros(1, dtype=np.float32), ok_h, None),
        (np.zeros((1, gsa.OBS_SIZE), dtype=np.float32), ok_h, None),
        (np.zeros(gsa.OBS_SIZE - 1, dtype=np.float32), ok_h, None),
        (ok_obs, ok_h, np.ones(1, dtype=np.uint8)),
        (ok_obs, ok_h, np.ones((1, gsa.NUM_ACTIONS), dtype=np.uint8)),
        (ok_obs, ok_h, np.ones(gsa.NUM_ACTIONS - 1, dtype=np.uint8)),
    ):
        with pytest.raises(ValueError):
            pol.logits(bad_obs, bad_h, bad_mask)

    # Batched forward_batch(): empty batch, mismatched batch/columns, bad mask.
    for bad_obs, bad_h, bad_mask in (
        (np.zeros((0, gsa.OBS_SIZE), dtype=np.float32), np.zeros((0, gsa.GRU_HIDDEN), dtype=np.float32), None),
        (ok_obs, ok_h, None),
        (np.zeros((2, gsa.OBS_SIZE), dtype=np.float32), ok_h, None),
        (np.zeros((1, gsa.OBS_SIZE), dtype=np.float32), np.zeros((1, 1), dtype=np.float32), None),
        (np.zeros((1, gsa.OBS_SIZE), dtype=np.float32), ok_h, np.ones((1, 1), dtype=np.uint8)),
    ):
        with pytest.raises(ValueError):
            pol.forward_batch(bad_obs, bad_h, bad_mask)

    # pack_features(): wrong feature dim / empty / 3D.
    for bad_obs in (
        np.zeros(1, dtype=np.float32),
        np.zeros((0, gsa.OBS_SIZE), dtype=np.float32),
        np.zeros((1, 1, gsa.OBS_SIZE), dtype=np.float32),
    ):
        with pytest.raises(ValueError):
            pol.pack_features(bad_obs)

    assert calls == []

    # Valid shapes do dispatch cleanly.
    pol.logits(ok_obs, ok_h, ok_mask)
    pol.logits(ok_obs, np.zeros(gsa.GRU_HIDDEN, dtype=np.float32), None)
    assert len(calls) == 2


def test_accel_seat_sanitizes_view_at_decide_boundary():
    seen = {}

    class FakeClient:
        def __init__(self):
            self.submitted = []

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

        def submit_action(self, _gid, action):
            self.submitted.append(action)
            return {'success': True}

        def sleep(self, _s):
            pass

    class FakePolicy:
        def initial(self):
            return np.zeros((1, gsa.GRU_HIDDEN), dtype=np.float32)

    class FakeRuntime:
        identity = {'backend': 'accel-fp32'}
        policy = FakePolicy()

        def make_board_map(self, board):
            return board

        def make_game(self, bmap):
            return bmap

        def decide(self, _seat_state, view, mode, trade, me):
            seen['view'] = view
            seen['mode'] = mode
            seen['trade'] = trade
            seen['me'] = me
            return {'type': 'discardResources', 'resources': {'wood': 4}}, 0, 0.5

    client = FakeClient()
    seat = gsa.AccelSeat(client, 'red', FakeRuntime(), online=None)
    assert seat.step() == 'acted'
    assert seen['mode'] == 'turn'
    assert seen['me'] == 'red'
    assert 'private_marker' not in seen['view']
    assert seen['view']['devCardDeck'] == {'remaining': 12}
    blue = next(p for p in seen['view']['players'] if p['color'] == 'blue')
    assert 'hand' not in blue
    assert 'devCards' not in blue


@pytest.mark.skipif(not (gsa.HOME / 'weights/model.safetensors').exists() or not (gsa.HOME / '.venv/bin/python').exists(),
                    reason='requires local pinned GoodSettler weights and venv')
def test_feature_and_model_parity_vs_pytorch(tmp_path):
    # Generate 16 real game observations and PyTorch reference outputs inside the GS venv.
    ref_out = tmp_path / 'pt_ref.npz'
    subprocess.run([
        str(gsa.HOME / '.venv/bin/python'), '-I', '-c', f"""
import numpy as np, torch
torch.set_num_threads(1)
from goodsettler.engine import Game
from goodsettler.features import augment_numpy
from goodsettler.model import load_model
net = load_model({str(gsa.HOME / 'weights')!r}, device='cpu').eval()
g = Game(seed=42)
obs_list, feat_list, hin_list, logits_list, hout_list, masks_list = [], [], [], [], [], []
h = net.initial_hidden(1)
with torch.inference_mode():
    for step in range(24):
        if g.done:
            break
        p = g.actor
        mask = g.legal_mask()
        obs = g.observation(p)
        l, _, h_next = net(torch.as_tensor(obs, dtype=torch.float32)[None], h)
        obs_list.append(obs)
        feat_list.append(augment_numpy(obs))
        hin_list.append(h[0].numpy())
        logits_list.append(l[0].numpy())
        hout_list.append(h_next[0].numpy())
        masks_list.append(mask.astype(np.uint8))
        idx = np.flatnonzero(mask)
        g.step(int(idx[np.argmax(l[0].numpy()[idx])]))
        h = h_next
np.savez({str(ref_out)!r},
         obs=np.stack(obs_list), feat=np.stack(feat_list), hin=np.stack(hin_list),
         logits=np.stack(logits_list), hout=np.stack(hout_list), masks=np.stack(masks_list))
"""], check=True, env={**os.environ, 'OMP_NUM_THREADS': '1', 'VECLIB_MAXIMUM_THREADS': '1'})

    ref = np.load(ref_out)
    pol = gsa.AccelPolicy(gsa.HOME / 'weights/model.safetensors', build_dir=tmp_path / 'build')
    try:
        feat_cpp = pol.pack_features(ref['obs'])
        assert np.max(np.abs(feat_cpp - ref['feat'])) < 1e-5

        logits_b, hout_b = pol.forward_batch(ref['obs'], ref['hin'], None)
        assert np.max(np.abs(logits_b - ref['logits'])) < 3e-5
        assert np.max(np.abs(hout_b - ref['hout'])) < 1e-5

        # Masked evaluation must give 0 flips and match PyTorch GRU state.
        logits_m, hout_m = pol.forward_batch(ref['obs'], ref['hin'], ref['masks'])
        assert np.max(np.abs(hout_m - ref['hout'])) < 1e-5
        for i in range(len(ref['obs'])):
            idx = np.flatnonzero(ref['masks'][i])
            if len(idx) > 1:
                assert int(idx[np.argmax(logits_m[i, idx])]) == int(idx[np.argmax(ref['logits'][i, idx])])
    finally:
        pol.close()


@pytest.mark.skipif(not REFERENCE.exists() or not (gsa.HOME / 'weights/model.safetensors').exists(),
                    reason='requires local weights and OpenHex reference engine')
def test_openhex_arena_exact_action_parity():
    from tools.openhex.arena import play_game

    def run_digest(spec, seed):
        captured = {}

        def capture(table):
            captured['log'] = hashlib.sha256(
                json.dumps(table.log, sort_keys=True, separators=(',', ':')).encode()
            ).hexdigest()

        row, _ = play_game(seed, 0, [spec] * 4, 5000, capture_replay=capture)
        assert row['healthy'] and not row['truncated'] and not any(row['rejected'])
        return row, captured['log']

    for seed in (42, 18290000, 18290001):
        ref_row, ref_hash = run_digest('plugin:tools.openhex.goodsettler:make:uniform', seed)
        acc_row, acc_hash = run_digest('plugin:tools.openhex.goodsettler_accel:make:uniform', seed)
        assert acc_hash == ref_hash
        assert (acc_row['vp'], acc_row['actions'], acc_row['turns'], acc_row['winner_position']) == (
            ref_row['vp'], ref_row['actions'], ref_row['turns'], ref_row['winner_position']
        )
        rt_ident = acc_row['plugin_diagnostics']['0']['runtime']
        assert rt_ident['backend'] == 'accel-fp32'
        assert isinstance(rt_ident['accelerate'], bool)
