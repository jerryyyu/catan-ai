"""Tests for tools/openhex/v3_accel.py and tools/openhex/v3_accel.cpp."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from catan_ai.bots import make_policy
from catan_ai.encoding import encode_world
from catan_ai.engine import Game
from catan_ai.observation import Observation
from tools.openhex import v3_accel as v3a


# ---------------------------------------------------------------------------------------------
# Independent pure-NumPy reference implementations
# ---------------------------------------------------------------------------------------------

def _ref_extend_v3(rows, ctx):
    x = np.asarray(rows, dtype=np.float64)
    n = len(x)
    nbr, nbe, e_u, e_v, _ = v3a._topology()
    edges = np.stack([e_u, e_v], axis=1)
    inc = np.zeros((72, 54), dtype=np.float64)
    inc[np.arange(72), e_u] = 1.0
    inc[np.arange(72), e_v] = 1.0

    out = np.zeros((n, v3a.WIDTH), dtype=np.float64)
    out[:, :v3a.V2_WIDTH] = x
    vb = x[:, v3a.V0:v3a.E0].reshape(n, 54, 14)
    build = (vb[:, :, 0:8:2] + vb[:, :, 1:8:2]) > 0
    road = x[:, v3a.E0:v3a.P0].reshape(n, 72, 4) > 0
    occ = build.any(-1)
    occ_p = np.concatenate([occ, np.zeros((n, 1), dtype=bool)], axis=1)
    open_ = ~occ & ~occ_p[:, nbr].any(-1)
    touch = np.einsum('nek,ev->nvk', road.astype(np.float64), inc) > 0
    setup = ctx.phase in ('setup_settlement', 'setup_road')
    buildable = open_ & (True if setup else touch[:, :, 0])
    vx = out[:, v3a.XV0:v3a.XE0].reshape(n, 54, 6)
    vx[:, :, 0] = open_
    vx[:, :, 1] = buildable
    any_road = road.any(-1)
    for k in range(4):
        other_occ = occ & ~build[:, :, k]
        other_road = any_road & ~road[:, :, k]
        ok_edge = np.concatenate([~other_road, np.zeros((n, 1), dtype=bool)], axis=1)[:, nbe]
        d = np.where(build[:, :, k] | touch[:, :, k], 0, 5).astype(np.int64)
        for _ in range(5):
            src = np.concatenate([np.where(other_occ, 5, d), np.full((n, 1), 5)], axis=1)
            cand = np.where(ok_edge, src[:, nbr] + 1, 5).min(-1)
            d = np.minimum(d, np.minimum(cand, 5))
        vx[:, :, 2 + k] = d / 5.0
    if ctx.phase == 'setup_road':
        pv = ctx.pending_vertex
        eb = ~any_road & ((edges[:, 0] == pv) | (edges[:, 1] == pv))[None, :]
    elif ctx.phase == 'setup_settlement':
        eb = np.zeros((n, 72), dtype=bool)
    else:
        mine_ok = build[:, :, 0] | (touch[:, :, 0] & ~(occ & ~build[:, :, 0]))
        eb = ~any_road & (mine_ok[:, edges[:, 0]] | mine_ok[:, edges[:, 1]])
    out[:, v3a.XE0:v3a.XP0] = eb

    pcols = v3a.P0 + np.arange(4) * 27
    dev_counts = np.rint(x[:, pcols + 8] * 25.0)
    knights = np.rint(x[:, pcols + 7] * 14.0)
    own = np.rint(x[:, v3a.G0:v3a.G0 + 5])
    root_own = own if ctx.root_own is None else np.asarray(ctx.root_own, dtype=np.float64)[None, :]
    root_knights = knights[:, 0] if ctx.root_knights is None else float(ctx.root_knights)
    delta = own - root_own
    bought_line = np.clip(delta, 0, None)
    played_line = np.clip(-delta[:, 2:5], 0, None)
    knights_line = np.clip(knights[:, 0] - root_knights, 0, None)
    played = np.broadcast_to(np.asarray(ctx.played, dtype=np.float64), (n, 4, 3)).copy()
    played[:, 0, :] += played_line
    px = out[:, v3a.XP0:v3a.XG0].reshape(n, 4, 9)
    px[:, :, 0:3] = played / 2.0
    deck = np.asarray((5, 14, 2, 2, 2), dtype=np.float64)
    pool = np.empty((n, 5), dtype=np.float64)
    pool[:, 0] = 5.0 - own[:, 0]
    pool[:, 1] = 14.0 - own[:, 1] - knights.sum(1)
    pool[:, 2:5] = np.asarray((2.0, 2.0, 2.0))[None, :] - own[:, 2:5] - played.sum(1)
    pool = np.clip(pool, 0, None)
    total = pool.sum(1, keepdims=True)
    share = np.divide(pool, total, out=np.zeros_like(pool), where=total > 0)
    held = np.empty((n, 4, 5), dtype=np.float64)
    held[:, 0, :] = own
    held[:, 1:, :] = dev_counts[:, 1:, None] * share[:, None, :]
    px[:, :, 3:8] = held / deck
    px[:, 0, 8] = own[:, 0] > 0
    u = pool.sum(1)[:, None]
    k_vp = pool[:, 0][:, None]
    h_opp = dev_counts[:, 1:]
    none = np.ones_like(h_opp)
    for i in range(int(h_opp.max(initial=0))):
        step = np.divide(np.clip(u - k_vp - i, 0, None), u - i, out=np.zeros_like(none), where=u - i > 0)
        none = np.where(h_opp > i, none * step, none)
    px[:, 1:, 8] = np.where(k_vp > 0, 1.0 - none, 0.0)

    g = out[:, v3a.XG0:v3a.WIDTH]
    g[:, 0:5] = pool / deck[None, :]
    g[:, 5] = np.clip(25.0 - dev_counts.sum(1) - knights.sum(1) - played.sum((1, 2)), 0, None) / 25.0
    g[:, 6] = float(ctx.rolled)
    g[:, 7] = np.where(ctx.played_development | (played_line.sum(1) > 0) | (knights_line > 0), 1.0, 0.0)
    bought = np.asarray(ctx.bought, dtype=np.float64)[None, :] + bought_line
    g[:, 8] = bought.sum(1)
    g[:, 9:13] = np.clip(own[:, 1:5] - bought[:, 1:5], 0, None)
    if ctx.phase in v3a.PHASES:
        g[:, 13 + v3a.PHASES.index(ctx.phase)] = 1.0
    g[:, 22] = ctx.free_roads / 2.0
    if ctx.offer is not None:
        proposer, recipient, give, want = ctx.offer
        g[:, 23 + proposer] = 1.0
        g[:, 27 + recipient] = 1.0
        g[:, 31:36] = np.asarray(give, dtype=np.float64) / 19.0
        g[:, 36:41] = np.asarray(want, dtype=np.float64) / 19.0
    return out


def _make_synthetic_v3_weights(seed: int = 1234, *, storage_dtype=np.float64):
    rng = np.random.default_rng(seed)
    tidx, pidx, gidx = v3a.v3_token_index()
    d, ffn = 128, 256
    w = {
        'tile.weight': rng.normal(0, 0.05, (d, tidx.shape[1])).astype(storage_dtype),
        'tile.bias': rng.normal(0, 0.05, (d,)).astype(storage_dtype),
        'player.weight': rng.normal(0, 0.05, (d, pidx.shape[1])).astype(storage_dtype),
        'player.bias': rng.normal(0, 0.05, (d,)).astype(storage_dtype),
        'glob.weight': rng.normal(0, 0.05, (d, gidx.shape[0])).astype(storage_dtype),
        'glob.bias': rng.normal(0, 0.05, (d,)).astype(storage_dtype),
        'pos': rng.normal(0, 0.25, (24, d)).astype(storage_dtype),
        'kind': rng.normal(0, 0.25, (3, d)).astype(storage_dtype),
        'norm.weight': rng.uniform(0.8, 1.2, (d,)).astype(storage_dtype),
        'norm.bias': rng.normal(0, 0.05, (d,)).astype(storage_dtype),
        'head.weight': rng.normal(0, 0.05, (1, d)).astype(storage_dtype),
        'head.bias': rng.normal(0, 0.05, (1,)).astype(storage_dtype),
    }
    for i in range(4):
        p = f'encoder.layers.{i}'
        w[f'{p}.norm1.weight'] = rng.uniform(0.8, 1.2, (d,)).astype(storage_dtype)
        w[f'{p}.norm1.bias'] = rng.normal(0, 0.05, (d,)).astype(storage_dtype)
        w[f'{p}.self_attn.in_proj_weight'] = rng.normal(0, 0.05, (3 * d, d)).astype(storage_dtype)
        w[f'{p}.self_attn.in_proj_bias'] = rng.normal(0, 0.05, (3 * d,)).astype(storage_dtype)
        w[f'{p}.self_attn.out_proj.weight'] = rng.normal(0, 0.05, (d, d)).astype(storage_dtype)
        w[f'{p}.self_attn.out_proj.bias'] = rng.normal(0, 0.05, (d,)).astype(storage_dtype)
        w[f'{p}.norm2.weight'] = rng.uniform(0.8, 1.2, (d,)).astype(storage_dtype)
        w[f'{p}.norm2.bias'] = rng.normal(0, 0.05, (d,)).astype(storage_dtype)
        w[f'{p}.linear1.weight'] = rng.normal(0, 0.05, (ffn, d)).astype(storage_dtype)
        w[f'{p}.linear1.bias'] = rng.normal(0, 0.05, (ffn,)).astype(storage_dtype)
        w[f'{p}.linear2.weight'] = rng.normal(0, 0.05, (d, ffn)).astype(storage_dtype)
        w[f'{p}.linear2.bias'] = rng.normal(0, 0.05, (d,)).astype(storage_dtype)
    mean = rng.normal(0, 0.2, (v3a.WIDTH,)).astype(storage_dtype)
    sd = rng.uniform(0.5, 2.0, (v3a.WIDTH,)).astype(storage_dtype)
    return w, mean, sd, (tidx, pidx, gidx)


def _ref_tiles_forward_f64(w, mean, sd, tokens, rows, *, standardize=True):
    tidx, pidx, gidx = tokens
    wf = {k: np.asarray(v, dtype=np.float64) for k, v in w.items()}
    mf, sf = np.asarray(mean, dtype=np.float64), np.asarray(sd, dtype=np.float64)
    x = np.asarray(rows, dtype=np.float64)
    if standardize:
        x = (x - mf) / sf
    types = np.asarray([0] * 19 + [1] * 4 + [2])
    embed = wf['pos'] + wf['kind'][types]

    def ln(h, name):
        mu = h.mean(-1, keepdims=True)
        diff = h - mu
        var = (diff * diff).mean(-1, keepdims=True)
        return diff / np.sqrt(var + 1e-5) * wf[f'{name}.weight'] + wf[f'{name}.bias']

    def lin(h, name):
        return h @ wf[f'{name}.weight'].T + wf[f'{name}.bias']

    h = np.concatenate([lin(x[:, tidx], 'tile'), lin(x[:, pidx], 'player'), lin(x[:, gidx], 'glob')[:, None]], 1) + embed
    for i in range(4):
        p = f'encoder.layers.{i}'
        hn = ln(h, f'{p}.norm1')
        qkv = hn @ wf[f'{p}.self_attn.in_proj_weight'].T + wf[f'{p}.self_attn.in_proj_bias']
        n = len(h)
        q, k, v = (qkv[..., j * 128:(j + 1) * 128].reshape(n, 24, 4, 32).transpose(0, 2, 1, 3) for j in range(3))
        s = q @ k.transpose(0, 1, 3, 2) / np.sqrt(32.0)
        s = np.exp(s - s.max(-1, keepdims=True))
        a = (s / s.sum(-1, keepdims=True)) @ v
        h = h + lin(a.transpose(0, 2, 1, 3).reshape(n, 24, 128), f'{p}.self_attn.out_proj')
        f = np.maximum(lin(ln(h, f'{p}.norm2'), f'{p}.linear1'), 0.0)
        h = h + lin(f, f'{p}.linear2')
    return lin(ln(h[:, -1], 'norm'), 'head')[:, 0]


# ---------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------

def test_build_and_tamper_detection(tmp_path: Path):
    build_dir = tmp_path / 'v3-build'
    receipt = v3a.build_library(build_dir)
    assert receipt['binary'] == v3a.BINARY_NAME
    assert 'compile_flags' in receipt
    assert receipt.get('compiler_version')
    lib, loaded = v3a.load_library(build_dir)
    assert loaded['binary_sha256'] == receipt['binary_sha256']
    assert lib.v3_accel_has_accelerate() in (0, 1)

    # Test tamper detection & rebuild in a separate non-dlopen'd directory.
    tamper_dir = tmp_path / 'v3-tamper'
    receipt2 = v3a.build_library(tamper_dir)
    assert receipt2['binary_sha256'] == receipt['binary_sha256']
    (tamper_dir / v3a.BINARY_NAME).unlink()
    # Leftover build.json with missing binary must rebuild cleanly instead of raising FileExistsError.
    rebuilt_missing = v3a.build_library(tamper_dir)
    assert rebuilt_missing['binary_sha256'] == receipt['binary_sha256']

    (tamper_dir / v3a.BINARY_NAME).unlink()
    (tamper_dir / v3a.BINARY_NAME).write_bytes(b'corrupted')
    rebuilt = v3a.build_library(tamper_dir)
    assert rebuilt['binary_sha256'] == receipt['binary_sha256']


def test_extend_v3_exact_parity_all_phases_and_blocking():
    game = Game.new(list('abcd'), 77)
    bots = [make_policy('heuristic', i + 10) for i in range(4)]
    rows = []
    for _ in range(180):
        if game.winner is not None:
            break
        s = game.current
        view = Observation.for_policy(game, s, bots[s])
        rows.append(encode_world(game, s))
        game.apply(s, bots[s].choose(view, s))

    base_arr = np.asarray(rows[-16:], dtype=np.float64)
    batch = np.concatenate([base_arr[:4], np.repeat(base_arr[4:5], 5, axis=0), base_arr[5:]], axis=0)
    batch[0, v3a.P0 + 27 + 8] = 6.0 / 25.0
    batch[1, v3a.G0:v3a.G0 + 5] = [5.0, 14.0, 2.0, 2.0, 2.0]  # empty unseen pool

    contexts = [
        v3a.V3Context(((0, 0, 0),) * 4, 'setup_settlement', False, False, 0, None, None, (0,) * 5),
        v3a.V3Context(((0, 0, 0),) * 4, 'setup_road', False, False, 0, None, 12, (0,) * 5),
        v3a.V3Context(((0, 0, 0),) * 4, 'setup_road', False, False, 0, None, None, (0,) * 5),
        v3a.V3Context(((1, 0, 1), (0, 1, 0), (0, 0, 1), (1, 1, 0)), 'actions', True, False, 2, None, None,
                      (0, 1, 0, 0, 0), root_own=(0, 1, 1, 0, 1), root_knights=1),
        v3a.V3Context(((0, 1, 0), (1, 0, 0), (0, 0, 0), (0, 0, 1)), 'trade_response', True, True, 0,
                      (2, 0, (1, 0, 2, 0, 0), (0, 1, 0, 0, 1)), None, (0,) * 5),
    ]
    for ctx in contexts:
        ref = _ref_extend_v3(batch, ctx)
        got_f64 = v3a.extend_v3(batch, ctx, dtype='float64')
        got_f32 = v3a.extend_v3(batch, ctx, dtype='float32')
        got_f32_in = v3a.extend_v3(batch.astype(np.float32), ctx, dtype='float32')
        assert np.array_equal(got_f64, ref), f'f64 mismatch for phase={ctx.phase}'
        assert np.array_equal(got_f32, ref.astype(np.float32)), f'f32 mismatch for phase={ctx.phase}'
        assert np.allclose(got_f32_in, ref.astype(np.float32), atol=1e-6), f'f32-in mismatch for phase={ctx.phase}'

    empty = v3a.extend_v3(np.empty((0, v3a.V2_WIDTH), dtype=np.float64), contexts[0], dtype='float32')
    assert empty.shape == (0, v3a.WIDTH) and empty.dtype == np.float32
    with pytest.raises(ValueError):
        v3a.extend_v3(np.zeros((2, 100), dtype=np.float64), contexts[0])


def test_tiles_v3_accel_net_f64_parity_static_mixed_and_cache():
    # Pass float32 weights into from_arrays to verify embedding is cast to float64 before adding.
    w, mean, sd, tokens = _make_synthetic_v3_weights(seed=2026, storage_dtype=np.float32)
    rng = np.random.default_rng(77)

    x_same = rng.normal(0.0, 1.0, (40, v3a.WIDTH))
    x_same[1:, :1196] = x_same[0, :1196]
    x_same[1:, 1324:1720] = x_same[0, 1324:1720]

    x_mix = rng.normal(0.0, 1.0, (40, v3a.WIDTH))
    x_mix[1:10, :1196] = x_mix[0, :1196]
    x_mix[1:10, 1324:1720] = x_mix[0, 1324:1720]

    eng = v3a.TilesV3AccelNet.from_arrays(w, mean, sd, tokens=tokens, dtype='float64')
    assert eng.backend_label.endswith('-f64')
    with pytest.raises(ValueError, match='float64 only'):
        v3a.TilesV3AccelNet.from_arrays(w, mean, sd, tokens=tokens, dtype='float32')

    for standardize in (True, False):
        for batch in (x_same[:1], x_same[:3], x_same[:16], x_same, x_mix[:5], x_mix):
            ref = _ref_tiles_forward_f64(w, mean, sd, tokens, batch, standardize=standardize)
            fn = eng.logits if standardize else eng.forward_standardized
            out_cached = fn(batch, use_static_cache=True)
            out_uncached = fn(batch, use_static_cache=False)
            assert np.max(np.abs(out_cached - ref)) < 1e-11
            assert np.max(np.abs(out_uncached - ref)) < 1e-11

    # Verify LRU eviction (10 distinct boards > 8 slots) and exact memcmp key safety (1-ULP & -0.0).
    eng.clear_cache()
    boards = [rng.normal(0.0, 1.0, (4, v3a.WIDTH)) for _ in range(10)]
    for b_arr in boards:
        b_arr[1:, :1196] = b_arr[0, :1196]
        b_arr[1:, 1324:1720] = b_arr[0, 1324:1720]
        got = eng.logits(b_arr)
        ref = _ref_tiles_forward_f64(w, mean, sd, tokens, b_arr, standardize=True)
        assert np.max(np.abs(got - ref)) < 1e-11
    assert eng.cache_stats()['board_cache_misses'] == 10

    _ = eng.logits(boards[-1])
    assert eng.cache_stats()['board_cache_hits'] == 1
    mutated = boards[-1].copy()
    mutated[:, 152] = np.nextafter(mutated[:, 152], np.inf)
    got_mut = eng.logits(mutated)
    ref_mut = _ref_tiles_forward_f64(w, mean, sd, tokens, mutated, standardize=True)
    assert np.max(np.abs(got_mut - ref_mut)) < 1e-11
    assert eng.cache_stats()['board_cache_misses'] == 11


def test_from_npz_f64_parity_from_float32_export(tmp_path: Path):
    """Export float32 weights in tiles_v3.py format and verify from_npz float64 matches < 1e-11."""
    w, mean, sd, tokens = _make_synthetic_v3_weights(seed=909, storage_dtype=np.float32)
    tidx, pidx, gidx = tokens
    types = np.asarray([0] * 19 + [1] * 4 + [2], dtype=np.int64)
    rng = np.random.default_rng(12)
    parity_x = rng.normal(0.0, 1.0, (16, v3a.WIDTH)).astype(np.float32)
    parity_logit = _ref_tiles_forward_f64(w, mean, sd, tokens, parity_x, standardize=True)

    stem = tmp_path / 'synthetic-v3'
    npz_path = tmp_path / 'synthetic-v3.npz'
    meta_path = tmp_path / 'synthetic-v3.meta.json'
    arrays = {
        'mean': mean,
        'sd': sd,
        'tidx': tidx,
        'pidx': pidx,
        'gidx': gidx,
        'types': types,
        'parity_x': parity_x,
        'parity_logit': parity_logit,
        **{f'w:{k}': v for k, v in w.items()},
    }
    np.savez(npz_path, **arrays)
    npz_sha = sha256(npz_path.read_bytes()).hexdigest()
    meta = {'encoder': 'v3', 'npz_sha256': npz_sha}
    meta_path.write_text(json.dumps(meta))

    eng = v3a.TilesV3AccelNet.from_npz(stem, expected_sha256=npz_sha)
    assert eng.parity_max_abs_diff < 1e-11
    got = eng.logits(parity_x)
    assert np.max(np.abs(got - parity_logit)) < 1e-11

    # Fail-closed on expected_sha256 mismatch and non-v3 encoder.
    with pytest.raises(ValueError, match='expected'):
        v3a.TilesV3AccelNet.from_npz(stem, expected_sha256='0' * 64)
    meta_path.write_text(json.dumps({'encoder': 'v2', 'npz_sha256': npz_sha}))
    with pytest.raises(ValueError, match='encoder-v3'):
        v3a.TilesV3AccelNet.from_npz(stem)
