"""Tests for tools/openhex/v3_accel.py and tools/openhex/v3_accel.cpp."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from catan_ai.bots import make_policy
from catan_ai.encoding import encode_world
from catan_ai.engine import Game, RESOURCES
from catan_ai.observation import Observation
import scripts.value_heuristics_r16 as vh
from tools.openhex import v3_accel as v3a


# ---------------------------------------------------------------------------------------------
# Independent pure-NumPy reference implementations (no dependency on unmerged v3 scripts)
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


def _make_synthetic_v3_weights(seed: int = 1234):
    rng = np.random.default_rng(seed)
    tidx, pidx, gidx = v3a.v3_token_index()
    d, ffn = 128, 256
    w = {
        'tile.weight': rng.normal(0, 0.05, (d, tidx.shape[1])),
        'tile.bias': rng.normal(0, 0.05, (d,)),
        'player.weight': rng.normal(0, 0.05, (d, pidx.shape[1])),
        'player.bias': rng.normal(0, 0.05, (d,)),
        'glob.weight': rng.normal(0, 0.05, (d, gidx.shape[0])),
        'glob.bias': rng.normal(0, 0.05, (d,)),
        'pos': rng.normal(0, 0.05, (24, d)),
        'kind': rng.normal(0, 0.05, (3, d)),
        'norm.weight': rng.uniform(0.8, 1.2, (d,)),
        'norm.bias': rng.normal(0, 0.05, (d,)),
        'head.weight': rng.normal(0, 0.05, (1, d)),
        'head.bias': rng.normal(0, 0.05, (1,)),
    }
    for i in range(4):
        p = f'encoder.layers.{i}'
        w[f'{p}.norm1.weight'] = rng.uniform(0.8, 1.2, (d,))
        w[f'{p}.norm1.bias'] = rng.normal(0, 0.05, (d,))
        w[f'{p}.self_attn.in_proj_weight'] = rng.normal(0, 0.05, (3 * d, d))
        w[f'{p}.self_attn.in_proj_bias'] = rng.normal(0, 0.05, (3 * d,))
        w[f'{p}.self_attn.out_proj.weight'] = rng.normal(0, 0.05, (d, d))
        w[f'{p}.self_attn.out_proj.bias'] = rng.normal(0, 0.05, (d,))
        w[f'{p}.norm2.weight'] = rng.uniform(0.8, 1.2, (d,))
        w[f'{p}.norm2.bias'] = rng.normal(0, 0.05, (d,))
        w[f'{p}.linear1.weight'] = rng.normal(0, 0.05, (ffn, d))
        w[f'{p}.linear1.bias'] = rng.normal(0, 0.05, (ffn,))
        w[f'{p}.linear2.weight'] = rng.normal(0, 0.05, (d, ffn))
        w[f'{p}.linear2.bias'] = rng.normal(0, 0.05, (d,))
    mean = rng.normal(0, 0.2, (v3a.WIDTH,))
    sd = rng.uniform(0.5, 2.0, (v3a.WIDTH,))
    return w, mean, sd, (tidx, pidx, gidx)


def _ref_tiles_forward(w, mean, sd, tokens, rows, *, standardize=True):
    tidx, pidx, gidx = tokens
    x = np.asarray(rows, dtype=np.float64)
    if standardize:
        x = (x - mean) / sd
    types = np.asarray([0] * 19 + [1] * 4 + [2])
    embed = w['pos'] + w['kind'][types]

    def ln(h, name):
        mu = h.mean(-1, keepdims=True)
        diff = h - mu
        var = (diff * diff).mean(-1, keepdims=True)
        return diff / np.sqrt(var + 1e-5) * w[f'{name}.weight'] + w[f'{name}.bias']

    def lin(h, name):
        return h @ w[f'{name}.weight'].T + w[f'{name}.bias']

    h = np.concatenate([lin(x[:, tidx], 'tile'), lin(x[:, pidx], 'player'), lin(x[:, gidx], 'glob')[:, None]], 1) + embed
    for i in range(4):
        p = f'encoder.layers.{i}'
        hn = ln(h, f'{p}.norm1')
        qkv = hn @ w[f'{p}.self_attn.in_proj_weight'].T + w[f'{p}.self_attn.in_proj_bias']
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
    lib, loaded = v3a.load_library(build_dir)
    assert loaded['binary_sha256'] == receipt['binary_sha256']
    assert lib.v3_accel_has_accelerate() in (0, 1)

    # Test tamper detection & rebuild in a separate directory that has NOT been dlopen'd
    # (overwriting a mapped .so in place causes SIGBUS on Linux).
    tamper_dir = tmp_path / 'v3-tamper'
    receipt2 = v3a.build_library(tamper_dir)
    assert receipt2['binary_sha256'] == receipt['binary_sha256']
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

    # Craft a row with opponent settlement sitting on our road end (other_occ blocking at d=0)
    # and edge cases for dev-card belief (empty pool, forced VP).
    base_arr = np.asarray(rows[-16:], dtype=np.float64)
    # Duplicate several rows to exercise exact board-hit memcpy alongside distinct boards.
    batch = np.concatenate([base_arr[:4], np.repeat(base_arr[4:5], 5, axis=0), base_arr[5:]], axis=0)
    # Force an edge case where seat 1 has 6 dev cards and we hold 0 VPs, and another where pool is empty.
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

    # Empty batch and invalid width
    empty = v3a.extend_v3(np.empty((0, v3a.V2_WIDTH), dtype=np.float64), contexts[0], dtype='float32')
    assert empty.shape == (0, v3a.WIDTH) and empty.dtype == np.float32
    with pytest.raises(ValueError):
        v3a.extend_v3(np.zeros((2, 100), dtype=np.float64), contexts[0])


def test_context_tracker_incremental_and_reset():
    game = Game.new(list('abcd'), 99)
    bots = [make_policy('heuristic', i + 20) for i in range(4)]
    tracker = v3a.ContextTracker()

    for _ in range(80):
        if game.winner is not None:
            break
        s = game.current
        view = Observation.for_policy(game, s, bots[s])
        fresh = v3a.ContextTracker()
        assert tracker.context(view) == fresh.context(view)
        assert tracker.bind(view) == fresh.bind(view)
        for seat in range(4):
            assert tracker.seat_context(seat) == fresh.seat_context(seat)
        game.apply(s, bots[s].choose(view, s))

    # Exercise incremental append, truncation, and replacement with real play_development events.
    s = game.current
    base_view = Observation.for_policy(game, s, bots[s])
    ev_list = [
        {'seat': 0, 'action': {'type': 'play_development', 'card': 'monopoly'}},
        {'seat': 2, 'action': {'type': 'play_development', 'card': 'knight'}},
        {'seat': 1, 'action': {'type': 'play_development', 'card': 'year_of_plenty'}},
    ]
    v1 = replace(base_view, events=ev_list)
    fresh1 = v3a.ContextTracker()
    assert tracker.context(v1) == fresh1.context(v1)
    assert tracker.bind(v1) == fresh1.bind(v1)
    for seat in range(4):
        assert tracker.seat_context(seat) == fresh1.seat_context(seat)

    # Monotonic append on same list object -> incremental fast path
    ev_list.append({'seat': 3, 'action': {'type': 'play_development', 'card': 'road_building'}})
    v2 = replace(base_view, events=ev_list)
    fresh2 = v3a.ContextTracker()
    assert tracker.context(v2) == fresh2.context(v2)
    assert tracker.bind(v2) == fresh2.bind(v2)
    for seat in range(4):
        assert tracker.seat_context(seat) == fresh2.seat_context(seat)

    # Replaced / truncated event list -> clean full rescan without stale counts
    v3 = replace(base_view, events=ev_list[:1])
    assert tracker.context(v3) == v3a.ContextTracker().context(v3)
    # In-place mutation of last element -> boundary identity check catches it
    ev_mut = list(ev_list)
    v4 = replace(base_view, events=ev_mut)
    assert tracker.context(v4) == v3a.ContextTracker().context(v4)
    ev_mut[-1] = {'seat': 0, 'action': {'type': 'play_development', 'card': 'monopoly'}}
    assert tracker.context(v4) == v3a.ContextTracker().context(v4)


def test_tiles_v3_accel_net_parity_f32_and_f64_static_and_mixed():
    w, mean, sd, tokens = _make_synthetic_v3_weights(seed=2026)
    rng = np.random.default_rng(77)

    # Constant-board batch of B=40 (crosses CHUNK_B=32 boundary!)
    x_same = rng.normal(0.0, 1.0, (40, v3a.WIDTH))
    x_same[1:, :1196] = x_same[0, :1196]
    x_same[1:, 1324:1720] = x_same[0, 1324:1720]

    # Mixed-board batch of B=40 with partial tile overlap
    x_mix = rng.normal(0.0, 1.0, (40, v3a.WIDTH))
    x_mix[1:10, :1196] = x_mix[0, :1196]
    x_mix[1:10, 1324:1720] = x_mix[0, 1324:1720]

    eng_f64 = v3a.TilesV3AccelNet.from_arrays(w, mean, sd, tokens=tokens, dtype='float64')
    eng_f32 = v3a.TilesV3AccelNet.from_arrays(w, mean, sd, tokens=tokens, dtype='float32')

    for standardize in (True, False):
        for batch in (x_same[:1], x_same[:3], x_same[:16], x_same, x_mix[:5], x_mix):
            ref = _ref_tiles_forward(w, mean, sd, tokens, batch, standardize=standardize)
            fn64 = eng_f64.logits if standardize else eng_f64.forward_standardized
            fn32 = eng_f32.logits if standardize else eng_f32.forward_standardized

            out64_cached = fn64(batch, use_static_cache=True)
            out64_uncached = fn64(batch, use_static_cache=False)
            assert np.max(np.abs(out64_cached - ref)) < 1e-11
            assert np.max(np.abs(out64_uncached - ref)) < 1e-11

            out32_cached = fn32(batch.astype(np.float32), use_static_cache=True)
            out32_uncached = fn32(batch.astype(np.float32), use_static_cache=False)
            assert np.max(np.abs(out32_cached - ref)) < 1e-4
            assert np.max(np.abs(out32_uncached - ref)) < 1e-4

    # Verify LRU eviction (10 distinct boards > 8 slots) and exact memcmp key safety (1-float mutation).
    eng_f64.clear_cache()
    boards = [rng.normal(0.0, 1.0, (4, v3a.WIDTH)) for _ in range(10)]
    for b_arr in boards:
        b_arr[1:, :1196] = b_arr[0, :1196]
        b_arr[1:, 1324:1720] = b_arr[0, 1324:1720]
        got = eng_f64.logits(b_arr)
        ref = _ref_tiles_forward(w, mean, sd, tokens, b_arr, standardize=True)
        assert np.max(np.abs(got - ref)) < 1e-11
    stats = eng_f64.cache_stats()
    assert stats['board_cache_misses'] == 10

    # Re-querying a cached board hits; mutating a single tile column forces a miss with exact output.
    _ = eng_f64.logits(boards[-1])
    assert eng_f64.cache_stats()['board_cache_hits'] == 1
    mutated = boards[-1].copy()
    mutated[:, 152] += 1.0
    got_mut = eng_f64.logits(mutated)
    ref_mut = _ref_tiles_forward(w, mean, sd, tokens, mutated, standardize=True)
    assert np.max(np.abs(got_mut - ref_mut)) < 1e-11
    assert eng_f64.cache_stats()['board_cache_misses'] == 11


def test_fast_v3_serving_net_memo_and_seat_rows():
    w, mean, sd, tokens = _make_synthetic_v3_weights(seed=314)
    eng = v3a.TilesV3AccelNet.from_arrays(w, mean, sd, tokens=tokens, dtype='float64')
    serving = v3a.FastV3ServingNet(eng, batch_memo=True)

    game = Game.new(list('abcd'), 55)
    bots = [make_policy('heuristic', i) for i in range(4)]
    for _ in range(40):
        s = game.current
        game.apply(s, bots[s].choose(Observation.for_policy(game, s, bots[s]), s))
    view = Observation.for_policy(game, game.current, bots[game.current])

    with pytest.raises(RuntimeError):
        serving.logits([encode_world(game, view.seat)])

    serving.bind(view)
    rows = [encode_world(game, view.seat)] * 3
    out1 = serving.logits(rows)
    out2 = serving.logits(rows)
    assert np.array_equal(out1, out2)
    assert serving.stats['batch_memo_hits'] == 1
    assert serving.stats['rows_memo_saved'] == 3

    other = (view.seat + 1) & 3
    with serving.seat_rows(other):
        out_other = serving.logits(rows)
        assert serving.stats['batch_memo_misses'] == 2
    assert out_other.shape == (3,)
    # Context restored after seat_rows exits (even after an exception).
    with pytest.raises(ZeroDivisionError):
        with serving.seat_rows(other):
            raise ZeroDivisionError()
    out3 = serving.logits(rows)
    assert np.array_equal(out1, out3)
    assert serving.stats['batch_memo_hits'] == 2


def _seat_aware_probs(planner, pairs):
    """Seat-aware v3 probs comparator matching PR #484/#518 (groups each seat under net.seat_rows)."""
    if not pairs:
        return []
    rows = [encode_world(w, s) for w, s in pairs]
    seat_rows = getattr(getattr(planner, 'net', None), 'seat_rows', None)
    if seat_rows is None:
        return [v3a._sigmoid(x) for x in planner._logits(rows)]
    out = [0.0] * len(rows)
    for s in dict.fromkeys(s for _, s in pairs):
        idx = [i for i, (_, t) in enumerate(pairs) if t == s]
        with seat_rows(s):
            for i, x in zip(idx, planner._logits([rows[i] for i in idx])):
                out[i] = v3a._sigmoid(x)
    return out


def test_fast_to_ranked_v3_matches_seat_aware_stock_with_asymmetric_history(monkeypatch):
    monkeypatch.setattr(vh, 'probs', _seat_aware_probs)
    w, mean, sd, tokens = _make_synthetic_v3_weights(seed=404)
    eng = v3a.TilesV3AccelNet.from_arrays(w, mean, sd, tokens=tokens, dtype='float64')
    serving = v3a.FastV3ServingNet(eng, batch_memo=False)

    game = Game.new(list('abcd'), 101)
    bots = [make_policy('heuristic', i + 5) for i in range(4)]
    for _ in range(60):
        s = game.current
        game.apply(s, bots[s].choose(Observation.for_policy(game, s, bots[s]), s))

    seat = game.current
    # Populate rich hands including fractional counted opponent estimates.
    for i, r in enumerate(RESOURCES):
        game.players[seat].resources[r] = 2 if i < 3 else 1
        game.players[(seat + 1) & 3].resources[r] = 1.5 if i in (1, 3, 4) else 0.0
        game.players[(seat + 2) & 3].resources[r] = 2.25 if i in (0, 2, 4) else 0.0
        game.players[(seat + 3) & 3].resources[r] = 0.5  # ineligible (< 1)

    # Asymmetric public play_development history: rotates differently for actor vs recipients!
    view = replace(
        Observation.for_policy(game, seat, bots[seat]),
        events=[
            {'seat': seat, 'action': {'type': 'play_development', 'card': 'monopoly'}},
            {'seat': (seat + 2) & 3, 'action': {'type': 'play_development', 'card': 'year_of_plenty'}},
        ],
    )
    serving.bind(view)

    class _DummyTOPlanner:
        def __init__(self):
            self.net = serving

        def _world(self, _view):
            return game

        def _gives(self, hand):
            out = []
            for r in RESOURCES:
                if hand[r] >= 1:
                    out.append({r: 1})
                if hand[r] >= 2:
                    out.append({r: 2})
            return out

        def _logits(self, rows):
            return [float(x) for x in self.net.logits(rows)]

    planner = _DummyTOPlanner()
    ref = vh.to_ranked(planner, view, seat)
    rows_stock = serving.stats['rows_scored']

    serving.stats['rows_scored'] = 0
    fast = v3a.fast_to_ranked_v3(planner, view, seat)
    rows_fast = serving.stats['rows_scored']

    assert len(fast) == len(ref)
    for (g_f, off_f), (g_r, off_r) in zip(fast, ref):
        assert off_f == off_r
        assert abs(g_f - g_r) < 1e-11
    assert rows_fast <= rows_stock


def test_attach_v3_accel_fail_closed_and_identity(monkeypatch):
    w, mean, sd, tokens = _make_synthetic_v3_weights(seed=707)
    sha_ok = 'a' * 64

    class _FakeInner:
        def __init__(self, encoder='v3', npz_sha=sha_ok):
            self.w = w
            self.mean = mean
            self.sd = sd
            self.tidx, self.pidx, self.gidx = tokens
            types = np.asarray([0] * 19 + [1] * 4 + [2])
            self.embed = w['pos'] + w['kind'][types]
            self.dtype_name = 'float32'
            self.meta = {'encoder': encoder, 'npz_sha256': npz_sha}

    class _FakeServing:
        def __init__(self, inner):
            self.inner = inner
            self.meta = inner.meta
            self.dtype_name = inner.dtype_name
            self.bind_calls = 0

        def bind(self, _view):
            self.bind_calls += 1

        def seat_rows(self, _seat):
            raise NotImplementedError

    class _FakeBot:
        VH = 'to'

        def __init__(self, net):
            self.net = net
            self.choose = self._orig_choose

        def _orig_choose(self, view, seat):
            if hasattr(self, '_outer_serving'):
                self._outer_serving.bind(view)
            return {'type': 'end_turn'}

        def admission_identity(self):
            return {'policy': 'fake-v3'}

    # 1. Missing .net -> fail closed
    with pytest.raises(ValueError):
        v3a.attach_v3_accel(SimpleNamespace())

    # 2. Non-v3 net -> fail closed without mutation
    bot_v2 = _FakeBot(_FakeServing(_FakeInner(encoder='v2')))
    orig_net, orig_choose = bot_v2.net, bot_v2.choose
    with pytest.raises(ValueError, match='encoder-v3'):
        v3a.attach_v3_accel(bot_v2)
    assert bot_v2.net is orig_net and bot_v2.choose is orig_choose

    # 3. Mismatched expected_sha256 -> fail closed without mutation
    bot_bad_sha = _FakeBot(_FakeServing(_FakeInner(encoder='v3', npz_sha='b' * 64)))
    orig_net, orig_choose = bot_bad_sha.net, bot_bad_sha.choose
    with pytest.raises(ValueError, match='npz_sha256'):
        v3a.attach_v3_accel(bot_bad_sha, expected_sha256=sha_ok)
    assert bot_bad_sha.net is orig_net and bot_bad_sha.choose is orig_choose

    # 4. enable_fast_to=True on non-seat-aware base -> fail closed without mutation
    bot_no_seat_to = _FakeBot(_FakeServing(_FakeInner(encoder='v3', npz_sha=sha_ok)))
    orig_net, orig_choose = bot_no_seat_to.net, bot_no_seat_to.choose
    monkeypatch.setattr(v3a, 'value_heuristics_supports_v3_seat_rows', lambda: False)
    with pytest.raises(ValueError, match='seat-aware'):
        v3a.attach_v3_accel(bot_no_seat_to, expected_sha256=sha_ok, enable_fast_to=True)
    assert bot_no_seat_to.net is orig_net and bot_no_seat_to.choose is orig_choose

    # 5. Valid attachment + distinguishing identity for enable_fast_to=False vs True + binary digest
    monkeypatch.setattr(vh, 'probs', _seat_aware_probs)
    monkeypatch.undo()
    monkeypatch.setattr(vh, 'probs', _seat_aware_probs)
    assert v3a.value_heuristics_supports_v3_seat_rows()

    _, expected_receipt = v3a.load_library()
    old_serving_off = _FakeServing(_FakeInner(encoder='v3', npz_sha=sha_ok))
    bot_off = _FakeBot(old_serving_off)
    bot_off._outer_serving = old_serving_off
    v3a.attach_v3_accel(bot_off, expected_sha256=sha_ok, enable_fast_to=False)

    old_serving_on = _FakeServing(_FakeInner(encoder='v3', npz_sha=sha_ok))
    bot_on = _FakeBot(old_serving_on)
    bot_on._outer_serving = old_serving_on
    v3a.attach_v3_accel(bot_on, expected_sha256=sha_ok, enable_fast_to=True)

    ident_off = bot_off.admission_identity()
    ident_on = bot_on.admission_identity()
    assert ident_off != ident_on
    assert ident_off['v3_accel_fast_to'] is False
    assert ident_on['v3_accel_fast_to'] is True
    assert ident_off['v3_accel_binary_sha256'] == expected_receipt['binary_sha256']
    assert ident_on['v3_accel_binary_sha256'] == expected_receipt['binary_sha256']
    assert ident_off['v3_accel_source_sha256'] == expected_receipt['source_sha256']

    # Second call is idempotent
    net_first = bot_on.net
    v3a.attach_v3_accel(bot_on, expected_sha256=sha_ok, enable_fast_to=True)
    assert bot_on.net is net_first
    assert bot_on.admission_identity() == ident_on

    # Calling choose binds FastV3ServingNet and does NOT invoke old_serving.bind
    game = Game.new(list('abcd'), 1)
    view = Observation.for_policy(game, game.current, make_policy('heuristic', 0))
    assert bot_on.choose(view, view.seat) == {'type': 'end_turn'}
    assert old_serving_on.bind_calls == 0
    assert bot_on.net.view is view
