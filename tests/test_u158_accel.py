"""Tests for tools.openhex.u158_accel (C++17 / Apple Accelerate FP32 u158 engine)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from tools.openhex import u158_accel as ua


def _np_layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def _np_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def _np_gelu(x: np.ndarray) -> np.ndarray:
    erf_v = np.vectorize(math.erf, otypes=[np.float64])
    return 0.5 * x * (1.0 + erf_v(x / math.sqrt(2.0)))


def _np_transformer_layer(x: np.ndarray, weights: dict[str, np.ndarray], prefix: str,
                          *, attn_mask: np.ndarray | None = None,
                          key_pad_mask: np.ndarray | None = None) -> np.ndarray:
    # Exact float64 reference for nn.TransformerEncoderLayer(64, 4, 128, dropout=0, batch_first=True).
    w_in = weights[f'{prefix}.self_attn.in_proj_weight'].astype(np.float64)
    b_in = weights[f'{prefix}.self_attn.in_proj_bias'].astype(np.float64)
    qkv = x @ w_in.T + b_in
    q, k, v = np.split(qkv, 3, axis=-1)
    L = x.shape[0]
    q = q.reshape(L, 4, 16).transpose(1, 0, 2)
    k = k.reshape(L, 4, 16).transpose(1, 0, 2)
    v = v.reshape(L, 4, 16).transpose(1, 0, 2)
    scores = np.matmul(q, k.transpose(0, 2, 1)) / math.sqrt(16.0)
    if attn_mask is not None:
        scores = np.where(attn_mask[None, :, :], -1e9, scores)
    if key_pad_mask is not None:
        scores = np.where(key_pad_mask[None, None, :], -1e9, scores)
    probs = _np_softmax(scores, axis=-1)
    attn = np.matmul(probs, v).transpose(1, 0, 2).reshape(L, 64)
    out = attn @ weights[f'{prefix}.self_attn.out_proj.weight'].astype(np.float64).T
    out = out + weights[f'{prefix}.self_attn.out_proj.bias'].astype(np.float64)
    x = _np_layer_norm(
        x + out,
        weights[f'{prefix}.norm1.weight'].astype(np.float64),
        weights[f'{prefix}.norm1.bias'].astype(np.float64),
    )
    h = np.maximum(
        0.0,
        x @ weights[f'{prefix}.linear1.weight'].astype(np.float64).T
        + weights[f'{prefix}.linear1.bias'].astype(np.float64),
    )
    ffn = (h @ weights[f'{prefix}.linear2.weight'].astype(np.float64).T
           + weights[f'{prefix}.linear2.bias'].astype(np.float64))
    return _np_layer_norm(
        x + ffn,
        weights[f'{prefix}.norm2.weight'].astype(np.float64),
        weights[f'{prefix}.norm2.bias'].astype(np.float64),
    )


def _np_reference(weights: dict[str, np.ndarray], connected: np.ndarray,
                  graph: np.ndarray, history: np.ndarray,
                  actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    node_types = np.array([0] * 19 + [1] * 54 + [2] * 72 + [3] * 4 + [4], dtype=np.int64)
    nodes = (
        graph.astype(np.float64) @ weights['project.weight'].astype(np.float64).T
        + weights['project.bias'].astype(np.float64)
        + weights['kind.weight'].astype(np.float64)[node_types]
        + weights['node_position'].astype(np.float64)
    )
    mask = ~connected.astype(bool)
    nodes = _np_transformer_layer(nodes, weights, 'local.0', attn_mask=mask)
    nodes = _np_transformer_layer(nodes, weights, 'local.1', attn_mask=mask)

    events = (
        weights['history.weight'].astype(np.float64)[history]
        + weights['history_position'].astype(np.float64)
    )
    pad = np.concatenate([np.zeros(ua.N_NODES, dtype=bool), history == 0])
    tokens = _np_transformer_layer(
        np.concatenate([nodes, events], axis=0),
        weights,
        'global_attention',
        key_pad_mask=pad,
    )[:ua.N_NODES]

    act = (
        tokens[actions[:, 0]]
        + weights['action_kind.weight'].astype(np.float64)[actions[:, 1]]
        + weights['resources.weight'].astype(np.float64)[actions[:, 2]]
        + weights['second_resource.weight'].astype(np.float64)[actions[:, 3]]
        + weights['card.weight'].astype(np.float64)[actions[:, 4]]
        + actions[:, 6:].astype(np.float64) @ weights['bundle.weight'].astype(np.float64).T
    )
    ctx = np.broadcast_to(tokens[ua.GLOBAL:ua.GLOBAL + 1], act.shape)
    cat = np.concatenate([act, ctx], axis=-1)
    hid = _np_gelu(
        cat @ weights['policy.0.weight'].astype(np.float64).T
        + weights['policy.0.bias'].astype(np.float64)
    )
    all_logits = (
        hid @ weights['policy.2.weight'].astype(np.float64).T
        + weights['policy.2.bias'].astype(np.float64)
    )
    logits = all_logits[np.arange(len(actions)), actions[:, 5]]
    m = np.max(logits)
    log_probs = logits - (m + np.log(np.sum(np.exp(logits - m))))
    return tokens, log_probs


def _synthetic_weights(seed: int = 123) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    weights: dict[str, np.ndarray] = {}
    for name, shape in ua.TENSOR_SPECS:
        scale = 0.15 if name.endswith('weight') else 0.05
        arr = rng.normal(0.0, scale, size=shape).astype(np.float32)
        if 'norm' in name and name.endswith('weight'):
            arr = (1.0 + 0.1 * arr).astype(np.float32)
        weights[name] = arr
    for pad_key in ('history.weight', 'resources.weight', 'second_resource.weight', 'card.weight'):
        weights[pad_key][0] = 0.0
    return weights


def test_reproducible_binary_sha(tmp_path: Path):
    r1 = ua.build(tmp_path / 'b1')
    r2 = ua.build(tmp_path / 'b2')
    assert r1['binary_sha256'] == r2['binary_sha256']
    assert r1['cpp_sha256'] == r2['cpp_sha256']
    assert ua.verify_build(tmp_path / 'b1')['binary_sha256'] == r1['binary_sha256']


def test_concurrent_first_build_no_race(tmp_path: Path):
    target = tmp_path / 'concurrent'
    with ThreadPoolExecutor(max_workers=4) as pool:
        receipts = list(pool.map(lambda _: ua.ensure_built(target), range(4)))
    shas = {r['binary_sha256'] for r in receipts}
    assert len(shas) == 1
    assert ua.verify_build(target)['binary_sha256'] == next(iter(shas))


def test_tampered_binary_rejected(tmp_path: Path):
    target = tmp_path / 'tamper'
    ua.build(target)
    binary = target / ua.BINARY_NAME
    # Unlink before rewriting so no mapped inode is modified in place.
    binary.unlink()
    binary.write_bytes(b'corrupted binary payload')
    with pytest.raises(ValueError, match='sha256 mismatch'):
        ua.verify_build(target)


def test_synthetic_forward_and_root_cache_parity(tmp_path: Path):
    build_dir = tmp_path / 'build'
    weights = _synthetic_weights(77)
    connected = ua.adjacency_connected(ua.base_board_layout())
    engine = ua.AccelJointModel(weights, connected=connected, build_dir=build_dir)
    try:
        rng = np.random.default_rng(99)
        graph = rng.normal(0.0, 0.5, size=(ua.N_NODES, ua.FEATURES)).astype(np.float32)
        # Mix leading zeros, non-zero tokens, and an interior zero to exercise unpadded masking.
        history = np.zeros(ua.HISTORY, dtype=np.int32)
        history[10:22] = rng.integers(1, ua.VOCAB, size=12, dtype=np.int32)
        history[25:48] = rng.integers(1, ua.VOCAB, size=23, dtype=np.int32)

        actions_a = np.array([
            [149, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [25, 2, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [80, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [149, 7, 1, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [146, 13, 0, 0, 0, 2, 1, 0, 2, 0, 0, 0, 1, 0, 0, 1],
            [147, 14, 0, 0, 0, 4, 0, 2, 0, 0, 1, 1, 0, 0, 1, 0],
        ], dtype=np.int32)

        ref_tokens, ref_lp_a = _np_reference(weights, connected, graph, history, actions_a)
        got_lp_a = engine.policy_log_probs(graph, history, actions_a)
        assert np.max(np.abs(got_lp_a - ref_lp_a)) < 2e-5
        assert engine.cache_stats() == (0, 1)

        # Subset + new active node on the exact same (graph, history): must hit root cache and match ref!
        actions_b = np.array([
            [25, 2, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [11, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [149, 6, 2, 3, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ], dtype=np.int32)
        _, ref_lp_b = _np_reference(weights, connected, graph, history, actions_b)
        got_lp_b = engine.policy_log_probs(graph, history, actions_b)
        assert np.max(np.abs(got_lp_b - ref_lp_b)) < 2e-5
        assert engine.cache_stats() == (1, 1)

        # Full encode_all also hits cache and fills remaining tokens accurately.
        got_tokens = engine.encode_all(graph, history)
        assert np.max(np.abs(got_tokens - ref_tokens)) < 2e-5
        assert engine.cache_stats() == (2, 1)

        # Changing history by a single token must invalidate the cache (miss).
        history2 = history.copy()
        history2[-1] = (int(history2[-1]) % (ua.VOCAB - 1)) + 1
        _, ref_lp_2 = _np_reference(weights, connected, graph, history2, actions_b)
        got_lp_2 = engine.policy_log_probs(graph, history2, actions_b)
        assert np.max(np.abs(got_lp_2 - ref_lp_2)) < 2e-5
        assert engine.cache_stats() == (2, 2)
    finally:
        engine.close()


def test_malformed_inputs_rejected_before_native_dispatch(tmp_path: Path):
    engine = ua.AccelJointModel(_synthetic_weights(5), build_dir=tmp_path / 'spy')
    try:
        calls = 0
        orig = engine._lib.u158_accel_policy_log_probs

        def spy(*args, **kwargs):
            nonlocal calls
            calls += 1
            return orig(*args, **kwargs)

        engine._lib = type('SpyLib', (), {
            'u158_accel_policy_log_probs': staticmethod(spy),
            'u158_accel_destroy': engine._lib.u158_accel_destroy,
        })()

        good_g = np.zeros((ua.N_NODES, ua.FEATURES), dtype=np.float32)
        good_h = np.zeros(ua.HISTORY, dtype=np.int32)
        good_a = np.zeros((2, ua.ACTION_COLS), dtype=np.int32)

        bad_g_nan = good_g.copy()
        bad_g_nan[0, 0] = np.nan
        bad_h_hi = good_h.copy()
        bad_h_hi[0] = ua.VOCAB
        bad_h_lo = good_h.copy()
        bad_h_lo[0] = -1

        bad_cases = [
            (np.zeros((10, ua.FEATURES), dtype=np.float32), good_h, good_a),
            (bad_g_nan, good_h, good_a),
            (good_g, np.zeros(10, dtype=np.int32), good_a),
            (good_g, np.zeros(ua.HISTORY, dtype=np.float32), good_a),
            (good_g, bad_h_hi, good_a),
            (good_g, bad_h_lo, good_a),
            (good_g, good_h, np.zeros((0, ua.ACTION_COLS), dtype=np.int32)),
            (good_g, good_h, np.zeros((2, ua.ACTION_COLS - 1), dtype=np.int32)),
            (good_g, good_h, np.zeros((2, ua.ACTION_COLS), dtype=np.float32)),
        ]
        # Out-of-range index in each categorical column (node, kind, first, second, card, route)
        for col, limit in enumerate((ua.N_NODES, ua.N_KINDS, ua.N_RES, ua.N_RES, ua.N_CARDS, ua.N_HEADS)):
            a_hi = good_a.copy()
            a_hi[0, col] = limit
            a_lo = good_a.copy()
            a_lo[0, col] = -1
            bad_cases.append((good_g, good_h, a_hi))
            bad_cases.append((good_g, good_h, a_lo))

        for g, h, a in bad_cases:
            with pytest.raises(ValueError):
                engine.policy_log_probs(g, h, a)
        assert calls == 0
    finally:
        engine.close()


def test_import_is_torch_free():
    code = (
        'import sys; '
        'from tools.openhex import u158_accel; '
        'assert "torch" not in sys.modules, "u158_accel imported torch"'
    )
    subprocess.run(
        [sys.executable, '-c', code],
        cwd=ua.ROOT,
        check=True,
    )


def test_shared_engine_thread_safety_and_cache_batch_order_bound(tmp_path: Path):
    """Sharing one AccelJointModel across threads must be serialized and race-free; partial cache-hit
    batch-order drift under Accelerate must stay within 5e-5."""
    build_dir = tmp_path / 'mt'
    weights = _synthetic_weights(303)
    engine = ua.AccelJointModel(weights, build_dir=build_dir)
    try:
        rng = np.random.default_rng(404)
        base_g = rng.normal(0.0, 0.5, (ua.N_NODES, ua.FEATURES)).astype(np.float32)
        base_h = rng.integers(0, ua.VOCAB, size=(ua.HISTORY,), dtype=np.int32)
        acts_a = np.zeros((3, ua.ACTION_COLS), dtype=np.int32)
        acts_a[:, 0] = [0, 19, 149]
        acts_b = np.zeros((11, ua.ACTION_COLS), dtype=np.int32)
        acts_b[:, 0] = [0, 5, 19, 20, 40, 73, 100, 145, 146, 147, 149]

        # Partial cache-hit order bound: warm with acts_a then score acts_b vs cold-cache acts_b.
        engine.clear_cache()
        cold_b = engine.policy_log_probs(base_g, base_h, acts_b)
        engine.clear_cache()
        _ = engine.policy_log_probs(base_g, base_h, acts_a)
        warm_b = engine.policy_log_probs(base_g, base_h, acts_b)
        assert float(np.max(np.abs(warm_b - cold_b))) < 5e-5

        # Multi-threaded stress on one shared engine with varying action batch sizes (triggers buf_act/buf_hid resize).
        variants = []
        for idx in range(4):
            g = base_g.copy()
            g[idx, 0] += float(idx + 1)
            n = 2 + idx * 17
            a = np.zeros((n, ua.ACTION_COLS), dtype=np.int32)
            a[:, 0] = np.arange(n) % ua.N_NODES
            a[:, 1] = np.arange(n) % ua.N_KINDS
            ref = engine.policy_log_probs(g, base_h, a)
            variants.append((g, base_h, a, ref))

        def worker(slot: int):
            g, h, a, ref = variants[slot]
            for _ in range(25):
                got = engine.policy_log_probs(g, h, a)
                assert float(np.max(np.abs(got - ref))) < 5e-5
                assert np.isfinite(got).all()

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(worker, range(4)))
    finally:
        engine.close()


def test_build_provenance_rebuild_lock_and_reload_refusal(tmp_path: Path):
    build_dir = tmp_path / 'prov'
    receipt = ua.ensure_built(build_dir)
    assert receipt.get('compiler_version')
    assert isinstance(receipt.get('compile_flags'), list) and '-std=c++17' in receipt['compile_flags']

    # main --rebuild must work under lock and return matching provenance.
    assert ua.main(['--target', str(build_dir), '--rebuild']) == 0
    rebuilt = ua.verify_build(build_dir)
    assert rebuilt['binary_sha256'] == receipt['binary_sha256']

    # Refuses reloading a changed binary SHA at an already-loaded resolved path in the same process.
    _, loaded = ua.load_library(build_dir)
    bin_key = str((build_dir / ua.BINARY_NAME).resolve())
    prev = ua._LOADED_BINARY_SHA[bin_key]
    ua._load_library_cached.cache_clear()
    ua._LOADED_BINARY_SHA[bin_key] = '0' * 64
    try:
        with pytest.raises(RuntimeError, match='refusing to reload changed binary'):
            ua._load_library_cached(bin_key, loaded['binary_sha256'])
    finally:
        ua._LOADED_BINARY_SHA[bin_key] = prev
        ua._load_library_cached.cache_clear()
