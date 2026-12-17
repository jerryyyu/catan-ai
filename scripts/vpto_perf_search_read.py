"""Opt-in v3 reconstruction for verified search shards with full decision contexts."""
from collections import defaultdict
import json
from operator import index

import numpy as np

from tools.openhex import v3_accel as native


def _freeze(value):
    return tuple(map(_freeze, value)) if isinstance(value, list) else value


def search_rows(arrays, *, context_type, build_dir=native.DEFAULT_BUILD, chunk=1024):
    """Expand stored v2 rows to float16 v3 in original order.

    Pass encoding_v3.Context from the same revision as the recorder. Unlike
    end-turn columns, these rows use the root's own cards, knight count and
    complete public decision context. Call after verifying the shard and sidecar.
    """
    chunk = index(chunk)
    if chunk < 1:
        raise ValueError('chunk must be positive')
    x, ids, contexts = _prepare(arrays, context_type)
    return _expand(x, ids, contexts, build_dir, chunk)


def _prepare(arrays, context_type):
    x, games, decisions = (np.asarray(arrays[k]) for k in ('x', 'game', 'decision'))
    if x.ndim != 2 or x.shape[1] != native.V2_WIDTH or x.dtype != np.float16:
        raise ValueError('expected float16 v2 search rows')
    if any(a.shape != (len(x),) or a.dtype.kind not in 'iu' for a in (games, decisions)):
        raise ValueError('expected one integer game and decision id per row')

    contexts = {}
    for line in arrays['lines']:
        rec = json.loads(line)
        key = rec['game'], rec['decision']
        if key in contexts or any(type(k) is not int for k in key):
            raise ValueError('duplicate or invalid decision key')
        # Offer-only decisions have no rows and may omit the context.
        c = rec.get('v3_context')
        contexts[key] = None if c is None else context_type(**{k: _freeze(v) for k, v in c.items()})

    # Validate even rows dropped by the menu builder. Intern equal contexts
    # once rather than keeping a Python object reference for every afterstate.
    unique = {}
    lookup = {key: unique.setdefault(ctx, len(unique)) for key, ctx in contexts.items() if ctx is not None}
    ids = np.empty(len(x), np.int32)
    for i, (game, decision) in enumerate(zip(games, decisions, strict=True)):
        key = int(game), int(decision)
        try:
            ids[i] = lookup[key]
        except KeyError:
            raise ValueError(f'missing v3 context for {key}') from None
    return x, ids, list(unique)


def _expand(x, ids, contexts, build_dir, chunk):
    out = np.empty((len(x), native.WIDTH), np.float16)
    for start in range(0, len(x), chunk):
        groups = defaultdict(list)
        for i, ctx_id in enumerate(ids[start:start + chunk].tolist(), start):
            groups[ctx_id].append(i)
        for ctx_id, indices in groups.items():
            out[indices] = native.extend_v3(x[indices], contexts[ctx_id], dtype='float64', build_dir=build_dir)
    return out


def _pool_unique(trunk, rows):
    # Key on the complete expanded input, including context and signed zeros.
    # Opaque fixed-width records avoid hash collisions and numeric coercions.
    records = rows.view(np.dtype((np.void, rows.strides[0]))).reshape(-1)
    _, first, inverse = np.unique(records, return_index=True, return_inverse=True)
    if len(first) == len(rows):
        return trunk.features(rows)
    order = np.argsort(first)
    pooled = trunk.features(rows[first[order]])
    if pooled.shape != (len(first), trunk.d) or pooled.dtype != np.float16:
        raise ValueError('unexpected pooled features')
    return pooled[np.argsort(order)[inverse.reshape(-1)]]


def search_features(arrays, row_x, trunk, *, context_type, build_dir=native.DEFAULT_BUILD,
                    reuse_identical=False):
    """Pool used v3 search rows in bounded batches.

    reuse_identical evaluates each byte-identical expanded input once per
    batch, in first-occurrence order. Use only after qualifying dense output
    parity for the target checkpoint, device and batch shapes. Reduced batch
    sizes can change floating-point rounding. Keep cache identities separate.

    For verified v2 shards with full contexts and a frozen v3 trunk only.
    Preserve the dense float16 cache layout including zero rows for unused
    plans. The caller still owns source validation and feature cache identity.
    """
    if trunk.encoder != 'v3':
        raise ValueError('expected a v3 trunk')
    x, ids, contexts = _prepare(arrays, context_type)
    row_x = np.asarray(row_x)
    if row_x.ndim != 1 or row_x.dtype.kind not in 'iu':
        raise ValueError('expected integer row indices')
    used = np.unique(row_x)
    if len(used) and (used[0] < 0 or used[-1] >= len(x)):
        raise ValueError('row index outside the shard')
    features = np.zeros((len(x), trunk.d), np.float16)
    # Preserve original batch boundaries and, by default, exact batch shapes.
    for start in range(0, len(used), 8192):
        ix = used[start:start + 8192]
        rows = _expand(x[ix], ids[ix], contexts, build_dir, 1024)
        pooled = _pool_unique(trunk, rows) if reuse_identical else trunk.features(rows)
        if pooled.shape != (len(ix), trunk.d) or pooled.dtype != np.float16:
            raise ValueError('unexpected pooled features')
        features[ix] = pooled
        del rows
    return features
