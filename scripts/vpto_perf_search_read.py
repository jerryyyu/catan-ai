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

    out = np.empty((len(x), native.WIDTH), np.float16)
    for start in range(0, len(x), chunk):
        stop = min(start + chunk, len(x))
        groups = defaultdict(list)
        for i in range(start, stop):
            key = int(games[i]), int(decisions[i])
            ctx = contexts.get(key)
            if ctx is None:
                raise ValueError(f'missing v3 context for {key}')
            groups[ctx].append(i)
        for ctx, indices in groups.items():
            out[indices] = native.extend_v3(x[indices], ctx, dtype='float64', build_dir=build_dir)
    return out
