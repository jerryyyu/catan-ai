"""A sealed encoder-v2 value shard, as the retired ``reencode_v2.py`` wrote it: the training tests' input."""
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.train_value_v2 import shard_stats


def write_shard(output, split, index, chunk, results):
    """Write one shard (``open('x')``) and its sidecar binding the NPZ bytes, rows and games."""
    xs = [x for _, gx, *_ in results for x in gx]
    ys = [y for _, _, gy, *_ in results for y in gy]
    games = [s for s, gx, *_ in results for _ in gx]
    ks = [k for _, _, _, gk, *_ in results for k in gk]
    arrays = {'x': np.asarray(xs, dtype=np.float16), 'y': np.asarray(ys, dtype=np.uint8),
              'game': np.asarray(games, dtype=np.int32), 'leaf': np.asarray([k[2] for k in ks], dtype=np.float32),
              'shared': np.asarray([k[3] for k in ks], dtype=np.float32)}
    name = Path(output) / f'{split}-{index:04d}.npz'
    with name.open('xb') as stream:
        np.savez(stream, **arrays)
    sidecar = {'split': split, 'seeds': [chunk[0], chunk[-1]], **shard_stats(arrays),
               'npz_sha256': hashlib.sha256(name.read_bytes()).hexdigest(), 'source_sha256': {str(r[0]): r[4] for r in results},
               'truncated_games': sorted(r[0] for r in results if len(r) > 5 and r[5])}
    with name.with_suffix('.json').open('x') as stream:
        json.dump(sidecar, stream)
    return name
