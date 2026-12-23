"""Offline pooled feature cache for Python 3.14 with libzstd.

Use a fresh cache per verified source, trunk, precision and batch policy.
Keep the returned digest in memory like search_head.FeatureStore. Never load
an existing file without the digest from this run. Decoding materializes a
whole shard in RAM, unlike the default memory-mapped .npy cache.
"""
import hashlib
import struct

import numpy as np

_HEADER = struct.Struct('<8sQQ')
_MAGIC = b'v3f16le1'
_BLOCK = 8192


def save_features(path, features):
    """Create a new cache file and return its SHA256. Preserve every fp16 bit."""
    from compression import zstd

    if features.ndim != 2 or features.dtype != '<f2' or not features.shape[1]:
        raise ValueError('expected a little-endian float16 matrix')
    with open(path, 'xb') as raw:
        raw.write(_HEADER.pack(_MAGIC, *features.shape))
        with zstd.open(raw, 'wb', level=1) as out:
            if not len(features):
                out.write(b"")  # Emit an empty frame even when there are no blocks.
            for start in range(0, len(features), _BLOCK):
                block = np.ascontiguousarray(features[start:start + _BLOCK])
                # Adjacent exponent bytes compress better together. Split by
                # byte significance, retaining row order within each plane.
                planes = block.view('u1').reshape(-1, 2).T.copy()
                out.write(planes)
    with open(path, 'rb') as raw:
        return hashlib.file_digest(raw, 'sha256').hexdigest()


def load_features(path, digest, shape):
    """Check the writer's digest and expected (shard rows, trunk width)."""
    from compression import zstd

    with open(path, 'rb') as raw:
        if hashlib.file_digest(raw, 'sha256').hexdigest() != digest:
            raise ValueError('feature cache changed')
        raw.seek(0)
        if raw.read(_HEADER.size) != _HEADER.pack(_MAGIC, *shape):
            raise ValueError('unexpected feature cache header')
        features = np.empty(shape, dtype='<f2')
        with zstd.open(raw, 'rb') as src:
            for start in range(0, len(features), _BLOCK):
                block = features[start:start + _BLOCK]
                planes = src.read(block.nbytes)
                if len(planes) != block.nbytes:
                    raise ValueError('short feature cache')
                block.view('u1').reshape(-1, 2)[:] = np.frombuffer(planes, 'u1').reshape(2, -1).T
            if src.read(1):
                raise ValueError('extra feature bytes')
    return features
