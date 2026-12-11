"""Build and load the opt-in CPU graph aggregation kernel for the CatanRL critic."""

import argparse
from collections import OrderedDict
from contextlib import contextmanager
import ctypes
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess

SOURCE = Path(__file__).with_suffix('.cpp')
DEFAULT = Path(__file__).resolve().parents[2] / 'runs/catanrl-native-graph-v1'
BINARY = 'aggregate.dylib' if platform.system() == 'Darwin' else 'aggregate.so'
ADJACENCY = ('node_from_node', 'node_from_edge', 'node_from_tile', 'tile_from_node', 'edge_from_node')


def build(target: Path):
    target.mkdir(parents=True, exist_ok=False)
    binary = target / BINARY
    flags = ['-dynamiclib'] if platform.system() == 'Darwin' else ['-shared', '-fPIC']
    subprocess.run(['c++', '-std=c++17', '-O3', *flags, str(SOURCE), '-o', str(binary)], check=True)
    receipt = {'source_sha256': sha256(SOURCE.read_bytes()).hexdigest(),
               'binary_sha256': sha256(binary.read_bytes()).hexdigest()}
    with (target / 'build.json').open('x') as stream:
        stream.write(json.dumps(receipt, indent=2) + '\n')
    return receipt


def verify(target: Path):
    receipt = json.loads((target / 'build.json').read_bytes())
    path = target / BINARY
    if (receipt['source_sha256'] != sha256(SOURCE.read_bytes()).hexdigest()
            or receipt['binary_sha256'] != sha256(path.read_bytes()).hexdigest()):
        raise ValueError('CatanRL graph kernel differs from its local build receipt')
    return path, receipt


class SparseAggregation:
    """The graph operations registered for one value forward on this worker."""

    def __init__(self, target: Path):
        import numpy as np
        import torch

        path, _ = verify(target)
        self.numpy = np
        self.torch = torch
        self.library = ctypes.CDLL(str(path))
        self.aggregate = self.library.aggregate
        self.aggregate.restype = None
        self.aggregate.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4
        self.memo = OrderedDict()
        self.active = {}

    def _csr(self, matrix):
        np = self.numpy
        dense = np.ascontiguousarray(matrix.numpy())
        key = dense.shape, dense.tobytes()
        entry = self.memo.get(key)
        if entry is None:
            positions = np.nonzero(dense)
            offsets = np.zeros(dense.shape[0] + 1, dtype=np.int32)
            np.cumsum(np.count_nonzero(dense, axis=1), out=offsets[1:])
            entry = (offsets, np.asarray(positions[1], dtype=np.int32), dense[positions])
            self.memo[key] = entry
            if len(self.memo) > 32:
                self.memo.popitem(last=False)
        else:
            self.memo.move_to_end(key)
        return entry

    def register(self, single, expanded):
        for attr in ADJACENCY:
            self.active[id(getattr(expanded, attr))] = self._csr(getattr(single, attr)[0])

    @contextmanager
    def forward(self):
        torch = self.torch
        original = torch.bmm

        def multiply(matrix, rows, **kwargs):
            csr = self.active.get(id(matrix))
            if csr is None or kwargs or rows.device.type != 'cpu' or rows.dtype != torch.float32:
                return original(matrix, rows, **kwargs)
            batch, nodes, width = rows.shape
            rows = rows.contiguous()
            target = matrix.shape[1]
            out = torch.empty((batch, target, width), dtype=rows.dtype)
            self.aggregate(*(a.ctypes.data for a in csr), rows.data_ptr(), out.data_ptr(),
                           batch, nodes, target, width)
            return out

        torch.bmm = multiply
        try:
            yield
        finally:
            torch.bmm = original
            self.active.clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT)
    args = parser.parse_args()
    print(json.dumps(build(args.out), indent=2))


if __name__ == '__main__':
    main()
