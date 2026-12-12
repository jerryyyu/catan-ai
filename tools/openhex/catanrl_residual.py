"""Opt-in native residual fusion for the CatanRL value critic."""

import argparse
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess


SOURCE = Path(__file__).with_suffix('.cpp')
DEFAULT = Path(__file__).resolve().parents[2] / 'runs/catanrl-residual-v1'
BINARY = 'residual.dylib' if platform.system() == 'Darwin' else 'residual.so'


def build(target):
    target.mkdir(parents=True, exist_ok=False)
    binary = target / BINARY
    flags = ['-dynamiclib'] if platform.system() == 'Darwin' else ['-shared', '-fPIC']
    subprocess.run(['c++', '-std=c++17', '-O3', '-ffp-contract=off', *flags, str(SOURCE), '-o', str(binary)],
                   check=True)
    pin = {'source_sha256': sha256(SOURCE.read_bytes()).hexdigest(), 'binary_sha256': sha256(binary.read_bytes()).hexdigest()}
    with (target / 'build.json').open('x') as stream:
        stream.write(json.dumps(pin, indent=2) + '\n')
    return pin


def verify(target=DEFAULT):
    path = target / BINARY
    pin = json.loads((target / 'build.json').read_bytes())
    if pin != {'source_sha256': sha256(SOURCE.read_bytes()).hexdigest(), 'binary_sha256': sha256(path.read_bytes()).hexdigest()}:
        raise ValueError('CatanRL residual kernel differs from its local build receipt')
    return path, pin


class FusedResidual:
    def __init__(self, target):
        import torch

        path, _ = verify(target)
        self.torch = torch
        self.library = ct.CDLL(str(path))
        for fn, pointers in ((self.library.forward_two, 4), (self.library.forward_four, 6)):
            fn.argtypes = [ct.c_void_p] * pointers + [ct.c_int] * 3 + [ct.c_ssize_t] * 2
            fn.restype = None

    def __call__(self, update, previous, terms, valid):
        if len(terms) not in (1, 3):
            raise ValueError('residual fusion supports one or three ordered additions')
        torch = self.torch
        dense = (update, previous, *terms)
        if (update.ndim != 3 or not all(x.dtype == torch.float32 and x.device.type == 'cpu'
                                       and x.shape == update.shape and x.is_contiguous() for x in dense)
                or valid.dtype != torch.float32 or valid.device.type != 'cpu'
                or valid.shape != (*update.shape[:2], 1)):
            raise TypeError('unexpected CatanRL residual tensor schema')
        fn = self.library.forward_two if len(terms) == 1 else self.library.forward_four
        fn(*(x.data_ptr() for x in (*dense, valid)), *update.shape, *valid.stride()[:2])
        return update


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT)
    print(json.dumps(build(parser.parse_args().out), indent=2))
