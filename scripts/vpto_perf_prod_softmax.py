"""Opt-in offline v3 float64 attention. Keep NumPy exp and the 24-key reduction order."""
import ctypes
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MethodType

import numpy as np

from scripts.vpto_perf_prod_dense import _dense
from scripts.vpto_perf_prod_norm import normalized_value

_SOURCE = r"""
#include <stddef.h>

void center(size_t n, double *x, double scale) {
    for (size_t r = 0; r < n; ++r, x += 24) {
        for (int j = 0; j < 24; ++j) x[j] /= scale;
        double m = x[0];
        for (int j = 1; j < 24; ++j) if (x[j] > m) m = x[j];
        for (int j = 0; j < 24; ++j) x[j] -= m;
    }
}

void divide24(size_t n, double *x) {
    for (size_t r = 0; r < n; ++r, x += 24) {
        double a[8];
        for (int j = 0; j < 8; ++j) a[j] = (x[j] + x[j+8]) + x[j+16];
        double sum = ((a[0]+a[1])+(a[2]+a[3])) + ((a[4]+a[5])+(a[6]+a[7]));
        for (int j = 0; j < 24; ++j) x[j] /= sum;
    }
}
"""


@lru_cache(maxsize=1)
def _kernel():
    with TemporaryDirectory() as directory:
        path = Path(directory) / 'softmax.so'
        link = '-dynamiclib' if sys.platform == 'darwin' else '-shared'
        subprocess.run(['cc', '-O3', '-fPIC', '-fno-fast-math', '-ffp-contract=off',
                        link, '-x', 'c', '-', '-o', str(path)], input=_SOURCE, text=True, check=True)
        lib = ctypes.CDLL(str(path))
    args = [ctypes.c_size_t, ctypes.c_void_p]
    lib.center.argtypes = [*args, ctypes.c_double]
    lib.divide24.argtypes = args
    lib.center.restype = lib.divide24.restype = None
    return lib


def _softmax(scores, scale, *, verify=True):
    """Mutate only a fresh dense attention matrix. The caller supplies finite model inputs."""
    if (type(scores) is not np.ndarray or scores.dtype != np.float64 or scores.shape[-1:] != (24,)
            or not scores.flags.carray):
        raise ValueError('expected writable aligned C-contiguous float64 rows with 24 keys')
    if verify:
        ref = scores.copy()
        ref /= scale
        ref -= ref.max(-1, keepdims=True)
        np.exp(ref, out=ref)
        ref /= ref.sum(-1, keepdims=True)
    lib = _kernel()
    rows, ptr = scores.size // 24, scores.ctypes.data
    lib.center(rows, ptr, scale)
    np.exp(scores, out=scores)
    lib.divide24(rows, ptr)
    if verify and scores.tobytes() != ref.tobytes():
        raise ArithmeticError('attention probability bytes differ')


def softmax_value(net, *, verify=True):
    """Requalify on the target machine before timing. Does not install on a live model."""
    local = normalized_value(net, verify=verify)
    _kernel()

    def attention(scores, scale):
        _softmax(scores, scale, verify=verify)

    def forward(self, x):
        y = _dense(self, x, compact=True, softmax=attention)
        if verify and y.tobytes() != net._numpy_forward_standardized(x).tobytes():
            raise ArithmeticError('v3 softmax logits differ from reference')
        return y

    local._numpy_forward_standardized = MethodType(forward, local)
    return local
