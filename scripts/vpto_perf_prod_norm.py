"""Private offline R19 float64 LayerNorm probe on top of dense_value.

Call normalized_value(net) on a pristine NumPy T16v3 net. Verify intermediate
and output bytes on the target machine before timing with verify=False.
The shared object lives only for this process. No serving registration.
"""
import ctypes
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.vpto_perf_prod_dense import dense_value

_SOURCE = r"""
#include <math.h>
#include <stddef.h>

// Match the eight accumulators and pairwise finish of NumPy's contiguous
// float64 reduction at exactly 128 elements. Keep the two passes separate.
static inline double mean128(const double *x) {
    double a[8];
    for (int j = 0; j < 8; ++j) a[j] = x[j];
    for (int i = 8; i < 128; i += 8)
        for (int j = 0; j < 8; ++j) a[j] += x[i+j];
    return (((a[0]+a[1])+(a[2]+a[3]))+((a[4]+a[5])+(a[6]+a[7]))) / 128.;
}

void normalize(size_t n, const double *x, const double *w, const double *b,
               double eps, double *restrict y) {
    for (size_t r = 0; r < n; ++r, x += 128, y += 128) {
        double m = mean128(x), sq[128];
        for (int i = 0; i < 128; ++i) {
            y[i] = x[i] - m;
            sq[i] = y[i] * y[i];
        }
        double denom = sqrt(mean128(sq) + eps);
        for (int i = 0; i < 128; ++i) y[i] = y[i] / denom * w[i] + b[i];
    }
}
"""


@lru_cache(maxsize=1)
def _kernel():
    with TemporaryDirectory() as directory:
        path = Path(directory) / 'norm.so'
        link = '-dynamiclib' if sys.platform == 'darwin' else '-shared'
        subprocess.run(['cc', '-O3', '-fPIC', '-fno-fast-math', '-ffp-contract=off',
                        link, '-x', 'c', '-', '-o', str(path), '-lm'], input=_SOURCE, text=True, check=True)
        fn = ctypes.CDLL(str(path)).normalize
    ptr = ctypes.c_void_p
    fn.argtypes = [ctypes.c_size_t, ptr, ptr, ptr, ctypes.c_double, ptr]
    fn.restype = None
    return fn


def normalized_value(net, *, verify=True):
    local = dense_value(net, compact=True, verify=verify)
    fn = _kernel()

    def norm(h, name):
        w, b = net.w[name + '.weight'], net.w[name + '.bias']
        if h.dtype != np.float64 or h.shape[-1:] != (128,) or any(
            a.dtype != np.float64 or a.shape != (128,) or not a.flags.c_contiguous or not a.flags.aligned
            for a in (w, b)
        ):
            raise ValueError('expected float64 rows and aligned contiguous 128-wide parameters')
        # A column-major reduction can use a different summation order.
        # Copying to C order would silently change it with verification off.
        if h.size and h.strides[-1] != h.itemsize:
            raise ValueError('expected contiguous LayerNorm feature axis')
        x = np.require(h, requirements=['C', 'A', 'E'])
        y = np.empty_like(x)
        fn(x.size // 128, x.ctypes.data, w.ctypes.data, b.ctypes.data, net._ln_eps, y.ctypes.data)
        if verify and y.tobytes() != net._ln(h, name).tobytes():
            raise ArithmeticError(f'LayerNorm bytes differ for {name}')
        return y

    local._ln = norm
    return local
