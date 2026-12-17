"""Private offline R19 float64 LayerNorm probe for value and setup.

Call normalized_value(net) for NumPy T16v3 or normalized_setup(net) for P1.
Verify intermediate
and output bytes on the target machine before timing with verify=False.
Optionally call tag = prebuild(path) once in a trusted build process, pin
that tag independently, then supply prebuilt=(path, tag) in fresh workers.
Only use trusted local native code. No serving registration.
"""
import ctypes
import hashlib
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.vpto_perf_prod_dense import dense_setup, dense_value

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


_FLAGS = ('-O3', '-fPIC', '-fno-fast-math', '-ffp-contract=off',
          '-dynamiclib' if sys.platform == 'darwin' else '-shared', '-x', 'c', '-')


def _compile(path):
    subprocess.run(['cc', *_FLAGS, '-o', str(path), '-lm'], input=_SOURCE, text=True, check=True)


def _tag(blob):
    return hashlib.sha256(repr((_FLAGS, _SOURCE)).encode() + b'\0' + blob).hexdigest()


def prebuild(path):
    """Create a new offline artifact. Record the returned source, flags and binary digest."""
    with TemporaryDirectory() as directory:
        tmp = Path(directory) / 'norm.so'
        _compile(tmp)
        blob = tmp.read_bytes()
    with Path(path).open('xb') as stream:
        stream.write(blob)
    return _tag(blob)


@lru_cache(maxsize=2)
def _kernel(blob=None):
    with TemporaryDirectory() as directory:
        path = Path(directory) / 'norm.so'
        if blob is None:
            _compile(path)
        else:
            # Load the exact verified bytes, never reopen a mutable input path.
            path.write_bytes(blob)
        fn = ctypes.CDLL(str(path)).normalize
    ptr = ctypes.c_void_p
    fn.argtypes = [ctypes.c_size_t, ptr, ptr, ptr, ctypes.c_double, ptr]
    fn.restype = None
    return fn


def normalized_value(net, *, verify=True, prebuilt=None):
    local = dense_value(net, compact=True, verify=verify)
    return _install(net, local, verify, prebuilt)


def normalized_setup(net, *, verify=True, prebuilt=None):
    """Use the same ordered kernel on private P1 blocks, including singleton tails."""
    local = dense_setup(net, compact=True, verify=verify)
    return _install(net, local, verify, prebuilt)


def _install(net, local, verify, prebuilt):
    blob = None
    if prebuilt is not None:
        path, expected = prebuilt
        blob = Path(path).read_bytes()
        if _tag(blob) != expected:
            raise ValueError('unqualified LayerNorm artifact')
    fn = _kernel(blob)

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
