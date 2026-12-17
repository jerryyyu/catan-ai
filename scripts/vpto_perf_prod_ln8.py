"""Private Apple Silicon #528 probe. Never installs into the serving runtime.

Build the private extension before timing. Use its create_f64 with the same
arguments as the stock module. For a float64 serving integration that already
supports _build_native_engine on doubles, use compact_ln8 on an unadapted net.
"""
from functools import lru_cache
from hashlib import sha256
import importlib.util
from pathlib import Path
import platform
import subprocess
import sysconfig
import tempfile

from scripts.vpto_perf_prod_f64 import compact

SOURCE = 'bfdb4eb1aca13dbaed8f1ebe687364b35b9308f01e0b5898d7bfd8437f464863'
VARIANT = '715646600140ed8f9c7e560bf32d32c602a345e199e48d4b35221700deb11106'

# Eight independent sums hide reduction latency without reordering a
# single row. The original loop handles the final, single-token norm.
LOOP = """\
    for (int r = 0; r + 8 <= rows; r += 8) {
        double mu[8] = {0}, var[8] = {0};
        const double *base = x + (size_t)r * D_MODEL;
        for (int j = 0; j < D_MODEL; ++j) {
            #pragma clang loop unroll(full)
            for (int t = 0; t < 8; ++t) mu[t] += base[t*D_MODEL+j];
        }
        for (int t = 0; t < 8; ++t) mu[t] *= invD;
        for (int j = 0; j < D_MODEL; ++j) {
            #pragma clang loop unroll(full)
            for (int t = 0; t < 8; ++t) {
                double d = base[t*D_MODEL+j] - mu[t];
                var[t] += d*d;
            }
        }
        for (int t = 0; t < 8; ++t) {
            double inv = 1.0 / sqrt(var[t] * invD + LN_EPS_F64);
            double *yr = y + (size_t)(r+t) * D_MODEL;
            for (int j = 0; j < D_MODEL; ++j)
                yr[j] = (base[t*D_MODEL+j] - mu[t]) * inv * w[j] + b[j];
        }
    }
"""


def source():
    raw = (Path(__file__).resolve().parents[1] / 'src/catan_ai/_tiles_accel.c').read_bytes()
    if sha256(raw).hexdigest() != SOURCE:
        raise ValueError('unexpected #528 source')
    text = raw.decode()
    pos = text.index('    for (int r = 0; r < rows;', text.index('static inline void ln_f64'))
    tail = text[pos:].replace('int r = 0; r < rows', 'int r = rows / 8 * 8; r < rows', 1)
    # Give both capsule types and the module private names.
    result = (text[:pos] + LOOP + tail).replace('_tiles_accel', '_ln8').encode()
    if sha256(result).hexdigest() != VARIANT:
        raise ValueError('unexpected interleaved kernel')
    return result


# Qualified Mini build only. A different toolchain needs separate parity evidence.
PREBUILT = '276e182b4a36c3f5cecec7599055a983aac4d79caf3b9306e3c93a6718ad3356'


def build_bytes():
    if platform.system() != 'Darwin' or platform.machine() != 'arm64':
        raise RuntimeError('requires Apple Silicon')
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / 'probe.c'
        src.write_bytes(source())
        lib = src.with_name('_ln8.so')
        subprocess.run(['clang', '-O3', '-DNDEBUG', '-bundle', '-undefined', 'dynamic_lookup',
                        '-I' + sysconfig.get_path('include'), str(src), '-framework', 'Accelerate',
                        '-o', str(lib)], check=True)
        return lib.read_bytes()


@lru_cache(maxsize=2)
def _load(artifact):
    if platform.system() != 'Darwin' or platform.machine() != 'arm64':
        raise RuntimeError('requires Apple Silicon')
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / '_ln8.so'
        lib.write_bytes(build_bytes() if artifact is None else artifact)
        spec = importlib.util.spec_from_file_location('_ln8', lib)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not mod.HAS_ACCELERATE or Path(mod.__file__).resolve() != lib.resolve():
            raise RuntimeError('unexpected extension')
        mod.binary_sha256 = sha256(lib.read_bytes()).hexdigest()
        return mod


def kernel(*, prebuilt=None):
    """Use the exact offline artifact if requested. Never compile on a bad pin."""
    if prebuilt is None:
        return _load(None)
    raw = Path(prebuilt).read_bytes()
    if sha256(raw).hexdigest() != PREBUILT:
        raise ValueError('unqualified prebuilt ln8 binary')
    # Load only verified bytes, never reopen the caller's path in the loader.
    return _load(raw)


def compact_ln8(net, *, prebuilt=None):
    local = compact(net, query_block=True)
    mod = kernel(prebuilt=prebuilt)
    local._build_native_engine(mod)
    if local._native_mod is not mod or local._native_engine is None:
        raise RuntimeError('requires the float64 Accelerate integration and active f64 scope')
    return local
