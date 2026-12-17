"""Offline float64 probe only. Build before timing and compare against #556.

Adjacent board states often share tile tokens. Reuse only bit-identical
first-layer inputs, expanding in reverse since source[i] <= i. At the
last layer only the global query contributes to the output. Keep every
key and value, zero the seven dummy queries and reuse attention and FFN
scratch before those buffers are needed. Rounded query count <= 24*B.
Accelerate may change reduction order by shape. Recheck exact prediction
bytes on each target before using this in a timing comparison.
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

from scripts import vpto_perf_prod_ln8 as ln

VARIANT = '8d9014b0ca2014e97111bc3d8578b6975352c51af082a971bdff421ebb85a7ae'

PROJECTIONS = r"""        if (l == 0 && B > 1 && B <= 128) {
            int source[128*T_TOKENS], used=0;
            for (int i=0; i<N; ++i) {
                const double *x=e->h + i*D_MODEL;
                if (i>=T_TOKENS && !memcmp(x, x-T_TOKENS*D_MODEL, D_MODEL*sizeof(double)))
                    source[i]=source[i-T_TOKENS];
                else {
                    source[i]=used;
                    memcpy(e->attn_out + used++*D_MODEL, x, D_MODEL*sizeof(double));
                }
            }
            int padded=(used+15)/16*16;
            if (padded>N) padded=N;
            memset(e->attn_out+used*D_MODEL, 0, (padded-used)*D_MODEL*sizeof(double));
            ln_f64(e->attn_out, ly->ln1_w, ly->ln1_b, e->hn, padded);
            gemm_f64(0, padded, 3*D_MODEL, D_MODEL, 1., e->hn, D_MODEL, ly->qkv_wt, 3*D_MODEL, 0., e->qkv, 3*D_MODEL);
            for (int i=0;i<used;++i)
                for(int j=0;j<3*D_MODEL;++j) e->qkv[i*3*D_MODEL+j]+=ly->qkv_b[j];
            for(int i=N-1;i>=0;--i)
                if(source[i]!=i) memcpy(e->qkv+i*3*D_MODEL,e->qkv+source[i]*3*D_MODEL,3*D_MODEL*sizeof(double));
        } else
        if (queries == 8) {
            ln_f64(e->h, ly->ln1_w, ly->ln1_b, e->hn, N);
            gemm_f64(0, N, 2*D_MODEL, D_MODEL, 1., e->hn, D_MODEL, ly->qkv_wt+D_MODEL, 3*D_MODEL, 0., e->qkv+D_MODEL, 3*D_MODEL);
            int padded=(B+15)/16*16;
            for(int b=0;b<B;++b)
                memcpy(e->attn_out+b*D_MODEL, e->hn+((b+1)*T_TOKENS-1)*D_MODEL,D_MODEL*sizeof(double));
            memset(e->attn_out+B*D_MODEL,0,(padded-B)*D_MODEL*sizeof(double));
            gemm_f64(0,padded,D_MODEL,D_MODEL,1.,e->attn_out,D_MODEL,ly->qkv_wt,3*D_MODEL,0.,e->ffn,D_MODEL);
            for(int i=0;i<N;++i){
                double *r=e->qkv+i*3*D_MODEL;
                if(i%T_TOKENS==T_TOKENS-1){
                    for(int j=0;j<D_MODEL;++j)r[j]=e->ffn[(i/T_TOKENS)*D_MODEL+j]+ly->qkv_b[j];
                } else if(i%T_TOKENS>=T_TOKENS-queries) memset(r,0,D_MODEL*sizeof(double));
                for(int j=D_MODEL;j<3*D_MODEL;++j)r[j]+=ly->qkv_b[j];
            }
        } else
"""


def source():
    raw = ln.source().decode().replace('_ln8', '_qkv3')
    start = raw.index('        ln_f64(e->h, ly->ln1_w')
    end = raw.index('        for (int b = 0; b < B; ++b)', start)
    result = (raw[:start] + PROJECTIONS + '{\n' + raw[start:end] + '}\n' + raw[end:]).encode()
    if sha256(result).hexdigest() != VARIANT:
        raise ValueError('unexpected projection kernel')
    return result


# Qualified Mini build only. A different toolchain needs separate parity evidence.
PREBUILT = '7a8b1747ac0a376a94eaf39fdde0706fefa79336febe244af09045dd3147d153'


def build_bytes():
    if platform.system() != 'Darwin' or platform.machine() != 'arm64':
        raise RuntimeError('requires Apple Silicon')
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / 'probe.c'
        src.write_bytes(source())
        lib = src.with_name('_qkv3.so')
        subprocess.run(['clang', '-O3', '-DNDEBUG', '-bundle', '-undefined', 'dynamic_lookup',
                        '-I' + sysconfig.get_path('include'), str(src), '-framework', 'Accelerate',
                        '-o', str(lib)], check=True)
        return lib.read_bytes()


@lru_cache(maxsize=2)
def _load(artifact):
    if platform.system() != 'Darwin' or platform.machine() != 'arm64':
        raise RuntimeError('requires Apple Silicon')
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / '_qkv3.so'
        lib.write_bytes(build_bytes() if artifact is None else artifact)
        spec = importlib.util.spec_from_file_location('_qkv3', lib)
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
        raise ValueError('unqualified prebuilt QKV binary')
    # Load only verified bytes, never reopen the caller's path in the loader.
    return _load(raw)


def compact_qkv(net, *, prebuilt=None):
    local = compact(net, query_block=True)
    mod = kernel(prebuilt=prebuilt)
    local._build_native_engine(mod)
    if local._native_mod is not mod or local._native_engine is None:
        raise RuntimeError('requires the float64 Accelerate integration and active f64 scope')
    return local


def compact_mixed(net):
    """Keep singleton calls on LN8 and use compact QKV on larger batches.

    Offline and serial only. Build both private workspaces before timing.
    Route whole calls to preserve chunk boundaries, including a final
    one-row chunk in a larger call. Use compact_qkv for unmixed timings.
    """
    local = compact_qkv(net)
    single = ln.compact_ln8(net)._native_forward
    batch = local._native_forward

    def forward(rows, standardize):
        return (single if len(rows) == 1 else batch)(rows, standardize)

    local._native_forward = forward
    return local
