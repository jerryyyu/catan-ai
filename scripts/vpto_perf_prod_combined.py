"""Offline-only Apple Accelerate v3 and P1 encoders. Fresh immutable float64 serving nets.

Keep NumPy exp on the original score shape and use the same reduction trees
as the ordered LayerNorm and 24-key softmax probes. Check every score by
default. Requalify per host, release and BLAS build before disabling checks.
"""

import ctypes as c
import hashlib
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import vpto_perf_prod_norm as norm
from scripts.vpto_perf_prod_dense import _setup, dense_value

_CORE = r"""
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

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <string.h>

static void linear(int n, int k, int m, double *x, double **w, double *y) {
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n,m,k, 1,x,k,w[0],m,0,y,m);
    for (int i=0; i<n; ++i)
        for (int j=0; j<m; ++j) y[i*m+j] += w[1][j];
}

// Each token stores Q, K, V in three 128-wide blocks, four heads apiece.
// Read the original strides directly, retaining the final eight aligned queries.
void before(int n, int width, int share, double *h, double **w, double *qkv, double *s,
            double *t, double scale, double eps) {
    // Recheck actual token bytes after row selection. No other layer or
    // menu contributes to this buffer. Use qkv as scratch before projection.
    share = share && n >= 4;
    for (int i=1; share && i<n; ++i)
        if (memcmp(h,h+i*24*128,19*128*sizeof(double))) share=0;
    if (share) {
        memcpy(qkv,h,19*128*sizeof(double));
        for (int i=0; i<n; ++i)
            memcpy(qkv+(19+i*5)*128,h+(i*24+19)*128,5*128*sizeof(double));
        normalize(19+5*n,qkv,w[0],w[1],eps,t);
        linear(19+5*n,128,384,t,w+2,qkv);
        // Expand backwards so each five-token suffix is consumed before
        // its packed slot can be overwritten. Row zero is already complete.
        for (int i=n-1; i>0; --i) {
            memmove(qkv+(24*i+19)*384,qkv+(19+5*i)*384,5*384*sizeof(double));
            memcpy(qkv+24*i*384,qkv,19*384*sizeof(double));
        }
    } else {
        normalize(n*24,h,w[0],w[1],eps,t);
        linear(n*24,128,384,t,w+2,qkv);
    }
    for (int i=0; i<n*4; ++i) {
        double *q = qkv + (i/4)*24*384 + (i%4)*32;
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, width,24,32,
                    1,q+(24-width)*384,384,q+128,384,0,s+i*width*24,24);
    }
    center(n*4*width,s,scale);
}

void after(int n, int width, int keep, double *h, double **w, double *qkv,
           double *s, double *t, double *a, double *y, double *f, double eps) {
    divide24(n*4*width,s);
    for (int i=0; i<n*4; ++i) {
        double *v = qkv + (i/4)*24*384 + (i%4)*32 + 256;
        // Interleave the heads in the output instead of transposing a copy.
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, width,32,24,
                    1,s+i*width*24,24,v,384,0,a+(i/4)*width*128+(i%4)*32,128);
    }
    // Only the global token reaches the final head. The singleton keeps
    // eight rows to avoid a switch to a different GEMV reduction.
    if (keep < width)
        for (int i=0; i<n; ++i)
            memcpy(a+i*128,a+((i+1)*width-1)*128,128*sizeof(double));
    int r = n*keep;
    linear(r,128,128,a,w+4,y);
    for (int i=0; i<n; ++i)
        for (int j=0; j<keep*128; ++j) y[i*keep*128+j] += h[(i*24+24-keep)*128+j];
    normalize(r,y,w[6],w[7],eps,t);
    // Fuse the bias and ReLU passes. The conditional preserves -0 and NaN
    // and permits vector stores even without fast-math.
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                r,256,128,1,t,128,w[8],256,0,f,256);
    for (int i=0; i<r; ++i)
        for (int j=0; j<256; ++j) {
            double z = f[i*256+j] + w[9][j];
            f[i*256+j] = z < 0 ? 0 : z;
        }
    linear(r,256,128,f,w+10,t);
    for (int i=0; i<r*128; ++i) y[i] += t[i];
}
"""


_FLAGS = (
    '-dynamiclib',
    # Keep the random build directory out of LC_ID_DYLIB, the UUID and the signature.
    '-Wl,-install_name,@rpath/catan_v3_combined.dylib',
    '-O3',
    '-fPIC',
    '-fno-fast-math',
    '-ffp-contract=off',
    '-framework',
    'Accelerate',
    '-x',
    'c',
    '-',
)


def _compile(path):
    if sys.platform != 'darwin':
        raise RuntimeError('requires Apple Accelerate')
    subprocess.run(['cc', *_FLAGS, '-o', str(path)], input=norm._SOURCE + _CORE, text=True, check=True)


def _tag(blob):
    return hashlib.sha256(repr((_FLAGS, norm._SOURCE, _CORE)).encode() + b'\0' + blob).hexdigest()


def prebuild(path):
    """Build once on the target host. Pin the returned digest independently of the trusted artifact."""
    with TemporaryDirectory() as directory:
        tmp = Path(directory) / 'combined.dylib'
        _compile(tmp)
        blob = tmp.read_bytes()
    with Path(path).open('xb') as stream:
        stream.write(blob)
    return _tag(blob)


@lru_cache(maxsize=2)
def _kernel(blob=None):
    if sys.platform != 'darwin':
        raise RuntimeError('requires Apple Accelerate')
    with TemporaryDirectory() as directory:
        path = Path(directory) / 'combined.dylib'
        if blob is None:
            _compile(path)
        else:
            # Only load the exact verified bytes, even if the input path changes.
            path.write_bytes(blob)
        lib = c.CDLL(str(path))
    lib.before.argtypes = [c.c_int] * 3 + [c.c_void_p] * 5 + [c.c_double] * 2
    lib.after.argtypes = [c.c_int] * 3 + [c.c_void_p] * 8 + [c.c_double]
    lib.before.restype = lib.after.restype = None
    return lib


def _layer(net, i):
    arrays = []
    for key, shape in [
        ('norm1', (128,)),
        ('self_attn.in_proj', (128, 384)),
        ('self_attn.out_proj', (128, 128)),
        ('norm2', (128,)),
        ('linear1', (128, 256)),
        ('linear2', (256, 128)),
    ]:
        prefix = f'encoder.layers.{i}.' + key + ('_' if key.endswith('in_proj') else '.')
        weights = net.wt if len(shape) == 2 else net.w
        for a, expected in [(weights[prefix + 'weight'], shape), (net.w[prefix + 'bias'], (shape[-1],))]:
            if (
                type(a) is not np.ndarray
                or a.dtype != np.float64
                or a.shape != expected
                or not a.flags.c_contiguous
                or not a.flags.aligned
            ):
                raise ValueError('expected aligned contiguous float64 encoder weights')
            arrays.append(a)
    # Retain owners even if the original parameter dictionary is replaced.
    return arrays, (c.c_void_p * 12)(*(a.ctypes.data for a in arrays))


def _bind_encoder(model, net, verify, prebuilt):
    layers = [_layer(net, i) for i in range(4)]
    blob = None
    if prebuilt is not None:
        path, expected = prebuilt
        blob = Path(path).read_bytes()
        if _tag(blob) != expected:
            raise ValueError('unqualified combined artifact')
    lib = _kernel(blob)
    # The combined library already exports the ordered normalization used by the head.
    norm._bind_norm(model, net, norm._configure(lib.normalize), verify)

    def encode(h, share=False):
        n = len(h)
        if not 0 < n <= 1024 or h.dtype != np.float64 or h.shape != (n, 24, 128):
            raise ValueError('expected 1 to 1024 float64 token blocks')
        h = np.require(h, requirements=['C', 'A', 'W', 'E']).reshape(-1)
        q, s, t, a, y, f = [np.empty(n * 24 * k) for k in [384, 96, 128, 128, 128, 256]]
        qp, sp, tp, ap, fp = [z.ctypes.data for z in (q, s, t, a, f)]
        for i, (_, w) in enumerate(layers):
            width = 8 if i == 3 else 24
            keep = 1 if i == 3 and n > 1 else width
            lib.before(n, width, int(share and i == 0), h.ctypes.data, w, qp, sp, tp,
                       model._sqrt_hd, model._ln_eps)
            z = s[: n * 4 * width * 24]
            np.exp(z, out=z)
            lib.after(n, width, keep, h.ctypes.data, w, qp, sp, tp, ap, y.ctypes.data, fp, model._ln_eps)
            h, y = y, h
        return h[: n * keep * 128].reshape(n, keep, 128)[:, -1]

    return encode


def combined_setup(net, *, verify=True, prebuilt=None):
    """Offline P1. Preserve dense_setup's 64-row blocks and full global projection and head."""
    return _setup(net, verify, lambda model: _bind_encoder(model, net, verify, prebuilt))


def combined_value(net, *, verify=True, prebuilt=None, share_tiles=False):
    """Optionally supply (trusted local path, independently pinned prebuild tag).

    share_tiles projects identical standardized tile rows once within a batch.
    Requalify on the target BLAS before timing with verification disabled.
    """
    model = dense_value(net, compact=True, verify=verify)
    encode = _bind_encoder(model, net, verify, prebuilt)

    def project(x):
        n = len(x)
        if not 0 < n <= 1024:
            raise ValueError('expected 1 to 1024 serving rows')
        tiles = x[:, model.tidx]
        share = share_tiles and n >= 4 and np.all(tiles[1:].view(np.uint64) == tiles[:1].view(np.uint64))
        if share:
            projected = np.broadcast_to(model._lin(tiles[:1], 'tile'), (n, 19, 128))
        else:
            projected = model._lin(tiles, 'tile')
        h = np.concatenate(
            [
                projected,
                model._lin(x[:, model.pidx], 'player'),
                model._lin(x[:, model.gidx], 'glob')[:, None],
            ],
            axis=1,
        )
        h += model.embed
        if h.dtype != np.float64 or h.shape != (n, 24, 128):
            raise ValueError('invalid v3 token layout')
        return h, share

    def finish(x, last, ids=None):
        if ids is not None:
            # Restore the original head shape for the same reason. No
            # omitted score is returned or exposed to the caller.
            full = np.zeros((len(x), 128), dtype=last.dtype)
            full[ids] = last
            last = full
        scores = model._lin(model._ln(last, 'norm'), 'head')[:, 0]
        if ids is not None:
            scores = scores[ids]
        if verify:
            ref = net._numpy_forward_standardized(x)
            if ids is not None:
                ref = ref[ids]
            if scores.tobytes() != ref.tobytes():
                raise ArithmeticError('combined v3 score bytes differ')
        return scores

    def forward(x, ids=None):
        # Preserve the global projection shape even for a selected subset.
        h, share = project(x)
        return finish(x, encode(h if ids is None else h[ids], share), ids)

    def grouped_logits(groups, *, selections=None):
        """Score independent, already available menus for this one immutable net.

        Preserve each game's projection and head shapes. Combining raw rows
        can change GEMV/GEMM reduction order. Never wait for another game or
        share a cache between seats. Callers route each result by input order.

        For sparse trade ranking, pass one increasing index list per menu,
        each starting with the baseline. Preserve each global projection and
        restore the original head shape independently for each recipient.
        """
        groups = tuple(groups)
        if not groups or any(len(g) == 0 for g in groups) or sum(map(len, groups)) > 1024:
            raise ValueError('expected nonempty groups totaling 1 to 1024 rows')
        if selections is None:
            picks = [None] * len(groups)
        else:
            selections = tuple(selections)
            if len(selections) != len(groups):
                raise ValueError('expected one selection per group')
            picks = [selection(g, ids) for g, ids in zip(groups, selections, strict=True)]
        if len(groups) == 1:
            return [forward(model.standardize(groups[0]), picks[0])]
        xs = [model.standardize(g) for g in groups]
        sizes = [len(x) if ids is None else len(ids) for x, ids in zip(xs, picks, strict=True)]
        if selections is None or share_tiles:
            blocks = []
            for x, ids in zip(xs, picks, strict=True):
                h, _ = project(x)
                blocks.append(h if ids is None else h[ids])
            last = encode(np.concatenate(blocks))
        else:
            # Tile and player matmuls are batched over independent rows.
            # The global projection reduces a 2-D matrix, so keep its
            # original GEMM shape even when a recipient has one survivor.
            selected = []
            globals_ = []
            for x, ids in zip(xs, picks, strict=True):
                glob = model._lin(x[:, model.gidx], 'glob')
                globals_.append(glob if ids is None else glob[ids])
                selected.append(x if ids is None else x[ids])
            joined = np.concatenate(selected)
            h = np.concatenate([
                model._lin(joined[:, model.tidx], 'tile'),
                model._lin(joined[:, model.pidx], 'player'),
                np.concatenate(globals_)[:, None],
            ], axis=1)
            h += model.embed
            last = encode(h)
        results = []
        start = 0
        for x, ids, size in zip(xs, picks, sizes, strict=True):
            stop = start + size
            results.append(finish(x, last[start:stop], ids))
            start = stop
        return results

    def selection(rows, indices):
        ids = list(indices)
        if (
            not ids
            or any(type(i) is not int for i in ids)
            or ids[0] != 0
            or ids[-1] >= len(rows)
            or any(a >= b for a, b in zip(ids, ids[1:]))
        ):
            raise ValueError('expected increasing row indices starting at zero')
        return None if len(ids) == len(rows) else ids

    def selected_logits(rows, indices):
        """Score the baseline and a sorted subset of this recipient's trade rows."""
        ids = selection(rows, indices)
        return forward(model.standardize(rows), ids)

    model.grouped_logits = grouped_logits
    model.selected_logits = selected_logits
    model._numpy_forward_standardized = lambda x: forward(x)
    return model
