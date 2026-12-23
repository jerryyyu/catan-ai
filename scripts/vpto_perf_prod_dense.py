"""Offline R19 probe. Requalify exact outputs on the target NumPy/BLAS build.

Install on one fresh V3ServingNet.inner before binding. No serving defaults.
Keep the input batch, output order, and all 24 keys. Flatten token projections
within one batch only. As in #530 the final layer computes eight aligned queries.
"""
from copy import copy
from types import MethodType

import numpy as np

from catan_ai.tiles_value import D, HEADS, LAYERS, TilesValueNet, tokenize
from scripts.value_swap_seat import _v3


def dense_value(net, *, verify=True, compact=False):
    """Default to byte checks on every call. Disable only for matched timings.

    compact keeps eight aligned final attention queries but projects only
    the global result per example for multi-row batches.
    """
    if (type(net) is not _v3().TilesValueNetV3 or net.dtype_name != 'float64'
            or net._native_engine is not None
            or any(k in vars(net) for k in ('logits', '_numpy_forward_standardized', '_lin', '_ln', '_attention'))):
        raise ValueError('expected a pristine float64 NumPy v3 net')
    return _bind(copy(net), net, verify, compact, False)


def shared_value(net, *, verify=True):
    """Private #584 model with batch-local first-layer sharing for trade menus."""
    from scripts.vpto_perf_prod_norm import normalized_value

    local = normalized_value(net, verify=verify)
    return _bind(local, net, verify, True, True)


def _bind(local, net, verify, compact, share):
    def forward(self, x):
        if share and len(x) >= 4:
            y = _shared(self, x)
        else:
            y = _dense(self, x, compact=True) if compact else _dense(self, x)
        if verify:
            ref = net._numpy_forward_standardized(x)
            if y.shape != ref.shape or y.dtype != ref.dtype or y.tobytes() != ref.tobytes():
                raise ArithmeticError('v3 dense logits differ from reference')
        return y

    local._numpy_forward_standardized = MethodType(forward, local)
    return local


def _project(net, x, key, sep='.'):
    # Each output is fresh, so the bias and residual can be added in place.
    result = x.reshape(-1, x.shape[-1]) @ net.wt[key + sep + 'weight']
    result += net.w[key + sep + 'bias']
    return result.reshape(*x.shape[:2], result.shape[-1])


def _dense(net, x, *, compact=False, softmax=None):
    h = np.concatenate([net._lin(x[:, net.tidx], 'tile'), net._lin(x[:, net.pidx], 'player'),
                        net._lin(x[:, net.gidx], 'glob')[:, None]], axis=1)
    h += net.embed
    last = _encode(net, h, compact=compact, softmax=softmax)
    return net._lin(net._ln(last, 'norm'), 'head')[:, 0]


def _shared(net, x):
    # Only the tile tokens are candidates for sharing. Compare the actual
    # standardized bits, including signed zero, for every row in this call.
    tiles = x[:, net.tidx]
    bits = tiles.view(np.uint64)
    if not np.all(bits[1:] == bits[:1]):
        return _dense(net, x, compact=True)
    n, k = len(x), tiles.shape[1]
    fixed = net._lin(tiles[:1], 'tile') + net.embed[:k]
    varying = np.concatenate([net._lin(x[:, net.pidx], 'player'),
                              net._lin(x[:, net.gidx], 'glob')[:, None]], axis=1)
    varying += net.embed[k:]
    # Pack before attention. Afterwards every row has different context.
    packed = np.concatenate([fixed, varying.reshape(1, -1, D)], axis=1)
    norm = net._ln(packed, 'encoder.layers.0.norm1')
    qkv = _project(net, norm, 'encoder.layers.0.self_attn.in_proj', '_')
    expanded = np.empty((n, k + varying.shape[1], qkv.shape[-1]), dtype=qkv.dtype)
    expanded[:, :k] = qkv[:, :k]
    expanded[:, k:] = qkv[:, k:].reshape(n, varying.shape[1], -1)
    h = np.concatenate([np.broadcast_to(fixed, (n, k, D)), varying], axis=1)
    last = _encode(net, h, compact=True, first=expanded)
    return net._lin(net._ln(last, 'norm'), 'head')[:, 0]


def _encode(net, h, *, compact=False, first=None, softmax=None):
    n, tokens, _ = h.shape
    for i in range(LAYERS):
        p = f'encoder.layers.{i}'
        width = 8 if i == LAYERS - 1 else tokens
        if i == 0 and first is not None:
            qkv = first
        else:
            norm = net._ln(h, p + '.norm1')
            qkv = _project(net, norm, p + '.self_attn.in_proj', '_')
        q, k, v = qkv.reshape(n, tokens, 3, HEADS, D // HEADS).transpose(2, 0, 3, 1, 4)
        s = q[:, :, -width:] @ k.swapaxes(-1, -2)
        if softmax is None:
            s /= net._sqrt_hd
            s -= s.max(-1, keepdims=True)
            np.exp(s, out=s)
            s /= s.sum(-1, keepdims=True)
        else:
            softmax(s, net._sqrt_hd)
        a = (s @ v).transpose(0, 2, 1, 3).reshape(n, width, D)
        if compact and i == LAYERS - 1 and n > 1:
            # The head sees only this token. Group global rows across the
            # original batch to stay on GEMM. A singleton would use GEMV.
            a = a[:, -1:]
            width = 1
        h = h[:, -width:] + _project(net, a, p + '.self_attn.out_proj')
        f = _project(net, net._ln(h, p + '.norm2'), p + '.linear1')
        np.maximum(f, net._zero, out=f)
        h += _project(net, f, p + '.linear2')
    return h[:, -1]


def dense_setup(net, *, verify=True):
    """Offline P1 only. Bound scratch space while keeping the full batch for the head."""
    return _setup(net, verify)


def _setup(net, verify, bind=None):
    if (type(net) is not TilesValueNet or net.dtype_name != 'float64'
            or net._native_engine is not None
            or any(k in vars(net) for k in ('logits', '_numpy_forward_standardized', '_lin', '_ln', '_attention'))):
        raise ValueError('expected a pristine float64 NumPy placement net')
    local = copy(net)

    encode = bind(local) if bind else lambda h: _encode(local, h)

    def forward(self, x):
        last = np.empty((len(x), D), dtype=np.float64)
        # Project global features together. A one-row tail can select GEMV
        # instead of GEMM and change the low bits of the final score.
        tile, player, glob = tokenize(np, x, self.tidx)
        global_h = self._lin(glob, 'glob')
        for start in range(0, len(x), 64):
            block = slice(start, start + 64)
            h = np.concatenate([self._lin(tile[block], 'tile'), self._lin(player[block], 'player'),
                                global_h[block, None]], axis=1)
            h += self.embed
            last[block] = encode(h)
        y = self._lin(self._ln(last, 'norm'), 'head')[:, 0]
        if verify:
            ref = net._numpy_forward_standardized(x)
            if y.shape != ref.shape or y.dtype != ref.dtype or y.tobytes() != ref.tobytes():
                raise ArithmeticError('placement dense logits differ from reference')
        return y

    local._numpy_forward_standardized = MethodType(forward, local)
    return local
