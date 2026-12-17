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
    local = copy(net)

    def forward(self, x):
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


def _dense(net, x, *, compact=False):
    h = np.concatenate([net._lin(x[:, net.tidx], 'tile'), net._lin(x[:, net.pidx], 'player'),
                        net._lin(x[:, net.gidx], 'glob')[:, None]], axis=1)
    h += net.embed
    last = _encode(net, h, compact=compact)
    return net._lin(net._ln(last, 'norm'), 'head')[:, 0]


def _encode(net, h, *, compact=False):
    n, tokens, _ = h.shape
    for i in range(LAYERS):
        p = f'encoder.layers.{i}'
        width = 8 if i == LAYERS - 1 else tokens
        norm = net._ln(h, p + '.norm1')
        qkv = _project(net, norm, p + '.self_attn.in_proj', '_')
        q, k, v = qkv.reshape(n, tokens, 3, HEADS, D // HEADS).transpose(2, 0, 3, 1, 4)
        s = q[:, :, -width:] @ k.swapaxes(-1, -2)
        s /= net._sqrt_hd
        s -= s.max(-1, keepdims=True)
        np.exp(s, out=s)
        s /= s.sum(-1, keepdims=True)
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


def dense_setup(net, *, verify=True, compact=False):
    """Offline P1 only. Bound scratch space while keeping the full batch for the head."""
    if (type(net) is not TilesValueNet or net.dtype_name != 'float64'
            or net._native_engine is not None
            or any(k in vars(net) for k in ('logits', '_numpy_forward_standardized', '_lin', '_ln', '_attention'))):
        raise ValueError('expected a pristine float64 NumPy placement net')
    local = copy(net)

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
            last[block] = _encode(self, h, compact=True) if compact else _encode(self, h)
        y = self._lin(self._ln(last, 'norm'), 'head')[:, 0]
        if verify:
            ref = net._numpy_forward_standardized(x)
            if y.shape != ref.shape or y.dtype != ref.dtype or y.tobytes() != ref.tobytes():
                raise ArithmeticError('placement dense logits differ from reference')
        return y

    local._numpy_forward_standardized = MethodType(forward, local)
    return local
