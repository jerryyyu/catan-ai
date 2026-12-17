"""Opt-in offline R19 float64 probe. Never installed by a serving factory.

Assign query_block(bot.net.inner) back to that seat's V3ServingNet.inner before
use. Keep bind/seat_rows and all planner calls intact. Qualify exact logits on
the target NumPy/BLAS build before timing. Different shapes can change rounding.
"""
from copy import copy
from types import MethodType

import numpy as np

from catan_ai.tiles_value import D, HEADS, LAYERS
from scripts.value_swap_seat import _v3


def query_block(net):
    """Return an independent dispatch object sharing the read-only model arrays."""
    if (type(net) is not _v3().TilesValueNetV3 or net.dtype_name != 'float64'
            or net._native_engine is not None or '_numpy_forward_standardized' in vars(net)):
        raise ValueError('expected an unmodified float64 NumPy v3 value network')
    result = copy(net)
    result._numpy_forward_standardized = MethodType(_forward, result)
    return result


def _last_attention(net, h, p):
    # The readout uses only the global token. Keep the aligned final group
    # of eight queries for BLAS parity, attending to ALL 24 keys and values.
    n, tokens, _ = h.shape
    hd = D // HEADS
    qkv = h @ net.wt[f'{p}.in_proj_weight'] + net.w[f'{p}.in_proj_bias']
    q, k, v = (qkv[..., i * D:(i + 1) * D].reshape(n, tokens, HEADS, hd).transpose(0, 2, 1, 3)
               for i in range(3))
    s = q[:, :, -8:] @ k.transpose(0, 1, 3, 2) / net._sqrt_hd
    s = np.exp(s - s.max(-1, keepdims=True))
    a = (s / s.sum(-1, keepdims=True)) @ v
    return net._lin(a.transpose(0, 2, 1, 3).reshape(n, 8, D), f'{p}.out_proj')


def _forward(self, x):
    h = np.concatenate([self._lin(x[:, self.tidx], 'tile'), self._lin(x[:, self.pidx], 'player'),
                        self._lin(x[:, self.gidx], 'glob')[:, None]], 1) + self.embed
    for i in range(LAYERS):
        p = f'encoder.layers.{i}'
        norm = self._ln(h, f'{p}.norm1')
        if i == LAYERS - 1:
            h = h[:, -8:] + _last_attention(self, norm, f'{p}.self_attn')
        else:
            h = h + self._attention(norm, f'{p}.self_attn')
        f = np.maximum(self._lin(self._ln(h, f'{p}.norm2'), f'{p}.linear1'), self._zero)
        h = h + self._lin(f, f'{p}.linear2')
    return self._lin(self._ln(h[:, -1], 'norm'), 'head')[:, 0]
