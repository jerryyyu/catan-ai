"""Offline fixed-width GoodSettler transformer probe, inside the pinned worker venv.

The caller owns independent (observation, incoming GRU state) pairs in seat order.
No scheduling, masking, or GRU advancement across requests happens here. Keep the
source policy immutable and qualify actual workloads with verify=True first.
"""
import copy
import warnings
from unittest.mock import patch

import torch


class _Attention(torch.overrides.TorchFunctionMode):
    """Match the single-board CPU trace with one shared finite relative bias."""

    def __init__(self, width):
        super().__init__()
        self.width = width
        self.calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is not torch.nn.functional.scaled_dot_product_attention:
            return func(*args, **(kwargs or {}))
        if len(args) != 3 or set(kwargs or {}) != {'attn_mask'}:
            raise RuntimeError('unexpected attention signature')
        q, k, v = args
        bias = kwargs['attn_mask']
        if (any(tuple(t.shape) != (self.width, 6, 78, 32) for t in args)
                or tuple(bias.shape) != (1, 6, 78, 78)
                or any(t.dtype != torch.float32 or t.device.type != 'cpu' for t in (*args, bias))
                or not torch.isfinite(bias).all()):
            raise RuntimeError('unexpected attention inputs')
        self.calls += 1
        scale = 32 ** -0.25
        scores = (q * scale) @ (k.transpose(-2, -1) * scale)
        return torch.softmax(scores.add_(bias.contiguous()), dim=-1) @ v


class _Trunk(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = copy.deepcopy(net)

    def forward(self, *args):
        net = self.net
        tokens = torch.cat([net.tokens(net.pack(x)) for x in args[::2]])
        encoded = net.encode(tokens)
        outputs = []
        # Only while tracing the private copy. Reuse the pinned forward from
        # readout onward, with its original singleton matrix shapes.
        def identity(x):
            return x

        with patch.object(net, 'pack', identity), patch.object(net, 'tokens', identity), \
                patch.object(net, 'encode', identity):
            for i, hidden in enumerate(args[1::2]):
                outputs.extend(net(encoded[i:i+1], hidden))
        return tuple(outputs)


class Batch:
    @torch.inference_mode()
    def __init__(self, policy, width):
        if type(width) is not int or width not in (2, 4, 8):
            raise ValueError('expected width 2, 4 or 8')
        if not (policy.traced and policy.board_attention) or policy.net.training:
            raise ValueError('requires a frozen board-attention policy')
        self.width = width
        self.reference = policy.forward
        rng = torch.Generator().manual_seed(20261217)
        probes = [(torch.rand(1, 1084, generator=rng), policy.initial()) for _ in range(width)]
        with warnings.catch_warnings(), _Attention(width) as mode:
            warnings.simplefilter('ignore', torch.jit.TracerWarning)
            graph = torch.jit.trace(_Trunk(policy.net).eval(), self._inputs(probes), check_trace=False)
        if mode.calls != 4:
            raise RuntimeError('unexpected transformer depth')
        self._graph = torch.jit.freeze(graph, optimize_numerics=False)
        for _ in range(3):
            outputs = self(probes, verify=True)
            probes = [(torch.rand(1, 1084, generator=rng), h) for _, _, h in outputs]

    def _inputs(self, pairs):
        if len(pairs) != self.width or torch.get_num_threads() != 1:
            raise ValueError('requires full batch and one CPU thread')
        args = []
        for x, h in pairs:
            for t, n in ((x, 1084), (h, 256)):
                if (t.shape != (1, n) or t.device.type != 'cpu'
                        or t.dtype != torch.float32 or not t.is_contiguous()):
                    raise ValueError('invalid GoodSettler input')
                args.append(t)
        return tuple(args)

    @torch.inference_mode()
    def __call__(self, pairs, *, verify=True):
        args = self._inputs(pairs)
        flat = self._graph(*args)
        result = []
        for i in range(self.width):
            group = flat[3*i:3*i+3]
            if verify:
                expected = self.reference(*args[2*i:2*i+2])
                for a, b in zip(group, expected, strict=True):
                    if (a.shape != b.shape or a.dtype != b.dtype or not torch.isfinite(a).all()
                            or a.numpy().tobytes() != b.numpy().tobytes()):
                        raise RuntimeError('batch output differs from singleton')
            result.append(group)
        return result
