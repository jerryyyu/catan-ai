"""Private offline #480 replay probe for Apple Silicon. Never install on a live seat.

Call build_trace(worker, policy, example) in an isolated single-threaded replay
process. The trace returns the original three outputs. Compare every output
against policy.forward on the intended fixture before timing. Do not serialize
the trace or treat the alternative implementation as a qualified opponent.
"""
import ctypes
import hashlib
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile
import threading
from unittest.mock import patch
import warnings

TORCH_CPU = '11aca439aed0f02acf03a041fb42c4494cdb8bda402605271edb3ad2f203a9ec'
WORKER = 'd1b1c443e3ab247d15a3e7b826ad2b1f7e64aaf310519944f1096b1e3a71fd9f'


def _sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def _operator(fn, shape):
    import torch

    fn.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
    fn.restype = None

    def run(x):
        if (x.device.type != 'cpu' or x.dtype != torch.float32 or x.layout != torch.strided
                or tuple(x.shape) != shape or not x.is_contiguous() or x.is_neg() or x.requires_grad):
            raise ValueError('expected dense batch-one CPU float32 inference input')
        y = torch.empty_like(x)
        fn(x.data_ptr(), y.data_ptr())
        return y

    return run


@lru_cache(maxsize=1)
def _register():
    import torch

    lib = Path(torch.__file__).resolve().parent / 'lib'
    if torch.__version__ != '2.5.1' or _sha(lib / 'libtorch_cpu.dylib') != TORCH_CPU:
        raise RuntimeError('unqualified torch build')
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp) / 'gs.dylib'
        subprocess.run(['clang', '-O3', '-ffp-contract=off', '-dynamiclib', Path(__file__).with_suffix('.c'),
                        '-L' + str(lib), '-ltorch_cpu', '-Wl,-rpath,' + str(lib), '-o', so], check=True)
        native = ctypes.CDLL(str(so))
        digest = _sha(so)
    registry = torch.library.Library('vpto_gs', 'DEF')
    for name, shape in [('softmax', (1, 6, 78, 78)), ('gelu', (1, 78, 768))]:
        registry.define(f'{name}(Tensor x) -> Tensor')
        registry.impl(name, _operator(getattr(native, 'gs_' + name), shape), 'CPU')
    return registry, digest


def _softmax(x, dim):
    import torch

    if dim != -1:
        raise ValueError('expected last-axis attention')
    return torch.ops.vpto_gs.softmax(x)


def _gelu(x, approximate='none'):
    import torch

    if approximate != 'none':
        raise ValueError('unexpected activation')
    return torch.ops.vpto_gs.gelu(x)


def build_trace(worker, policy, example):
    """Return a separate trace and binary digest. Patches exist only during tracing."""
    import torch

    if (threading.current_thread() is not threading.main_thread() or threading.active_count() != 1
            or torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1):
        raise RuntimeError('requires a dedicated single-thread replay process')
    if not policy.traced or not policy.board_attention or _sha(worker.__file__) != WORKER:
        raise ValueError('expected pinned #480 traced board attention')
    _, digest = _register()
    with torch.inference_mode(), warnings.catch_warnings():
        warnings.simplefilter('ignore', torch.jit.TracerWarning)
        with patch.object(torch, 'softmax', _softmax), patch.object(torch.nn.functional, 'gelu', _gelu), worker._BoardAttention() as mode:
            trace = torch.jit.trace(policy.net, example, check_trace=False)
        trace = torch.jit.freeze(trace, optimize_numerics=False)
        if mode.calls != 4 or any(str(trace.graph).count('vpto_gs::' + op) != 4 for op in ('softmax', 'gelu')):
            raise RuntimeError('unexpected trace')
        for ref, got in zip(policy.forward(*example), trace(*example), strict=True):
            if not torch.isfinite(ref).all() or ref.numpy().tobytes() != got.numpy().tobytes():
                raise RuntimeError('trace parity failed')
    return trace, digest
