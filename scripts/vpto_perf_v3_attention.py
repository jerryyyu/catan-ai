"""Opt-in offline R19 probe. Keep the checkpoint kernel and cached nets untouched."""
import copy
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sysconfig
import tempfile
from functools import lru_cache
from types import MethodType

SOURCE = '78a81f75db4d4f5e35d03ca2bbe9816e52c7a5fbce29defb1e4c93624cdfe510'
VARIANT = '46e9ff7f7bd1a14acb65bc7140f891264c4bfe15f0cf3d8247bf7af619b447f9'


@lru_cache(maxsize=2)
def kernel(project=False):
    here = Path(__file__)
    original = here.with_name('_tiles_accel_v3.c').read_bytes()
    if hashlib.sha256(original).hexdigest() != SOURCE:
        raise ValueError('unqualified v3 kernel')
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / 'attention.c'
        src.write_bytes(original)
        subprocess.run(['/usr/bin/patch', '-s', str(src)], cwd=tmp, check=True,
                       input=here.with_suffix('.diff').read_bytes())
        if hashlib.sha256(src.read_bytes()).hexdigest() != VARIANT:
            raise ValueError('unexpected attention source')
        if project:
            from scripts.vpto_perf_v3_project import specialize
            src.write_bytes(specialize(src.read_bytes()))
        so = src.with_suffix('.so')
        subprocess.run(['clang', '-O3', '-DNDEBUG', '-bundle', '-undefined', 'dynamic_lookup',
                        '-I' + sysconfig.get_path('include'), str(src), '-framework', 'Accelerate',
                        '-o', str(so)], check=True)
        name = '_vpto_v3_project' if project else '_vpto_v3_attention'
        spec = importlib.util.spec_from_file_location(name, so)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not mod.HAS_ACCELERATE or Path(mod.__file__).resolve() != so.resolve():
            raise RuntimeError('expected private Accelerate kernel')
        mod.binary_sha256 = hashlib.sha256(so.read_bytes()).hexdigest()
        return mod


def attention_copy(inner, *, verify=False, project=False):
    """Pass the inner v3 net after control attestation. Use verify on warmup only."""
    if (os.getenv('CATAN_TILES_ACCEL') != '1' or inner.dtype_name != 'float32'
            or inner._native_engine is None or not inner._native_mod.HAS_ACCELERATE
            or inner._native_mod.__name__.split('.')[-1] != '_tiles_accel_v3'):
        raise ValueError('expected active float32 v3 Accelerate control')
    mod = kernel(project)
    net = copy.copy(inner)
    net._build_native_engine(mod)
    if (net._native_mod is not mod or net._native_engine is None
            or mod.layout(net._native_engine) != inner._native_mod.layout(inner._native_engine)):
        raise RuntimeError('wrong native layout')
    net.attention_calls = 0

    def forward(self, rows, standardize):
        x = self.np.ascontiguousarray(rows, dtype=self.dtype)
        y = self.np.empty(len(x), dtype=self.dtype)
        for i in range(0, len(x), 128):
            mod.forward_attention_f32(self._native_engine, x[i:i+128], y[i:i+128], standardize)
            self.attention_calls += 1
        if verify and y.tobytes() != inner._native_forward(x, standardize).tobytes():
            raise RuntimeError('v3 attention parity failed')
        return y

    net._native_forward = MethodType(forward, net)
    return net


def install_attention(bot, *, verify=False, project=False):
    """Only on a fresh private planner. bind_planner's choose closes over bot.net."""
    bot.net.inner = attention_copy(bot.net.inner, verify=verify, project=project)
