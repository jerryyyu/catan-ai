"""Offline GoodSettler kernel probe. No arena registration or qualification."""
import hashlib
import importlib.util
from pathlib import Path
import subprocess
import tempfile

SOURCE = '1aa679051fced52b59e7b12f898f4224fca43d9b57acc29b896fc991a691b5a8'
VARIANT = '4197816afd332d58fb81861c5ccacee1c235a56216eb1725d19aa0cb3c458a0a'


def patched_source(original: bytes) -> bytes:
    """Only patch the pinned source, in a private directory."""
    if hashlib.sha256(original).hexdigest() != SOURCE:
        raise ValueError('unexpected GoodSettler source')
    with tempfile.TemporaryDirectory() as root:
        src = Path(root) / 'kernel.cpp'
        src.write_bytes(original)
        subprocess.run(['/usr/bin/patch', '-s', str(src)], cwd=root, check=True,
                       input=Path(__file__).with_suffix('.diff').read_bytes())
        result = src.read_bytes()
        if hashlib.sha256(result).hexdigest() != VARIANT:
            raise ValueError('unexpected GoodSettler variant')
        return result


def probe_runtime():
    """Build once per benchmark process. The qualified module and its cached runtime stay untouched."""
    from tools.openhex import goodsettler_accel as gs

    spec = importlib.util.spec_from_file_location('tools.openhex._gs_strided_probe', gs.__file__)
    private = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(private)
    with tempfile.TemporaryDirectory() as root:
        private.CPP_SOURCE = Path(root) / 'kernel.cpp'
        private.CPP_SOURCE.write_bytes(patched_source(gs.CPP_SOURCE.read_bytes()))
        rt = private.AccelRuntime(build_dir=Path(root) / 'build')
        if not rt.identity['accelerate'] or rt.identity['accel_source_sha256'] != VARIANT:
            raise RuntimeError('expected strided Accelerate kernel')
        return rt
