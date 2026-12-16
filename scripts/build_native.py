"""Build the optional native backend from the authoritative Python rules."""
import hashlib
import json
import os
import platform
import sys
import tempfile
from pathlib import Path

import Cython
from Cython.Build import cythonize
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)


TILES_ONLY = '--tiles-only' in sys.argv
if TILES_ONLY:
    sys.argv.remove('--tiles-only')


class NativeBuild(build_ext):
    def run(self):
        if not self.inplace:
            raise RuntimeError('use build_ext --inplace for the optional local backend')
        root = ROOT / 'src/catan_ai'
        manifest_path = root / '_native_manifest.json'
        manifest = json.loads(manifest_path.read_text()) if TILES_ONLY else {}
        super().run()

        def identity(module, source, prefix='', base=root):
            binary = Path(self.get_ext_fullpath(module)).resolve()
            return {
                f'{prefix}source_sha256': hashlib.sha256((base / source).read_bytes()).hexdigest(),
                f'{prefix}binary': binary.name,
                f'{prefix}binary_sha256': hashlib.sha256(binary.read_bytes()).hexdigest(),
            }

        if not TILES_ONLY:
            manifest.update(identity('catan_ai._engine_cy', '_engine_py.py'))
            manifest.update(identity('catan_ai._scoring_cy', 'scoring.py', 'scoring_'))
            manifest.update(cython=Cython.__version__, python=sys.version, host=platform.node(),
                            directives={'language_level': 3, 'annotation_typing': False, 'binding': True})
        manifest.update(identity('catan_ai._tiles_accel', '_tiles_accel.c', 'tiles_'))
        # Encoder-v3 kernel: its source stays outside the source-pinned package (scripts/_tiles_accel_v3.c).
        manifest.update(identity('catan_ai._tiles_accel_v3', '_tiles_accel_v3.c', 'tiles_v3_', ROOT / 'scripts'))
        with tempfile.NamedTemporaryFile('w', dir=root, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(manifest, handle, indent=2)
            handle.write('\n')
        try:
            temporary.replace(manifest_path)
        finally:
            temporary.unlink(missing_ok=True)


extensions = [] if TILES_ONLY else cythonize(
    [Extension('catan_ai._engine_cy', ['src/catan_ai/_engine_py.py']),
     Extension('catan_ai._scoring_cy', ['src/catan_ai/scoring.py'])],
    build_dir='build/cython',
    compiler_directives={'language_level': 3, 'annotation_typing': False, 'binding': True},
)
extensions.append(Extension(
    'catan_ai._tiles_accel',
    ['src/catan_ai/_tiles_accel.c'],
    extra_compile_args=['-O3'],
    extra_link_args=['-framework', 'Accelerate'] if sys.platform == 'darwin' else [],
))
extensions.append(Extension(
    'catan_ai._tiles_accel_v3',
    ['scripts/_tiles_accel_v3.c'],
    extra_compile_args=['-O3'],
    extra_link_args=['-framework', 'Accelerate'] if sys.platform == 'darwin' else [],
))


setup(
    name='catan-ai-native', packages=['catan_ai'], package_dir={'': 'src'},
    ext_modules=extensions,
    cmdclass={'build_ext': NativeBuild},
)
