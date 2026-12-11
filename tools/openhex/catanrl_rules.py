"""Build the OpenHex rules comparator from the exact local CatanRL release.

A SHA-bound local edit artifact supplies the line ranges for the pinned
source files. The edits, upstream tree, overlay and native binary stay under
the ignored runs directory.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess

from .catanrl import CPPANATRON, ROOT, V2_ROOT, verify
from .catanrl_rules_pin import RULE_SOURCES


EDITS_SHA = '6cd83ff57e8f797c22c7dcee88ac4f35f9a27f78755f61ec7887f3e955ee372d'


def load_edits(path: Path) -> dict:
    data = path.read_bytes()
    if sha256(data).hexdigest() != EDITS_SHA:
        raise ValueError('local compatibility edit artifact differs from the pinned diagnostic')
    edits = json.loads(data)
    if set(edits) != RULE_SOURCES.keys():
        raise ValueError('unexpected compatibility edit file inventory')
    return edits


def corrected_source(path: str, original: bytes, edits: dict) -> bytes:
    upstream, corrected = RULE_SOURCES[path]
    if sha256(original).hexdigest() != upstream:
        raise ValueError(f'{path}: unexpected upstream source')
    lines = original.decode().splitlines(keepends=True)
    for start, stop, replacement in reversed(edits[path]):
        lines[start:stop] = [replacement]
    result = ''.join(lines).encode()
    if sha256(result).hexdigest() != corrected:
        raise ValueError(f'{path}: unexpected corrected source')
    return result


def prepare(stock: Path, target: Path, edits: dict) -> None:
    from .catanrl import COMPAT_ROOT

    pins = verify(stock)
    if CPPANATRON not in pins['submodule_commits']:
        raise ValueError('unexpected cppanatron release')
    if target.exists():
        raise FileExistsError(f'choose a new build directory: {target}')
    cpp = stock / 'engine/cppanatron'
    overlay = target / 'upstream/catanrl'
    out = {}
    for path in RULE_SOURCES:
        original = (cpp / path.removeprefix('cppanatron/')) if path.startswith('cppanatron/') else (
            stock / 'src' / path.removeprefix('upstream/'))
        out[path] = corrected_source(path, original.read_bytes(), edits)

    target.mkdir(parents=True)
    subprocess.run(['git', '-C', str(cpp), 'worktree', 'add', '--detach',
                    str(target / 'cppanatron'), CPPANATRON], check=True)
    shutil.copytree(stock / 'src/catanrl', overlay, ignore=shutil.ignore_patterns('__pycache__'))
    for path, data in out.items():
        (target / path).write_bytes(data)
    subprocess.run(['uv', 'pip', 'install', '--python', str(COMPAT_ROOT / '.venv/bin/python'),
                    '--target', str(target / 'native'), '--no-deps', str(target / 'cppanatron')], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', type=Path, default=V2_ROOT)
    parser.add_argument('--local-edits', type=Path, required=True)
    args = parser.parse_args()
    prepare(ROOT / 'runs/external/catanrl', args.target.resolve(), load_edits(args.local_edits))


if __name__ == '__main__':
    main()
