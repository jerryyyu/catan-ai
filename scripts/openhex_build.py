"""Fetch the OpenHex reference engine at a pinned commit (never vendored into this repo).

``python scripts/openhex_build.py`` clones https://github.com/bovard/open-hex (Apache-2.0) into
``runs/external/openhex`` (gitignored) and checks out ``OPENHEX_COMMIT``. ``verify()`` fails closed
unless the checkout is exactly that commit with no tracked or untracked changes under
``firebase/functions``. The bridge (``tools/openhex``) imports ``openhex`` from
``runs/external/openhex/firebase/functions`` through ``tools.openhex.reference``.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKOUT = ROOT / 'runs' / 'external' / 'openhex'
REPO = 'https://github.com/bovard/open-hex.git'
OPENHEX_COMMIT = '77febb9ff7c16335ec4e2d79009129a834ca400d'


class BuildIdentityError(RuntimeError):
    pass


def _git(*args: str, cwd: Path = CHECKOUT) -> str:
    return subprocess.run(['git', *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def fetch() -> None:
    if not (CHECKOUT / '.git').exists():
        CHECKOUT.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'clone', '--quiet', '--no-checkout', REPO, str(CHECKOUT)], check=True)
    try:
        _git('cat-file', '-e', OPENHEX_COMMIT + '^{commit}')
    except subprocess.CalledProcessError:
        _git('fetch', '--quiet', 'origin', OPENHEX_COMMIT)
    _git('checkout', '--quiet', '--detach', OPENHEX_COMMIT)


def verify() -> dict:
    if not (CHECKOUT / '.git').exists():
        raise BuildIdentityError(f'{CHECKOUT} is missing; run scripts/openhex_build.py')
    head = _git('rev-parse', 'HEAD')
    if head != OPENHEX_COMMIT:
        raise BuildIdentityError(f'open-hex checkout is at {head}, pinned {OPENHEX_COMMIT}')
    dirty = _git('status', '--porcelain', '--untracked-files=all', '--', 'firebase/functions')
    dirty = [line for line in dirty.splitlines() if '__pycache__' not in line and not line.endswith('.pyc')]
    if dirty:
        raise BuildIdentityError('open-hex checkout has local changes: ' + '; '.join(dirty[:5]))
    return {'repo': REPO, 'commit': head, 'path': str(CHECKOUT.relative_to(ROOT))}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--verify-only', action='store_true', help='check the existing checkout, fetch nothing')
    args = parser.parse_args(argv)
    if not args.verify_only:
        fetch()
    print(json.dumps(verify(), indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
