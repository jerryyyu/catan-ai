"""Install a from-scratch opponent (tools/openhex/scratch_opponent.py) into this checkout from a catan-scratch checkout.

    python3 scripts/scratch_opponent_install.py NAME --from FOLDER --net NET.bin

FOLDER must be a clean checkout of the commit pinned for NAME in scratch_opponent.json. The library is compiled there, on this
host; the three files and BUILD.json go to runs/external/catan-scratch/NAME, which git ignores. Nothing is overwritten.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FLAGS = ('-O3', '-mcpu=native', '-ffast-math', '-std=c++17', '-w', '-shared', '-fPIC')


def main(argv=None):
    from tools.openhex import scratch_opponent as so
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('name')
    parser.add_argument('--from', dest='source', type=Path, required=True)
    parser.add_argument('--net', type=Path, required=True)
    args = parser.parse_args(argv)
    pins = json.loads(so.PINS.read_text())[args.name]

    def git(*a):
        return subprocess.run(['git', '-C', str(args.source), *a], check=True, capture_output=True, text=True).stdout.strip()
    if git('rev-parse', 'HEAD') != pins['commit'] or git('status', '--porcelain', '--untracked-files=no'):
        raise SystemExit(f'{args.source} is not a clean checkout of {pins["commit"]}')
    home = so.HOME / args.name
    home.mkdir(parents=True)   # refuses an existing install
    library = home / 'libagent.dylib'
    subprocess.run(['clang++', *FLAGS, str(args.source / 'src/capi_agent.cpp'), '-framework', 'Accelerate', '-o', str(library)], check=True)
    shutil.copyfile(args.source / 'arena/scratch_seat.py', home / 'scratch_seat.py')
    shutil.copyfile(args.net, home / 'net.bin')
    (home / 'BUILD.json').write_text(json.dumps({
        'commit': pins['commit'], 'library_sha256': hashlib.sha256(library.read_bytes()).hexdigest(), 'flags': FLAGS,
        'compiler': subprocess.run(['clang++', '--version'], capture_output=True, text=True).stdout.splitlines()[0]}, indent=1) + '\n')
    print(json.dumps(so.identity(args.name), indent=1))


if __name__ == '__main__':
    main()
