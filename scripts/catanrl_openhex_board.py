"""Apply the OpenHex road endpoint rule in a local pinned cppanatron checkout."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

CPPANATRON = 'ec0792b470b0d42f46dac140bf46cc4b93a44445'
ORIGINAL_BOARD_SHA = 'f61a4087b756933f4307ef4ad7e9ddf754672faf7bbe626cc37acf8386310a46'
LOCAL_EDITS_SHA = '817fd35665a9e133ca58010769aa305a0ffe5e5bc8635103a355ecccf992449d'
CORRECTED_BOARD_SHA = 'b341dcbf4b1bd6b4c7581098a1679a0bb047cb437447d88510033c25c982f2c7'


def correct(checkout: Path, local_edits: Path) -> None:
    def git(*args):
        return subprocess.check_output(['git', '-C', str(checkout), *args], text=True).strip()

    if git('rev-parse', 'HEAD') != CPPANATRON:
        raise SystemExit('cppanatron HEAD does not match the declared release')
    board = checkout / 'src/board.cpp'
    source = board.read_bytes()
    if hashlib.sha256(source).hexdigest() == CORRECTED_BOARD_SHA:
        return
    if git('status', '--porcelain', '--untracked-files=no'):
        raise SystemExit('expected a clean isolated cppanatron checkout')
    if hashlib.sha256(source).hexdigest() != ORIGINAL_BOARD_SHA:
        raise SystemExit('unexpected pinned board source')
    raw_edits = local_edits.read_bytes()
    if hashlib.sha256(raw_edits).hexdigest() != LOCAL_EDITS_SHA:
        raise SystemExit('local v1 compatibility edits differ from the declared hash')
    lines = source.decode().splitlines(keepends=True)
    for start, stop, replacement in reversed(json.loads(raw_edits)):
        lines[start:stop] = [replacement]
    output = ''.join(lines).encode()
    if hashlib.sha256(output).hexdigest() != CORRECTED_BOARD_SHA:
        raise SystemExit('corrected board does not have the declared hash')
    board.write_bytes(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkout', type=Path)
    parser.add_argument('--local-edits', type=Path, required=True)
    args = parser.parse_args()
    correct(args.checkout, args.local_edits)


if __name__ == '__main__':
    main()
