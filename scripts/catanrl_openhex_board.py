"""Apply the OpenHex road endpoint rule in a local pinned cppanatron checkout."""

import argparse
import hashlib
from pathlib import Path
import subprocess

CPPANATRON = 'ec0792b470b0d42f46dac140bf46cc4b93a44445'
CORRECTED_BOARD_SHA = 'b341dcbf4b1bd6b4c7581098a1679a0bb047cb437447d88510033c25c982f2c7'


def correct(checkout: Path) -> None:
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
    original = b"""            if (!is_friendly_road(edge, color) ||
                is_enemy_node(neighbor, color) || used.contains(edge)) {
                continue;
            }
            used.insert(edge);
"""
    corrected = b"""            if (!is_friendly_road(edge, color) || used.contains(edge)) {
                continue;
            }
            if (is_enemy_node(neighbor, color)) {
                // The terminating road counts, but the settlement blocks continuation.
                best = std::max(best, length + 1);
                continue;
            }
            used.insert(edge);
"""
    if source.count(original) != 1:
        raise SystemExit('the release road traversal did not match')
    output = source.replace(original, corrected)
    if hashlib.sha256(output).hexdigest() != CORRECTED_BOARD_SHA:
        raise SystemExit('corrected board does not have the declared hash')
    board.write_bytes(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkout', type=Path)
    correct(parser.parse_args().checkout)


if __name__ == '__main__':
    main()
