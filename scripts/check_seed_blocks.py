"""Seed intervals declared by experiments/*.json, on every remote branch or in one tree, and their overlaps.

    check_seed_blocks.py LO HI --self value-data-t11.json            # every remote branch (git fetch first)
    check_seed_blocks.py LO HI --tree . --self value-data-t11.json   # this working tree only (the test)

Codex HOLD @11c0780 (#86): a new data or evaluation block must be checked against reserved and completed
ranges on all open experiment branches, not only main. Recognised fields: ``seeds`` [start, count], ``split``
{name: [start, count]}, panels' ``seed`` with ``seeds_per_panel``, ``seed``/``base_seed`` with ``games``, and
``fresh_seeds``. Exits 1 when anything other than the ``--self`` configs overlaps [LO, HI]. A re-encode of an
existing root's games (``source_declaration``, e.g. experiments/setup-t13.json) plays no game: its intervals are
attributed to that source declaration.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

MIN_SEED = 1_000_000


def _sh(*args):
    return subprocess.run(args, capture_output=True, text=True).stdout


def declared(config, out, source):
    """Append (first, last, source) for every seed interval ``config`` declares."""
    if isinstance(config, dict):
        count = config.get('seeds_per_panel') or config.get('games')
        for key, value in config.items():
            if key in ('seed', 'base_seed') and isinstance(value, int) and value >= MIN_SEED and isinstance(count, int):
                out.append((value, value + count - 1, source))
            if key == 'seeds' and isinstance(value, list) and len(value) == 2 \
                    and all(isinstance(x, int) for x in value) and value[0] >= MIN_SEED:
                out.append((value[0], value[0] + value[1] - 1, source))
            if key == 'split' and isinstance(value, dict):
                for block in value.values():
                    if isinstance(block, list) and len(block) == 2 and isinstance(block[0], int) and block[0] >= MIN_SEED:
                        out.append((block[0], block[0] + block[1] - 1, source))
            if key == 'fresh_seeds' and isinstance(value, list):
                out.extend((s, s + (count or 1000) - 1, source) for s in value if isinstance(s, int) and s >= MIN_SEED)
            declared(value, out, source)
        panels, per_panel = config.get('panels'), config.get('seeds_per_panel')
        if isinstance(panels, list) and isinstance(per_panel, int):
            out.extend((p['seed'], p['seed'] + per_panel - 1, source) for p in panels
                       if isinstance(p, dict) and isinstance(p.get('seed'), int))
    elif isinstance(config, list):
        for item in config:
            declared(item, out, source)
    return out


def _owner(config, name):
    """The declaration that owns ``config``'s seeds: its ``source_declaration`` for a re-encode, else itself."""
    src = config.get('source_declaration') if isinstance(config, dict) else None
    return src if isinstance(src, str) else name


def intervals(tree=None):
    out = []
    if tree:
        for path in sorted(Path(tree, 'experiments').glob('*.json')):
            try:
                config = json.loads(path.read_text())
                declared(config, out, _owner(config, path.name))
            except ValueError:
                continue
        return sorted(set(out))
    for branch in (b.strip() for b in _sh('git', 'branch', '-r').splitlines() if 'HEAD' not in b):
        for name in _sh('git', 'ls-tree', '-r', '--name-only', branch, 'experiments').split():
            if not name.endswith('.json'):
                continue
            try:
                config = json.loads(_sh('git', 'show', f'{branch}:{name}'))
                declared(config, out, _owner(config, name.rsplit('/', 1)[-1]))
            except ValueError:
                continue
    return sorted(set(out))


def overlaps(lo, hi, tree=None, own=()):
    """(all declared intervals, the ones overlapping [lo, hi] that are not declared by ``own`` configs)."""
    seen = intervals(tree)
    return seen, [(a, z, f) for a, z, f in seen if a <= hi and z >= lo and f not in set(own)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('lo', type=int)
    ap.add_argument('hi', type=int)
    ap.add_argument('--tree', default=None, help='scan this working tree instead of every remote branch')
    ap.add_argument('--self', dest='own', action='append', default=[], help='config name(s) allowed to overlap')
    args = ap.parse_args(argv)
    seen, hits = overlaps(args.lo, args.hi, args.tree, args.own)
    print(f'{len(seen)} declared intervals; {len(hits)} overlap [{args.lo}, {args.hi}] (excluding {args.own})')
    for hit in hits[:30]:
        print(' ', hit)
    return 1 if hits else 0


if __name__ == '__main__':
    sys.exit(main())
