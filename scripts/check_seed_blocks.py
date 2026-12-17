"""Seed intervals declared by experiments/*.json, on every remote branch or in one tree, and their overlaps.

    check_seed_blocks.py LO HI --self value-data-t11.json            # every remote branch (git fetch first)
    check_seed_blocks.py LO HI --tree . --self value-data-t11.json   # this working tree only (the test)

Codex HOLD @11c0780 (#86): a new data or evaluation block must be checked against reserved and completed
ranges on all open experiment branches, not only main. Recognised fields: ``seeds`` [start, count], ``split``
{name: [start, count]}, panels' ``seed`` with ``seeds_per_panel``, ``seed``/``base_seed`` with ``games``,
``fresh_seeds``, and ``seed_set`` (an explicit sparse list of single seeds, each reserved as [s, s]). Exits 1 when anything other than the ``--self`` configs overlaps [LO, HI].
"""
import argparse
import io
import json
from pathlib import Path
import subprocess
import sys

MIN_SEED = 1_000_000


def _git(*args, data=None):
    return subprocess.run(['git', *args], input=data, stdout=subprocess.PIPE, check=True).stdout


def _batch(objects, kind):
    """Validate Git's size-framed output, including missing objects and short reads."""
    stream = io.BytesIO(_git('cat-file', '--batch', data=b'\n'.join(objects) + b'\n'))
    for obj in objects:
        header = stream.readline().split()
        if len(header) != 3 or header[:2] != [obj, kind]:
            raise RuntimeError(f'cannot read {kind!r} {obj!r}')
        raw = stream.read(int(header[2]))
        if stream.read(1) != b'\n':
            raise RuntimeError('truncated git batch')
        yield obj, raw


def _config_names(tips):
    # Resolve all roots at the pinned commits. Older branches can lack experiments/.
    paths = [tip + b':experiments' for tip in sorted(tips)]
    lines = _git('cat-file', '--batch-check', data=b'\n'.join(paths) + b'\n').splitlines()
    pending = set()
    for path, line in zip(paths, lines, strict=True):
        if line == path + b' missing':
            # A missing commit/tree can also look like an absent path. Require
            # a successful, empty listing before excluding a historical tip.
            if _git('ls-tree', '--full-tree', path.split(b':')[0], '--', 'experiments'):
                raise RuntimeError(f'unreadable experiments tree at {path!r}')
            continue
        oid, kind, _ = line.split()
        if kind != b'tree':
            raise RuntimeError(f'expected a directory at {path!r}')
        pending.add(oid)

    names, seen = {}, set()
    while pending:
        level = sorted(pending - seen)
        if not level:
            break
        seen.update(level)
        pending.clear()
        for tree, raw in _batch(level, b'tree'):
            # Git tree entries: mode SP name NUL binary object id (SHA-1 or SHA-256).
            width = len(tree) // 2
            pos = 0
            while pos < len(raw):
                end = raw.index(b'\0', pos)
                mode, name = raw[pos:end].split(b' ', 1)
                pos = end + 1 + width
                if pos > len(raw):
                    raise RuntimeError('truncated tree entry')
                oid = raw[end + 1:pos].hex().encode()
                if mode == b'40000':
                    pending.add(oid)
                elif mode != b'160000' and name.endswith(b'.json'):
                    names.setdefault(oid, set()).add(name.decode())
    return names


def remote_configs():
    """Snapshot tips, then read each unique tree and JSON blob once, retaining every source name."""
    tips = set(_git('for-each-ref', '--format=%(objectname)', 'refs/remotes').splitlines())
    if not tips:
        raise RuntimeError('no remote tips available for seed checks')
    names = _config_names(tips)
    if not names:
        return
    for oid, raw in _batch(sorted(names), b'blob'):
        try:
            config = json.loads(raw)
        except ValueError:
            continue
        for source in sorted(names[oid]):
            yield config, source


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
            if key == 'seed_set' and isinstance(value, list):
                out.extend((s, s, source) for s in value
                           if isinstance(s, int) and not isinstance(s, bool) and s >= MIN_SEED)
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


def _configs(tree=None):
    """(config, source name) of every experiments/*.json in one tree, or on every remote ref."""
    if tree:
        for path in sorted(Path(tree, 'experiments').glob('*.json')):
            try:
                yield json.loads(path.read_text()), path.name
            except ValueError:
                continue
        return
    yield from remote_configs()


def intervals(tree=None):
    out = []
    for config, name in _configs(tree):
        declared(config, out, name)
    return sorted(set(out))


# A replay-only declaration (it re-plays games that already exist, e.g. a control-bank determinism pilot) declares the
# seeds it replays and marks them: ``"seed_reuse": {"kind": "control-bank-replay", "source": "experiments/<name>.json",
# "bank_sha256": <64 hex>}``. An overlap between it and the exact source it names is not a freshness violation, provided
# every interval it declares lies inside an interval of that source. Every other overlap, an unmarked or mislabelled one
# included, still counts.
REPLAY_KIND = 'control-bank-replay'


def replay_source(config):
    """The source declaration's file name a valid ``seed_reuse`` marker names, else None."""
    marker = config.get('seed_reuse') if isinstance(config, dict) else None
    if not isinstance(marker, dict) or marker.get('kind') != REPLAY_KIND:
        return None
    source, sha = marker.get('source'), marker.get('bank_sha256')
    if not (isinstance(source, str) and source.startswith('experiments/') and source.endswith('.json')
            and isinstance(sha, str) and len(sha) == 64 and all(c in '0123456789abcdef' for c in sha)):
        return None
    return source.rsplit('/', 1)[-1]


def overlaps(lo, hi, tree=None, own=()):
    """(all declared intervals, the ones overlapping [lo, hi] that are not declared by ``own`` configs).

    A marked replay-only declaration and the exact source it names do not count against each other (``replay_source``)
    when all of the replay's intervals lie inside the source's."""
    out, reuse = [], {}
    for config, name in _configs(tree):
        declared(config, out, name)
        source = replay_source(config)
        if source:
            reuse[name] = source
    seen = sorted(set(out))
    by_name = {}
    for a, z, f in seen:
        by_name.setdefault(f, []).append((a, z))

    def contained(replay, source):
        return replay in by_name and source in by_name and all(
            any(sa <= a and z <= sz for sa, sz in by_name[source]) for a, z in by_name[replay])

    own = set(own)

    def exempt(f):
        return any((reuse.get(f) == o and contained(f, o)) or (reuse.get(o) == f and contained(o, f)) for o in own)
    return seen, [(a, z, f) for a, z, f in seen if a <= hi and z >= lo and f not in own and not exempt(f)]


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
