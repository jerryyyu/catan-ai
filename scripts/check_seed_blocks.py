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
REPLAY_DECLARATION_KIND = 'openhex-control-bank-pilot'   # scripts/control_bank.replay


def replay_source(config):
    """The source declaration's file name a valid ``seed_reuse`` marker names, else None.

    Valid only on a ``kind: openhex-control-bank-pilot`` declaration with a ``control_bank`` block whose ``sha256``
    equals the marker's ``bank_sha256`` and no ``matchups``, ``gates`` or ``role``.

    The source must be exactly ``experiments/<name>.json``: a nested path (``experiments/a/b.json``) or any other
    form is rejected before it could be reduced to a basename."""
    marker = config.get('seed_reuse') if isinstance(config, dict) else None
    if not isinstance(marker, dict) or marker.get('kind') != REPLAY_KIND:
        return None
    # Only a genuine replay-only declaration qualifies: the control-bank pilot kind, pinning the very bank the marker
    # names, with nothing that plays a measured matchup. A marker copied onto an ordinary declaration is ignored
    # (Codex HOLD on #573 @8962e6be).
    bank = config.get('control_bank')
    if (config.get('kind') != REPLAY_DECLARATION_KIND or not isinstance(bank, dict)
            or any(k in config for k in ('matchups', 'gates', 'role'))):
        return None
    source, sha = marker.get('source'), marker.get('bank_sha256')
    if not (isinstance(source, str) and isinstance(sha, str) and len(sha) == 64
            and all(c in '0123456789abcdef' for c in sha) and bank.get('sha256') == sha):
        return None
    prefix, _, name = source.partition('/')
    if prefix != 'experiments' or not name.endswith('.json') or '/' in name or '\\' in name or name == '.json':
        return None
    return name


def _instances(tree=None):
    """One record per distinct declaration (name + content): its seed intervals and replay source, never merged
    across blobs, so a marked copy of a name on one tip cannot lend its permission to an unmarked variant on another."""
    out, seen = [], set()
    for config, name in _configs(tree):
        key = (name, json.dumps(config, sort_keys=True, separators=(',', ':')))
        if key in seen:
            continue
        seen.add(key)
        spans = sorted({(a, z) for a, z, _ in declared(config, [], name)})
        out.append({'name': name, 'spans': spans, 'source': replay_source(config)})
    return out


def _inside(spans, source_spans):
    return bool(spans) and all(any(sa <= a and z <= sz for sa, sz in source_spans) for a, z in spans)


def overlaps(lo, hi, tree=None, own=()):
    """(all declared intervals, the ones overlapping [lo, hi] that are not declared by ``own`` configs).

    Replay exemption, decided per declaration instance (Codex HOLD on #493 @2c069754):
    - another declaration's interval is exempt when that instance is a marked replay naming one of ``own`` and every
      one of its intervals lies inside a single actual instance of that source;
    - a source's interval is exempt when every ``own`` instance overlapping it is a marked replay naming that source
      and lying inside that very source instance.
    An unmarked or differently marked variant of the same name, on any tip, keeps its conflicts."""
    instances = _instances(tree)
    seen = sorted({(a, z, i['name']) for i in instances for a, z in i['spans']})
    own = set(own)
    mine = [i for i in instances if i['name'] in own]
    hits = set()
    for inst in instances:
        if inst['name'] in own:
            continue
        replay_ok = inst['source'] in own and any(
            _inside(inst['spans'], src['spans']) for src in mine if src['name'] == inst['source'])
        for a, z in inst['spans']:
            if not (a <= hi and z >= lo) or replay_ok:
                continue
            touching = [m for m in mine if any(ma <= z and mz >= a for ma, mz in m['spans'])]
            source_ok = bool(touching) and all(
                m['source'] == inst['name'] and _inside(m['spans'], inst['spans']) for m in touching)
            if not source_ok:
                hits.add((a, z, inst['name']))
    return seen, sorted(hits)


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
