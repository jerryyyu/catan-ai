"""Gzip a finished root's raw game records (``games/<seed>.json`` -> ``games/<seed>.json.gz``), verified.

    python scripts/compress_records.py --root runs/<root> [--workers N] [--level 9]
    python scripts/compress_records.py --root runs/<root> --dest /Volumes/ssd/runs [--remove-source]

In place (no ``--dest``): each record is compressed (gzip, ``mtime=0``, no file name, so the
output bytes are reproducible), written through a temporary name, re-read, decompressed and
compared byte for byte (and by SHA-256) with the original, and only then is the original
deleted. With ``--dest DIR`` the whole root is written to ``DIR/<root name>``: every
non-record file (``manifest.json``, ``config.json``, ...) copied byte-identical and verified,
records as ``.json.gz``; the source is untouched unless ``--remove-source`` is also given, which
deletes it only after a final pass has verified every source file against its copy.

Record identities do not change: ``scripts/record_io.py`` hashes the DECOMPRESSED bytes, so
receipts, shard sidecars and ``DONE.json`` ``source_sha256`` values keep matching.
``games/RECORDS.sha256`` lists ``<seed> <raw sha256> <gz sha256>`` per record. Re-running is
idempotent: already-compressed seeds are verified (against ``RECORDS.sha256`` when present)
and skipped. Run it only on finished roots (no producer still writing). Standard library only.
"""
import argparse
import gzip
import hashlib
import json
from multiprocessing import Pool
import os
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from record_io import record_paths, seed_of  # noqa: E402

LISTING = 'RECORDS.sha256'


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _write(path, data):
    """Write ``data`` to ``path`` through a temporary name (fsynced, then renamed)."""
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def _check_gz(path, raw_sha):
    """(gz bytes, raw bytes) of ``path`` after checking it decompresses to ``raw_sha``."""
    packed = path.read_bytes()
    raw = gzip.decompress(packed)
    if _sha(raw) != raw_sha:
        raise ValueError(f'{path}: decompressed bytes differ from the raw record ({_sha(raw)} != {raw_sha})')
    return packed, raw


def compress_one(job):
    """Compress one record into ``out_dir``; returns (seed, raw sha, gz sha, raw bytes, gz bytes, skipped)."""
    src, out_dir, level, remove, expected = job
    src, out_dir = Path(src), Path(out_dir)
    seed = seed_of(src)
    target = out_dir / f'{seed}.json.gz'
    if src.name.endswith('.gz'):  # already compressed at the source
        raw = gzip.decompress(src.read_bytes())
        raw_sha = _sha(raw)
        if expected is not None and expected != raw_sha:
            raise ValueError(f'{src}: raw sha256 {raw_sha} differs from {LISTING} ({expected})')
        if target != src:
            if target.exists():
                _check_gz(target, raw_sha)
            else:
                _write(target, src.read_bytes())
                _check_gz(target, raw_sha)
        packed = target.read_bytes()
        return seed, raw_sha, _sha(packed), len(raw), len(packed), True
    raw = src.read_bytes()
    raw_sha = _sha(raw)
    if expected is not None and expected != raw_sha:
        raise ValueError(f'{src}: raw sha256 {raw_sha} differs from {LISTING} ({expected})')
    skipped = target.exists()
    if not skipped:
        _write(target, gzip.compress(raw, compresslevel=level, mtime=0))
    packed, back = _check_gz(target, raw_sha)
    if back != raw:
        raise ValueError(f'{target}: decompressed bytes differ from {src}')
    if remove:
        src.unlink()
    return seed, raw_sha, _sha(packed), len(raw), len(packed), skipped


def _listing(games_dir):
    path = Path(games_dir) / LISTING
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        seed, raw_sha, _gz_sha = line.split()
        out[int(seed)] = raw_sha
    return out


def _copy_verified(src, dst):
    data = src.read_bytes()
    if dst.exists():
        if dst.read_bytes() != data:
            raise ValueError(f'{dst} exists with different bytes than {src}')
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    _write(dst, data)
    if _sha(dst.read_bytes()) != _sha(data):
        raise ValueError(f'{dst}: copy differs from {src}')
    shutil.copystat(src, dst)


def verify_tree(root, dest):
    """Every file under ``root`` has a verified counterpart under ``dest`` (records by decompressed bytes)."""
    games = root / 'games'
    records = set(record_paths(games).values()) if games.is_dir() else set()
    count = 0
    for src in sorted(p for p in root.rglob('*') if p.is_file()):
        rel = src.relative_to(root)
        if src in records:
            raw = gzip.decompress(src.read_bytes()) if src.name.endswith('.gz') else src.read_bytes()
            _check_gz(dest / 'games' / f'{seed_of(src)}.json.gz', _sha(raw))
        elif rel == Path('games') / LISTING:
            pass  # rewritten for the destination
        elif (dest / rel).read_bytes() != src.read_bytes():
            raise ValueError(f'{dest / rel} differs from {src}')
        count += 1
    return count


def run(root, dest=None, workers=1, level=9, remove_source=False):
    root = Path(root).resolve()
    if not (root / 'manifest.json').is_file():
        raise ValueError(f'{root} has no manifest.json; not a run root')
    games = root / 'games'
    if not games.is_dir():
        raise ValueError(f'{root} has no games/ directory')
    if remove_source and dest is None:
        raise ValueError('--remove-source needs --dest')
    if dest is None:  # both forms = an interrupted earlier run: the raw file is verified against the .gz, then removed
        sources = {seed_of(p): p for p in games.glob('*.json.gz')}
        sources.update({seed_of(p): p for p in games.glob('*.json')})
    else:
        sources = record_paths(games)  # refuses a seed stored both raw and compressed
    if dest is None:
        out_root, out_games = root, games
    else:
        out_root = Path(dest).resolve() / root.name
        if out_root == root or root in out_root.parents or out_root in root.parents:
            raise ValueError(f'--dest {out_root} overlaps the source root {root}')
        out_games = out_root / 'games'
        out_games.mkdir(parents=True, exist_ok=True)
        records = set(sources.values())
        for src in sorted(p for p in root.rglob('*') if p.is_file()):
            if src not in records and src.relative_to(root) != Path('games') / LISTING:
                _copy_verified(src, out_root / src.relative_to(root))
    expected = _listing(out_games) or _listing(games)
    jobs = [(str(p), str(out_games), level, dest is None, expected.get(s)) for s, p in sorted(sources.items())]
    if workers > 1:
        with Pool(workers) as pool:
            results = list(pool.imap_unordered(compress_one, jobs, chunksize=16))
    else:
        results = [compress_one(j) for j in jobs]
    results.sort()
    listing = ''.join(f'{seed} {raw_sha} {gz_sha}\n' for seed, raw_sha, gz_sha, *_ in results)
    _write(out_games / LISTING, listing.encode())
    leftover = [p.name for p in out_games.glob('*.json')]
    if leftover:
        raise ValueError(f'{out_games}: raw records remain after compression, e.g. {leftover[:3]}')
    raw_bytes = sum(r[3] for r in results)
    gz_bytes = sum(r[4] for r in results)
    summary = {'root': str(root), 'dest': str(out_root), 'files': len(results),
               'skipped': sum(1 for r in results if r[5]), 'raw_bytes': raw_bytes, 'gz_bytes': gz_bytes,
               'ratio': round(raw_bytes / gz_bytes, 3) if gz_bytes else None, 'verified': True,
               'records_sha256': _sha(listing.encode()), 'source_removed': False}
    if dest is not None:
        summary['verified_files'] = verify_tree(root, out_root)
        if remove_source:
            shutil.rmtree(root)
            summary['source_removed'] = True
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--root', type=Path, required=True, help='run root holding manifest.json and games/')
    parser.add_argument('--dest', type=Path, help='write the root to DEST/<root name> instead of in place')
    parser.add_argument('--remove-source', action='store_true', help='with --dest: delete the source after verifying')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--level', type=int, default=9, choices=range(1, 10))
    args = parser.parse_args(argv)
    summary = run(args.root, args.dest, args.workers, args.level, args.remove_source)
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == '__main__':
    main()
