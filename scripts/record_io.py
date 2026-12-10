"""Read raw self-play game records stored as ``<seed>.json`` or gzip ``<seed>.json.gz``.

A record's identity is the SHA-256 of its JSON bytes. For a ``.json.gz`` file that is
the hash of the DECOMPRESSED bytes, so receipts, shard sidecars and ``DONE.json``
``source_sha256`` values made from the raw files keep matching after compression
(``scripts/compress_records.py``). A seed present in both forms is refused.
"""
import gzip
import hashlib
from pathlib import Path

SUFFIXES = ('.json.gz', '.json')


def seed_of(path):
    """The integer seed of ``<seed>.json`` or ``<seed>.json.gz`` (ValueError otherwise)."""
    name = Path(path).name
    for suffix in SUFFIXES:
        if name.endswith(suffix):
            return int(name[:-len(suffix)])
    raise ValueError(f'{name} is not a game record name')


def record_files(games_dir):
    """Every ``*.json`` and ``*.json.gz`` file in ``games_dir`` (sorted by name)."""
    games_dir = Path(games_dir)
    return sorted([*games_dir.glob('*.json'), *games_dir.glob('*.json.gz')])


def record_paths(games_dir):
    """{seed: path} over both forms; refuses a seed stored both raw and compressed."""
    out = {}
    for path in record_files(games_dir):
        seed = seed_of(path)
        if seed in out:
            raise ValueError(f'seed {seed} is stored twice in {games_dir}: {out[seed].name} and {path.name}')
        out[seed] = path
    return out


def find_record(games_dir, seed):
    """The record path of ``seed`` in either form, or None; refuses both forms present."""
    raw, packed = Path(games_dir) / f'{seed}.json', Path(games_dir) / f'{seed}.json.gz'
    if raw.exists() and packed.exists():
        raise ValueError(f'seed {seed} is stored twice in {games_dir}: {raw.name} and {packed.name}')
    return raw if raw.exists() else packed if packed.exists() else None


def read_record_bytes(path):
    """The record's JSON bytes (gzip-decompressed for ``.gz``)."""
    data = Path(path).read_bytes()
    return gzip.decompress(data) if str(path).endswith('.gz') else data


def record_sha256(path):
    """SHA-256 of the record's JSON bytes (decompressed), equal for both forms."""
    return hashlib.sha256(read_record_bytes(path)).hexdigest()
