"""Bounded S0 reader for shuffled S1 training. One sequential gzip pass per shard."""
from contextlib import contextmanager
import gzip
from hashlib import sha256
import json
from tempfile import TemporaryFile

from scripts.joint_search_twin_join import checked_manifest
from scripts.joint_search_twin_fit import splits


def trace(record):
    h = sha256()
    for seat, action, flags in record['actions']:
        if flags != {}:
            raise ValueError('unexpected flags')
        h.update(json.dumps([seat, action], sort_keys=True).encode())
    h.update(json.dumps([record['winner'], record['turns']]).encode())
    return h.hexdigest()


class HashedInput:
    """Bind the actual compressed bytes fed to gzip, even if the path changed after preflight."""

    def __init__(self, source):
        self.source = source
        self.digest = sha256()

    def read(self, size=-1):
        data = self.source.read(size)
        self.digest.update(data)
        return data


def index_shard(folder, meta, seeds, cache, index):
    """Cache small replay lines only. Keep the much larger sidecar in place."""
    path = folder/'sidecar.jsonl'
    total = 0
    digest = sha256()
    with ((folder/'replay.actions.jsonl.gz').open('rb') as source, path.open('rb') as stream,
          gzip.GzipFile(fileobj=(compressed := HashedInput(source)), mode='rb') as games):
        for seed, info, raw in zip(seeds, meta['games'], games, strict=True):
            game = json.loads(raw)
            count = len(game['actions'])
            if (seed in index or game['seed'] != seed or info['seed'] != seed
                    or game['format'] != 'catan-action-record-v2' or game['explored'] != 0
                    or game['policy'] != meta['policy'] or game['bot_identity'] != meta['bot_identity']
                    or game['players'] != [f"{meta['policy']}-{i}" for i in range(4)]
                    or info['game_id'] != f'{seed}:r0' or info['truncated'] or not count
                    or info['decisions'] != count or info['winner'] not in range(4)
                    or (game['winner'], game['turns']) != (info['winner'], info['turns'])
                    or trace(game) != info['trace_sha256']):
                raise ValueError('invalid or repeated replay game')
            offset = stream.tell()
            block = sha256()
            for _ in range(count):
                line = stream.readline()
                if not line:
                    raise ValueError('short sidecar')
                block.update(line)
                digest.update(line)
            index[seed] = (cache.tell(), sha256(raw).digest(), path, offset, stream.tell()-offset,
                           block.digest(), info['searched'])
            cache.write(raw)
            total += count
        if compressed.digest.hexdigest() != meta['replay']['sha256']:
            raise ValueError('replay digest mismatch')
        if stream.read(1) or total != meta['sidecar']['rows'] or digest.hexdigest() != meta['sidecar']['sha256']:
            raise ValueError('sidecar length or digest mismatch')


class Reader:
    def __init__(self, cache, index, obs_digest):
        self.cache, self.index, self.obs_digest = cache, index, obs_digest

    def __call__(self, seed):
        position, game_digest, path, start, size, digest, searched = self.index.pop(seed)
        self.cache.seek(position)
        raw = self.cache.readline()
        with path.open('rb') as stream:
            stream.seek(start)
            block = stream.read(size)
        if sha256(raw).digest() != game_digest or sha256(block).digest() != digest:
            raise ValueError('indexed data changed')
        rows = [json.loads(line) for line in block.splitlines()]
        if sum(r['kind'] == 'searched' for r in rows) != searched:
            raise ValueError('search count mismatch')
        return json.loads(raw), rows


@contextmanager
def sealed_reader(shards, train, dev, *, producer, identity, scratch):
    """shards yields (directory, manifest digest, role, start, count) from pinned run config."""
    from scripts import s0_recorder
    from scripts.joint_search_digest import ReplayDigest

    splits(train, dev)
    index = {}
    with TemporaryFile(dir=scratch) as cache:
        for folder, digest, role, start, count in shards:
            allowed = {'train': train, 'dev': dev}[role]
            seeds = range(start, start+count)
            if count <= 0 or start not in allowed or seeds[-1] not in allowed:
                raise ValueError('split mismatch')
            meta = checked_manifest(folder, digest=digest, producer=producer, split={role: [start, count]})
            if (meta['feature_convention'] != s0_recorder.FEATURE_CONVENTION or meta['bot_identity'] != identity
                    or meta['tiles_dtype'] != 'float32' or meta['tiles_accel'] is not True
                    or identity['net_dtypes'] != {'setup_net': 'float32', 'value_net': 'float32'}
                    or meta['join_key'] != ['game_id', 'decision_index', 'seat']):
                raise ValueError('wrong S0 features, precision or teacher')
            index_shard(folder, meta, seeds, cache, index)
        if set(index) != set(train).union(dev):
            raise ValueError('missing games')
        yield Reader(cache, index, ReplayDigest(s0_recorder))
        if index:
            raise ValueError('incomplete pass')
