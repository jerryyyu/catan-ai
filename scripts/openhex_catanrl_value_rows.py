"""Stream a sealed catanrl replay corpus into value-training NPZ shards."""

import gzip
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

from scripts.artifact_guard import sha256
from scripts.openhex_catanrl_corpus import verify_shard


def jobs(corpus, shards, manifest):
    index_path = corpus / 'games.jsonl'
    config = manifest['config']
    target = manifest['selected']
    train = manifest['split']['train'][1]
    remaining = target
    if sha256(index_path) != manifest['index_sha256']:
        raise ValueError('corpus index bytes differ from the manifest')
    with index_path.open('rb') as index:
        for number, shard in enumerate(manifest['shards']):
            if number != shard['shard'] or not remaining:
                raise ValueError('unexpected shard order in the corpus manifest')
            raw_path = shards / f"shard-{number:05d}.jsonl.gz"
            receipt, eligible, digest = verify_shard(shards, number, config, manifest['config_sha256'])
            identity = {k: receipt[k] for k in ('source', 'comparator', 'openhex', 'engine_backend')}
            if (digest != shard['receipt_sha256'] or receipt['data_sha256'] != shard['data_sha256']
                    or identity != manifest['identity']):
                raise ValueError(f'shard {number}: receipt or producer differs from the corpus manifest')
            with gzip.open(raw_path, 'rb') as stream:
                for expected in eligible[:remaining]:
                    pos = target - remaining
                    record = json.loads(index.readline())
                    if record != dict(expected, index=pos, split='train' if pos < train else 'test'):
                        raise ValueError(f'game index {pos}: selection differs from the declared seed order')
                    raw = stream.readline()
                    if hashlib.sha256(raw).hexdigest() != record['sha256']:
                        raise ValueError(f'game index {pos}: selected replay bytes changed')
                    remaining -= 1
                    yield record, raw
        if index.readline() or remaining:
            raise ValueError('corpus index is incomplete or has surplus games')
