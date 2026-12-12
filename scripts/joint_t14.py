"""Read only the ten completed training shards of the interrupted T14 run."""

import gzip
import json
from pathlib import Path

from scripts.artifact_guard import sha256
from scripts.direct_shards import canonical_sha


def validate(record, seed, outcome, cfg):
    policy = cfg['policy']
    if (record['seed'] != seed or record['format'] != 'catan-action-record-v2'
            or record['players'] != [f'{policy}-{i}' for i in range(4)]
            or record['policy'] != policy or record['bot_identity'] != cfg['bot_identity']
            or record['winner'] not in range(4) or outcome['truncated']
            or record['winner'] != outcome['winner'] or record['turns'] != outcome['turns']):
        raise ValueError(f'unexpected T14 record {seed}')
    flags = [flag for _, _, flag in record['actions'] if flag != {}]
    if len(flags) != record['explored'] or any(f != {'explore': True} for f in flags):
        raise ValueError(f'inconsistent T14 exploration {seed}')


def records(root, index):
    cfg = json.loads(Path('experiments/joint-172-t14.json').read_bytes())
    seal = root / f'train-{index:04d}.json'
    if index not in range(10) or sha256(seal) != cfg['sidecars'][seal.name]:
        raise ValueError('unverified T14 sidecar')
    meta = json.loads(seal.read_bytes())
    start = 5100000 + index * 5000
    path = root / f'train-{index:04d}.actions.jsonl.gz'
    if (meta['split'] != 'train' or meta['seeds'] != [start, start + 4999]
            or meta['truncated_games'] or meta['bot_identity'] != cfg['bot_identity']
            or meta['action_record_schema'] != 'catan-action-record-v2'
            or canonical_sha(meta['outcomes']) != meta['outcomes_sha256']
            or len(meta['outcomes']) != 5000 or meta['actions_file'] != path.name
            or sha256(path) != meta['actions_sha256']):
        raise ValueError('unexpected T14 shard')
    with gzip.open(path) as stream:
        for seed, line in zip(range(start, start + 5000), stream, strict=True):
            record = json.loads(line)
            validate(record, seed, meta['outcomes'][str(seed)], cfg)
            yield record
    if sha256(path) != meta['actions_sha256']:
        raise ValueError('T14 actions changed during replay')
