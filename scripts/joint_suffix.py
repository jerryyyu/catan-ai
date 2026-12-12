"""Attach the independently pinned #224 training suffix to a frozen #251 snapshot.

The deposit contains ready.json, corpus/DONE.json, shards/*.receipt.json for
the boundary shards only and tail1/ from Ultra. Never import the test replays.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

from scripts.artifact_guard import publish, sha256
from scripts.joint_append import CONTINUATION_HEAD, CONTINUATION_SHA, eligible
from scripts.joint_fit import inventory

TAIL = 'b80ebe101c7890caf448fc1f3143244033f3ddb9'
SCRIPT = '4aa4dc7002e2fc2da02393fd9a7fe79e909794dd4e71b8e3719cd3d2ef9ed629'
LIMIT = 380000
SIZE = 2048


def pinned(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f'changed {path}')
    return json.loads(raw)


def ranges(shards, limit=LIMIT, size=SIZE):
    """Map boundary shards to start and count in the completed-game stream."""
    start = 0
    spans = {}
    for i, row in enumerate(shards):
        count = row['completed']
        if (row['shard'] != i or row['attempts'] != size
                or type(count) is not int or not 0 <= count <= size):
            raise ValueError('bad shard sequence')
        if i >= limit // size and start < limit:
            spans[i] = (start, min(count, limit-start))
        start += count
    if start < limit:
        raise ValueError('incomplete training prefix')
    return spans


def validate(seal, games, start, used, pins, limit=LIMIT):
    boundary = dict(start=start, count=used, train_limit=limit,
                    receipt_sha256=pins, config_sha256=CONTINUATION_SHA)
    if (seal['train_boundary'] != boundary or seal['input_sha256'] != pins[-1]
            or seal['revision'] != dict(head=TAIL, dirty=False)
            or not seal['static_reconstruction'] or not seal['board_cache']):
        raise ValueError('wrong boundary or producer')
    expected = eligible(games, used)
    if (not expected or len([g for g in games if g['exported']]) < used
            or [(g['seed'], g['winner']) for g in seal['outcomes']] != expected):
        raise ValueError('wrong suffix labels')
    return [seed for seed, _ in expected]


def attach(cfg, deposit, corpus_sha, tail_sha):
    config = pinned(deposit/'ready.json', CONTINUATION_SHA)
    corpus = pinned(deposit/'corpus/DONE.json', corpus_sha)
    proof = pinned(deposit/'tail1/verified.json', tail_sha)
    shards = corpus['shards']
    identity = corpus['identity']
    if (corpus['config'] != config or corpus['config_sha256'] != CONTINUATION_SHA
            or corpus['selected'] != 400000 or corpus['split'] != {'train': [0, LIMIT], 'test': [LIMIT, 20000]}
            or identity['source'] != dict(head=CONTINUATION_HEAD, dirty=False)
            or identity['engine_backend'] != 'cython'
            or sum(r['completed'] for r in shards) != corpus['completed'] or corpus['completed'] < 400000
            or proof['revision'] != dict(head=TAIL, dirty=False) or proof['script'] != SCRIPT
            or proof['corpus'] != corpus_sha or proof['config'] != CONTINUATION_SHA):
        raise ValueError('wrong final corpus or suffix attestation')
    if any(r['attempts'] != min(SIZE, config['seeds'][1]-i*SIZE) for i, r in enumerate(shards)):
        raise ValueError('wrong shard length')
    spans = ranges(shards[:(config['seeds'][1] // SIZE)])
    if set(map(str, spans)) != set(proof['shards']):
        raise ValueError('missing or extra suffix shard')
    for name in cfg['inputs']:
        if name.startswith('greedy-'):
            i = int(name.split('-')[1])
            if not 0 <= i < LIMIT//SIZE or cfg['source_sha256'][name] != shards[i]['receipt_sha256']:
                raise ValueError('overlap or changed prefix receipt')
    for i, (start, used) in spans.items():
        name = f'greedy-{i}'
        pins = [r['receipt_sha256'] for r in shards[:i+1]]
        ref = pinned(deposit/f'shards/shard-{i:05d}.receipt.json', pins[-1])
        games = ref['games']
        first = 11600000 + i*SIZE
        if (ref['config'] != config or ref['config_sha256'] != CONTINUATION_SHA or ref['shard'] != i
                or any(ref[k] != v for k, v in identity.items())
                or ref['data_sha256'] != shards[i]['data_sha256']
                or [g['seed'] for g in games] != list(range(first, first+SIZE))
                or sum(g['exported'] for g in games) != shards[i]['completed']):
            raise ValueError('wrong suffix receipt')
        record = proof['shards'][str(i)]
        seal = pinned(deposit/'tail1'/name/'DONE.json', record['sha256'])
        seeds = validate(seal, games, start, used, pins)
        if (record['start'], record['used'], record['eligible']) != (start, used, len(seeds)):
            raise ValueError('wrong suffix counts')
        cfg['inputs'].append(name)
        cfg['shard_revisions'][name] = TAIL
        cfg['seal_sha256'][name] = record['sha256']
        cfg['source_sha256'][name] = pins[-1]
        cfg['seed_sha256'][name] = hashlib.sha256(json.dumps(seeds, separators=(',', ':')).encode()).hexdigest()


def run(snapshot, snapshot_sha, deposit, corpus_sha, tail_sha, out):
    cfg = pinned(snapshot/'inventory.json', snapshot_sha)
    if (cfg['dev_modulus'], cfg['dev_residue']) != (20, 19):
        raise ValueError('changed DEV split')
    previous = set(cfg['inputs'])
    attach(cfg, deposit, corpus_sha, tail_sha)
    out.mkdir(exist_ok=False)
    for name in cfg['inputs']:
        folder = snapshot if name in previous else deposit/'tail1'
        (out/name).symlink_to((folder/name).resolve(strict=True))
    with ExitStack() as stack:
        _, _, roles = inventory(out, cfg, stack)
        counts = {role: sum(name not in previous for name, _ in entries) for role, entries in roles.items()}
    audit = dict(snapshot=snapshot_sha, corpus=corpus_sha, tail=tail_sha, additions=counts)
    publish(out/'suffix.json', lambda p: p.write_text(json.dumps(audit)))
    publish(out/'inventory.json', lambda p: p.write_text(json.dumps(cfg, indent=2)))
    print(audit, sha256(out/'inventory.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('snapshot', 'snapshot_sha', 'deposit', 'corpus_sha', 'tail_sha', 'out'):
        parser.add_argument(name, type=Path if name in ('snapshot', 'deposit', 'out') else str)
    run(**vars(parser.parse_args()))
