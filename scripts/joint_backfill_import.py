"""Attach the verified prefix of #268's reverse-order Ultra cache to a Mini snapshot.

Deposit ready.json, corpus/DONE.json, shards/*.receipt.json and cache1/ containing
the selected verified-I.json and named cache folders. No raw replays are needed.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

from scripts.artifact_guard import publish, sha256
from scripts.joint_append import eligible
from scripts.joint_fit import inventory
from scripts.joint_portable import overlap
from scripts.joint_suffix import CONTINUATION_HEAD, CONTINUATION_SHA, LIMIT, SIZE, TAIL, pinned

SCRIPT = '6a29cbeaeace1bcf29ef00cf8171fffb98a590d965004995cb7644b29d3192a3'
PROBE = 'febf4c4bdbb4ad955b2cd16abe9d07af9a50849ee75c47400a5134f0ccf6a38c'
ORDER = (*range(184, 144, -1), *range(119, 59, -1))
REV = dict(head=TAIL, dirty=False)


def prefix(proof, last, corpus_sha):
    if last not in ORDER:
        raise ValueError('unknown endpoint')
    indices = ORDER[:ORDER.index(last)+1]
    if (proof['script'] != SCRIPT or proof['probe'] != PROBE or proof['revision'] != REV
            or proof['workers'] != 12 or proof['corpus'] != corpus_sha
            or list(proof['shards']) != list(map(str, indices))):
        raise ValueError('unverified backfill prefix')
    return indices


def source(i, config, identity, meta, receipt):
    first = config['seeds'][0]+SIZE*i
    games = receipt['games']
    if (i not in ORDER or (i+1)*SIZE > LIMIT or meta['attempts'] != SIZE or meta['shard'] != i
            or receipt['shard'] != i or receipt['config'] != config or receipt['config_sha256'] != CONTINUATION_SHA
            or any(receipt[k] != identity[k] for k in ('source', 'comparator', 'openhex', 'engine_backend'))
            or receipt['data_sha256'] != meta['data_sha256']
            or [g['seed'] for g in games] != list(range(first, first+SIZE))
            or sum(g['exported'] for g in games) != meta['completed']):
        raise ValueError('unexpected source shard')
    return eligible(games, SIZE)


def run(snapshot, snapshot_sha, deposit, corpus_sha, last, proof_sha, out):
    cfg = pinned(snapshot/'inventory.json', snapshot_sha)
    config = pinned(deposit/'ready.json', CONTINUATION_SHA)
    corpus = pinned(deposit/'corpus/DONE.json', corpus_sha)
    root = deposit/'cache1'
    proof = pinned(root/f'verified-{last}.json', proof_sha)
    indices = prefix(proof, last, corpus_sha)
    identity = corpus['identity']
    shards = corpus['shards']
    if (cfg['dev_modulus'] != 20 or cfg['dev_residue'] != 19 or config['shard_games'] != SIZE
            or config['selection']['train_completed_games'] != LIMIT
            or corpus['config'] != config or corpus['config_sha256'] != CONTINUATION_SHA
            or corpus['selected'] != 400000 or corpus['split'] != dict(train=[0, LIMIT], test=[LIMIT, 20000])
            or identity['source'] != dict(head=CONTINUATION_HEAD, dirty=False)
            or identity['engine_backend'] != 'cython' or corpus['completed'] < 400000
            or sum(s['completed'] for s in shards) != corpus['completed']):
        raise ValueError('changed corpus or split')
    previous = set(cfg['inputs'])
    for name in previous:
        if name.startswith('greedy-'):
            i = int(name.removeprefix('greedy-'))
            if not 0 <= i < len(shards) or cfg['source_sha256'][name] != shards[i]['receipt_sha256']:
                raise ValueError('snapshot from different corpus')
    duplicates = []
    for i in indices:
        name = f'greedy-{i}'
        meta = shards[i]
        ref = proof['shards'][str(i)]
        folder = root/name
        raw = pinned(deposit/'shards'/f'shard-{i:05d}.receipt.json', meta['receipt_sha256'])
        expected = source(i, config, identity, meta, raw)
        seal = pinned(folder/'DONE.json', ref['seal'])
        if (not expected or seal['revision'] != REV or seal['workers'] != 12
                or seal['source'] != 'greedy' or seal['split'] != 'train' or seal['index'] != i
                or seal['schema'] != 'joint-cache-v1' or seal['backend'] != 'cython'
                or not seal['static_reconstruction'] or not seal['board_cache'] or seal['truncated_seeds']
                or seal['input_sha256'] != meta['receipt_sha256'] or ref['receipt'] != meta['receipt_sha256']
                or ref['count'] != len(expected) or seal['archive_sha256'] != sha256(folder/'games.zip')
                or [(g['seed'], g['winner']) for g in seal['outcomes']] != expected):
            raise ValueError('unexpected Ultra cache')
        if name in previous:
            local = pinned(snapshot/name/'DONE.json', cfg['seal_sha256'][name])
            overlap(dict(local, path=snapshot/name/'games.zip'), folder, seal)
            duplicates.append(name)
            continue
        cfg['inputs'].append(name)
        cfg['shard_revisions'][name] = TAIL
        cfg['seal_sha256'][name] = ref['seal']
        cfg['source_sha256'][name] = ref['receipt']
        seeds = [s for s, _ in expected]
        cfg['seed_sha256'][name] = hashlib.sha256(json.dumps(seeds, separators=(',', ':')).encode()).hexdigest()
    out.mkdir(exist_ok=False)
    for name in cfg['inputs']:
        base = snapshot if name in previous else root
        (out/name).symlink_to((base/name).resolve(strict=True))
    with ExitStack() as stack:
        _, _, roles = inventory(out, cfg, stack)
        additions = {k: sum(n not in previous for n, _ in v) for k, v in roles.items()}
    report = dict(parent=snapshot_sha, corpus=corpus_sha, proof=proof_sha, last=last,
                  duplicates=duplicates, additions=additions)
    publish(out/'backfill.json', lambda p: p.write_text(json.dumps(report)))
    publish(out/'inventory.json', lambda p: p.write_text(json.dumps(cfg, indent=2)))
    print(additions, len(duplicates), sha256(out/'inventory.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('snapshot', 'snapshot_sha', 'deposit', 'corpus_sha', 'last', 'proof_sha', 'out'):
        parser.add_argument(name, type=int if name == 'last' else str if name.endswith('_sha') else Path)
    run(**vars(parser.parse_args()))
