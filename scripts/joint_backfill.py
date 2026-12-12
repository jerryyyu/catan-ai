"""Reverse-order Ultra cache production using the parity-checked #224 checkout."""
from itertools import islice
import json
from pathlib import Path
import shutil
import sys
import time
from zipfile import ZipFile

from scripts.joint_cache import BACKEND, build, continuation_games, fold, publish, sha256, source_revision
from scripts.joint_openhex import CONTINUATION_HEAD, CONTINUATION_SHA

REV = dict(head='b80ebe101c7890caf448fc1f3143244033f3ddb9', dirty=False)
PROBE = 'febf4c4bdbb4ad955b2cd16abe9d07af9a50849ee75c47400a5134f0ccf6a38c'
INDEX = (*range(184, 144, -1), *range(119, 59, -1))
WORKERS = 12
SIZE = 2048


def pinned(path, digest):
    import hashlib
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f'wrong digest for {path}')
    return json.loads(raw)


def identity(manifest, cfg):
    if (manifest['config'] != cfg or manifest['config_sha256'] != CONTINUATION_SHA
            or manifest['identity']['source'] != dict(head=CONTINUATION_HEAD, dirty=False)
            or manifest['identity']['engine_backend'] != 'cython'
            or manifest['split'] != dict(train=[0, 380000], test=[380000, 20000])
            or manifest['selected'] != 400000 or manifest['completed'] < 400000
            or sum(r['completed'] for r in manifest['shards']) != manifest['completed']
            or cfg['shard_games'] != SIZE or cfg['selection']['train_completed_games'] != 380000):
        raise ValueError('wrong final corpus')


def eligible(i, cfg, meta, receipt):
    first = cfg['seeds'][0]+SIZE*i
    games = receipt['games']
    if (i not in INDEX or SIZE*(i+1) > cfg['selection']['train_completed_games']
            or meta['shard'] != i or meta['attempts'] != SIZE or receipt['shard'] != i
            or receipt['config'] != cfg or receipt['data_sha256'] != meta['data_sha256']
            or [g['seed'] for g in games] != list(range(first, first+SIZE))
            or sum(g['exported'] for g in games) != meta['completed']):
        raise ValueError('wrong backfill shard')
    return [(g['seed'], 'greedy-seat-'+str(g['winner_position'])) for g in games
            if g['exported'] and g['native_fallbacks'] == 0]


def verify(folder, i, expected, receipt):
    path = folder/'DONE.json'
    digest = sha256(path)
    seal = pinned(path, digest)
    archive = folder/'games.zip'
    if (not expected or seal['source'] != 'greedy' or seal['index'] != i or seal['split'] != 'train'
            or seal['backend'] != 'cython' or seal['revision'] != REV or seal['workers'] != WORKERS
            or not seal['static_reconstruction'] or not seal['board_cache'] or seal['truncated_seeds']
            or seal['input_sha256'] != receipt or seal['archive_sha256'] != sha256(archive)
            or [(g['seed'], g['winner']) for g in seal['outcomes']] != expected):
        raise ValueError('bad backfill seal')
    with ZipFile(archive) as z:
        if z.namelist() != [str(s) for s, _ in expected] or z.testzip() is not None:
            raise ValueError('bad archive')
    return dict(seal=digest, count=len(expected), receipt=receipt)


def run(base, out, check):
    import hashlib
    start = time.monotonic()
    script = sha256(Path(__file__))
    root = out/'input'

    def guard():
        if (BACKEND != 'cython' or source_revision() != REV or sha256(Path(__file__)) != script
                or shutil.disk_usage(out.parent).free < 60*1024**3):
            raise ValueError('producer, script or disk guard')

    def link(i):
        name = f'shard-{i:05d}'
        for suffix in ('.receipt.json', '.jsonl.gz'):
            (root/(name+suffix)).symlink_to((base/'shards'/(name+suffix)).resolve(strict=True))
        return root/(name+'.receipt.json')

    guard()
    cfg = pinned(Path('runs/greedy/ready.json'), CONTINUATION_SHA)
    probe = pinned(Path('runs/probe2.json'), PROBE)
    out.mkdir()
    root.mkdir()
    (root/'ready.json').symlink_to(Path('runs/greedy/ready.json').resolve(strict=True))
    link(0)
    for ref, game in zip(probe['rows'], islice(continuation_games(root, 0), 3), strict=True):
        info, raw = fold(('greedy', game), board_cache=True, static=True)
        if hashlib.sha256(raw).hexdigest() != ref['sha256'] or any(ref[k] != v for k, v in info.items()):
            raise ValueError('failed packed parity')
    print('Verified parity', PROBE, flush=True)
    if check:
        return
    path = base/'corpus/DONE.json'
    digest = sha256(path)
    manifest = pinned(path, digest)
    identity(manifest, cfg)
    if sha256(base/'corpus/games.jsonl') != manifest['index_sha256']:
        raise ValueError('wrong corpus index')
    results = {}
    for i in INDEX:
        guard()
        ref = manifest['shards'][i]
        receipt = ref['receipt_sha256']
        expected = eligible(i, cfg, ref, pinned(link(i), receipt))
        folder = out/f'greedy-{i}'
        build(root, 'greedy', i, folder, WORKERS, board_cache=True, static=True)
        record = verify(folder, i, expected, receipt)
        guard()
        if sha256(path) != digest:
            raise ValueError('corpus changed')
        results[i] = record
        report = dict(revision=REV, script=script, corpus=digest, probe=PROBE, workers=WORKERS,
                      elapsed_s=time.monotonic()-start, shards=results)
        proof = out/f'verified-{i}.json'
        publish(proof, lambda p, r=report: p.write_text(json.dumps(r)))
        print('VERIFIED', i, record, sha256(proof), flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]).resolve(strict=True), Path(sys.argv[2]), {'check': True, 'run': False}[sys.argv[3]])
