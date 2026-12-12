"""Append sealed TRAIN archives to #229 without changing prior splits or opening holdouts."""
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

from scripts.artifact_guard import publish, sha256
from scripts.joint_fit import inventory
from scripts.joint_openhex import CONTINUATION_HEAD, CONTINUATION_SHA
from scripts.joint_panels import recipe

STATIC = '6dee0d4ce1d99ea08888ec07492a262de5212f34'
MILESTONE = 'da75585cca255ef5d87930b753cb632edfcc2f10ab15b76434ab777c2023b51f'
T13 = 'bbed2a2f5146c31ad2e3e3852102d362af9c8f769c3e0e50ba31b86fd2d8f5ea'


def read(path):
    return json.loads(path.read_bytes())


def eligible(games, remaining):
    if remaining <= 0:
        raise ValueError('validation shard')
    # Count completions before excluding native fallbacks, including at the split boundary.
    completed = [g for g in games if g['exported']][:remaining]
    if any(not g['healthy'] or g['truncated'] or g['crash'] or g['rejected'] != [0]*4
           or g['winner_position'] not in range(4) for g in completed):
        raise ValueError('bad completion')
    return [(g['seed'], 'greedy-seat-'+str(g['winner_position']))
            for g in completed if g['native_fallbacks'] == 0]


def verify_source(base, source, i, seal, pins):
    rows = [(r['seed'], r['winner']) for r in seal['outcomes']]
    if source in ('greedy', 'milestone'):
        path = base/source/f'shard-{i:05d}.receipt.json'
        ref = read(path)
        if ref['shard'] != i or ref['engine_backend'] != 'cython':
            raise ValueError('wrong producer')
        if source == 'milestone':
            manifest = base/source/'DONE.json'
            shards = read(manifest)['shards']
            if sha256(manifest) != MILESTONE or sha256(path) != shards[i]['receipt_sha256']:
                raise ValueError('wrong milestone')
            remaining = 95000-sum(s['completed'] for s in shards[:i])
        else:
            if (ref['config_sha256'] != CONTINUATION_SHA or len(ref['games']) != 2048
                    or ref['source'] != dict(head=CONTINUATION_HEAD, dirty=False)
                    or [g['seed'] for g in ref['games']] != list(range(11600000+2048*i, 11600000+2048*(i+1)))
                    or sha256(base/source/f'shard-{i:05d}.jsonl.gz') != ref['data_sha256']):
                raise ValueError('changed continuation')
            remaining = 2048
        expected = eligible(ref['games'], remaining)
    elif source == 't10':
        path = base/'t10'/f'train-{i//50:04d}.json'
        if sha256(path) != pins['t10'][i//50]:
            raise ValueError('wrong T10 sidecar')
        hashes = read(path)['source_sha256']
        expected = []
        for s in range(3500000+100*i, 3500100+100*i):
            p = base/'t10'/'games'/f'{s}.json'
            game = read(p)
            if game['seed'] != s or sha256(p) != hashes[str(s)]:
                raise ValueError('wrong T10 game')
            if not game['truncated_game']:
                expected.append((s, game['winner']))
    else:
        key = f'train-{i:04d}'
        folder = base/('t13' if source == 't13' else 'input')
        path = folder/(key+'.json')
        meta = read(path)
        if source == 't13':
            path = folder/'DONE.json'
            manifest = read(path)
            if sha256(path) != T13 or any(manifest['shard_'+k][key] != meta[k]
                                          for k in ('actions_sha256', 'outcomes_sha256')):
                raise ValueError('wrong T13 shard')
        elif sha256(path) != pins['t14'][path.name]:
            raise ValueError('wrong T14 sidecar')
        expected = sorted((int(s), r['winner']) for s, r in meta['outcomes'].items() if not r['truncated'])
    if not rows or rows != expected or sha256(path) != seal['input_sha256']:
        raise ValueError(f'changed outcomes for {source}-{i}')


def producers(root, prior):
    # Only full continuation shards guaranteed to precede held-out completions.
    for lane, folder, cache, source, lo, hi in (
            ('cache-perf','scale1','cache','greedy',0,120),
            ('pack','','cache1','greedy',120,130),
            ('static-replay','future1','cache','greedy',130,185),
            ('milestone','','cache1','milestone',0,49),
            ('cache-perf','scale1','cache','t13',0,76),
            ('t14','','cache1','t14',0,10),
            ('legacy','','cache3','t10',0,950)):
        base = root/f'catan-ai-joint-{lane}-172'/'runs'/folder
        head = STATIC if lo == 130 else prior['shard_revisions'][f'{source}-{lo}']
        for i in range(lo, hi):
            path = base/cache/f'{source}-{i}'/'DONE.json'
            if path.is_file() and path.parent.name not in prior['inputs']:
                yield base, source, i, path, head


def stage(root, out):
    prior = recipe('continue')
    pins = recipe('append')
    keys = ('dev_modulus','dev_residue','inputs','seal_sha256','seed_sha256','source_sha256','shard_revisions')
    cfg = {k: deepcopy(prior[k]) for k in keys}
    paths = {n: root/'catan-ai-joint-continue-172'/'runs/input'/n for n in prior['inputs']}
    for base, source, i, path, head in list(producers(root, prior)):
        name = path.parent.name
        seal = read(path)
        if (seal['revision'] != dict(head=head, dirty=False) or name in paths
                or (head == STATIC and not (seal['static_reconstruction'] and seal['board_cache']))):
            raise ValueError('unexpected producer')
        verify_source(base, source, i, seal, pins)
        seeds = [r['seed'] for r in seal['outcomes']]
        cfg['inputs'].append(name)
        cfg['shard_revisions'][name] = head
        cfg['seal_sha256'][name] = sha256(path)
        cfg['source_sha256'][name] = seal['input_sha256']
        cfg['seed_sha256'][name] = hashlib.sha256(json.dumps(seeds, separators=(',', ':')).encode()).hexdigest()
        paths[name] = path.parent
    if len(paths) <= len(prior['inputs']):
        raise ValueError('no additions')
    out.mkdir(exist_ok=False)
    for name, path in paths.items():
        (out/name).symlink_to(path.resolve(strict=True))
    with ExitStack() as stack:
        _, _, roles = inventory(out, cfg, stack)
        for role, entries in roles.items():
            print(role, len(entries), Counter(n.split('-')[0] for n, _ in entries), flush=True)
    publish(out/'inventory.json', lambda p: p.write_text(json.dumps(cfg, indent=2)))
    print(len(paths), sha256(out/'inventory.json'))


if __name__ == '__main__':
    stage(Path(sys.argv[1]), Path(sys.argv[2]))
