"""Import #204 caches without retaining a second set of raw T10 records.

Pipe a tar stream of the original training JSON files, ordered by increasing
seed 3530000 through 3594999, into this command. No archive paths are extracted.
The digest of the Ultra verification receipt must be independently pinned.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
import tarfile
from zipfile import ZipFile

from scripts.artifact_guard import publish, sha256
from scripts.joint_append import recipe
from scripts.joint_fit import inventory
from scripts.joint_suffix import pinned

PROBE = 'f35a76ace7cc1295901680d6869c93841f6a2c7e499e9b4404721e3d26dfc3db'
SCRIPT = '559ee0ef06de55b6e4603f7b81ee5c4e544fc2dc1f21053eaac1db03f3a523bd'
HEAD = '3f15ba89eb71e2779cf12c0c4aeb6a665b411695'
INDICES = range(300, 950)


def source_rows(stream, start, hashes):
    games, skipped = [], []
    for seed in range(start, start+100):
        member = stream.next()
        if (member is None or not member.isfile() or member.name != f'{seed}.json'
                or not 0 < member.size <= 16*1024**2):
            raise ValueError('wrong source member')
        raw = stream.extractfile(member).read()
        if hashlib.sha256(raw).hexdigest() != hashes[str(seed)]:
            raise ValueError('wrong source hash')
        row = json.loads(raw)
        if row['seed'] != seed or row['truncated_game'] != (row['winner'] is None):
            raise ValueError('inconsistent source outcome')
        if row['truncated_game']:
            skipped.append(seed)
        else:
            games.append((seed, row['winner']))
    return games, skipped


def overlap(local, remote, seal):
    # The zip wrapper has write timestamps. Compare the actual per-game payloads.
    if (local['input_sha256'] != seal['input_sha256'] or local['truncated_seeds'] != seal['truncated_seeds']
            or [(r['seed'], r['winner']) for r in local['outcomes']] !=
               [(r['seed'], r['winner']) for r in seal['outcomes']]):
        raise ValueError('different duplicate outcomes')
    with ZipFile(remote/'games.zip') as other, ZipFile(local['path']) as first:
        if first.namelist() != other.namelist() or any(
                first.read(k) != other.read(k) for k in first.namelist()):
            raise ValueError('different duplicate payloads')


def run(snapshot, snapshot_sha, deposit, proof_sha, sidecars, out):
    cfg = pinned(snapshot/'inventory.json', snapshot_sha)
    proof = pinned(deposit/'verified.json', proof_sha)
    rev = dict(head=HEAD, dirty=False)
    if (proof['revision'] != rev or proof['backend'] != 'cython' or proof['script'] != SCRIPT
            or proof['probe'] != PROBE or [r['index'] for r in proof['shards']] != list(reversed(INDICES))
            or (cfg['dev_modulus'], cfg['dev_residue']) != (20, 19)):
        raise ValueError('wrong producer, split or shard sequence')
    previous = set(cfg['inputs'])
    pins = recipe('append')['t10']
    sources = {j: pinned(sidecars/f'train-{j:04d}.json', pins[j])['source_sha256']
               for j in sorted({i//50 for i in INDICES})}
    duplicates = []
    with tarfile.open(fileobj=sys.stdin.buffer, mode='r|*') as stream:
        for record in reversed(proof['shards']):
            i = record['index']
            name = f't10-{i}'
            folder = deposit/name
            seal = pinned(folder/'DONE.json', record['seal'])
            games, skipped = source_rows(stream, 3500000+100*i, sources[i//50])
            if (seal['revision'] != rev or seal['source'] != 't10' or seal['index'] != i
                    or seal['split'] != 'train' or seal['backend'] != 'cython' or not seal['reconstructed']
                    or seal['input_sha256'] != pins[i//50] or seal['archive_sha256'] != sha256(folder/'games.zip')
                    or [(r['seed'], r['winner']) for r in seal['outcomes']] != games
                    or seal['truncated_seeds'] != skipped or not games
                    or record['eligible'] != len(games) or record['truncated'] != len(skipped)):
                raise ValueError(f'wrong cache for {name}')
            if name in previous:
                local = pinned(snapshot/name/'DONE.json', cfg['seal_sha256'][name])
                overlap(dict(local, path=snapshot/name/'games.zip'), folder, seal)
                duplicates.append(name)
                continue
            seeds = [s for s, _ in games]
            cfg['inputs'].append(name)
            cfg['shard_revisions'][name] = HEAD
            cfg['seal_sha256'][name] = record['seal']
            cfg['source_sha256'][name] = pins[i//50]
            cfg['seed_sha256'][name] = hashlib.sha256(json.dumps(seeds, separators=(',', ':')).encode()).hexdigest()
        if stream.next() is not None:
            raise ValueError('extra source members')
    out.mkdir(exist_ok=False)
    for name in cfg['inputs']:
        root = snapshot if name in previous else deposit
        (out/name).symlink_to((root/name).resolve(strict=True))
    with ExitStack() as stack:
        _, _, roles = inventory(out, cfg, stack)
        additions = {k: sum(n not in previous for n, _ in v) for k, v in roles.items()}
    report = dict(parent=snapshot_sha, proof=proof_sha, duplicates=duplicates, additions=additions)
    publish(out/'portable.json', lambda p: p.write_text(json.dumps(report)))
    publish(out/'inventory.json', lambda p: p.write_text(json.dumps(cfg, indent=2)))
    print(additions, len(duplicates), sha256(out/'inventory.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('snapshot', 'snapshot_sha', 'deposit', 'proof_sha', 'sidecars', 'out'):
        parser.add_argument(name, type=str if name.endswith('_sha') else Path)
    run(**vars(parser.parse_args()))
