"""Merge the verified Ultra T13 prefix with a pinned Mini snapshot."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

from scripts.artifact_guard import publish, sha256
from scripts.joint_fit import inventory
from scripts.joint_portable import overlap
from scripts.joint_suffix import pinned
from scripts.joint_t13_reverse import ORDER, PARITY, REV, SEAL, WORKERS, validate
from scripts.t13_policy_data import _canonical_sha


def prefix(proof, last):
    if last not in ORDER:
        raise ValueError('unexpected endpoint')
    indices = ORDER[:ORDER.index(last)+1]
    if (proof['script'] != sha256(Path(__file__).with_name('joint_t13_reverse.py'))
            or proof['revision'] != REV or proof['source'] != SEAL or proof['workers'] != WORKERS
            or proof['parity'] != list(PARITY) or list(proof['shards']) != list(map(str, indices))):
        raise ValueError('unexpected T13 proof')
    return indices


def run(snapshot, snapshot_sha, source, cache, last, proof_sha, out):
    cfg = pinned(snapshot/'inventory.json', snapshot_sha)
    manifest = pinned(source/'DONE.json', SEAL)
    proof = pinned(cache/f'verified-{last}.json', proof_sha)
    previous = set(cfg['inputs'])
    if cfg['dev_modulus'] != 20 or cfg['dev_residue'] != 19:
        raise ValueError('unexpected DEV split')
    duplicates = []
    for i in prefix(proof, last):
        name = f't13-{i}'
        key = f'train-{i:04d}'
        meta = json.loads((source/f'{key}.json').read_bytes())
        if _canonical_sha(meta['outcomes']) != manifest['shard_outcomes_sha256'][key]:
            raise ValueError('wrong T13 outcomes')
        ref = proof['shards'][str(i)]
        folder = cache/name
        seal = pinned(folder/'DONE.json', ref['seal'])
        seeds = validate(i, meta, seal)
        if len(seeds) != ref['games'] or not seeds or sha256(folder/'games.zip') != seal['archive_sha256']:
            raise ValueError('wrong T13 archive')
        if name in previous:
            local = pinned(snapshot/name/'DONE.json', cfg['seal_sha256'][name])
            overlap(dict(local, path=snapshot/name/'games.zip'), folder, seal)
            duplicates.append(name)
            continue
        cfg['inputs'].append(name)
        cfg['shard_revisions'][name] = REV['head']
        cfg['source_sha256'][name] = SEAL
        cfg['seal_sha256'][name] = ref['seal']
        cfg['seed_sha256'][name] = hashlib.sha256(json.dumps(seeds, separators=(',', ':')).encode()).hexdigest()
    out.mkdir(exist_ok=False)
    for name in cfg['inputs']:
        (out/name).symlink_to(((snapshot if name in previous else cache)/name).resolve(strict=True))
    with ExitStack() as stack:
        _, _, roles = inventory(out, cfg, stack)
        additions = {k: sum(n not in previous for n, _ in v) for k, v in roles.items()}
    report = dict(parent=snapshot_sha, proof=proof_sha, last=last, duplicates=duplicates, additions=additions)
    publish(out/'t13.json', lambda p: p.write_text(json.dumps(report)))
    publish(out/'inventory.json', lambda p: p.write_text(json.dumps(cfg, indent=2)))
    print(report, sha256(out/'inventory.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('snapshot', 'snapshot_sha', 'source', 'cache', 'last', 'proof_sha', 'out'):
        parser.add_argument(name, type=int if name == 'last' else str if name.endswith('_sha') else Path)
    run(**vars(parser.parse_args()))
