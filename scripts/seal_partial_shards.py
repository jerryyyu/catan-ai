"""Seal the completed shards of an interrupted scripts/direct_shards.py run as their own root (value-data-t14a.json).

A direct_shards run writes each shard (npz, sidecar, gzip move record) whole and only writes DONE.json at the end,
so a crash leaves complete shards that ``value_arms.check_roots`` refuses. The partial declaration names the crashed
directory and pins every sidecar it seals (``partial_of.sidecar_sha256``). This script, without playing or encoding
anything and without writing to the source directory:

1. refuses unless the source shards are exactly the pinned sidecars, each sidecar's split, seed block, bot identity,
   outcomes digest, move-record digest and npz digest agree, and no game is truncated;
2. links (or copies, across filesystems) each shard's three files into a new directory, refusing an existing one;
3. writes DONE.json in the form direct_shards.py would have: the partial declaration as ``config`` (so
   ``check_roots`` binds it), the shard, outcome and move-record digests, the bot identity, and ``partial_of`` with
   ``sealed_after_the_fact`` true.

    seal_partial_shards.py --config experiments/value-data-t14a.json --runs ~/catan-rank/runs
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from artifact_guard import producer_provenance  # noqa: E402
from direct_shards import canonical_sha  # noqa: E402
from train_value_v2 import expected_shards  # noqa: E402


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def verify(decl, source):
    """{stem: sidecar} for every pinned shard of ``source``; raises on any disagreement."""
    part = decl['partial_of']
    expected = expected_shards(decl, 'train')
    if set(decl['split']) != {'train'} or sorted(expected) != sorted(part['sidecar_sha256']):
        raise ValueError('the partial declaration must pin exactly the train shards its split names')
    found = sorted(p.stem for p in source.glob('train-*.npz'))
    if found != sorted(expected):
        raise ValueError(f'{source}: train shards {found} are not the pinned {sorted(expected)}')
    out = {}
    for stem, seeds in sorted(expected.items()):
        sidecar = source / f'{stem}.json'
        if file_sha256(sidecar) != part['sidecar_sha256'][stem]:
            raise ValueError(f'{stem}: sidecar differs from its pin')
        meta = json.loads(sidecar.read_text())
        actions = source / f'{stem}.actions.jsonl.gz'
        if (meta.get('split') != 'train' or meta.get('seeds') != seeds or meta.get('truncated_games')
                or meta.get('bot_identity') != part['bot_identity']
                or meta.get('action_record_schema') != decl['action_record_schema']
                or meta.get('actions_file') != actions.name
                or canonical_sha(meta.get('outcomes')) != meta.get('outcomes_sha256')
                or len(meta['outcomes']) != seeds[1] - seeds[0] + 1):
            raise ValueError(f'{stem}: sidecar disagrees with the partial declaration')
        if file_sha256(actions) != meta['actions_sha256']:
            raise ValueError(f'{stem}: move record differs from its sidecar')
        if file_sha256(source / f'{stem}.npz') != meta['npz_sha256']:
            raise ValueError(f'{stem}: npz differs from its sidecar')
        out[stem] = meta
    return out


def place(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def seal(config, runs):
    decl = json.loads(Path(config).read_text())
    source = Path(runs) / decl['partial_of']['shards']
    out = Path(runs) / f'{decl["name"]}-shards'
    metas = verify(decl, source)
    out.mkdir(parents=False, exist_ok=False)
    for stem in metas:
        for suffix in ('.npz', '.json', '.actions.jsonl.gz'):
            place(source / f'{stem}{suffix}', out / f'{stem}{suffix}')
    done = {'config': decl, 'config_sha256': canonical_sha(decl), **decl['partial_of']['bot_identity'],
            'bot_identity': decl['partial_of']['bot_identity'],
            'shards': {stem: m['npz_sha256'] for stem, m in metas.items()},
            'shard_outcomes_sha256': {stem: m['outcomes_sha256'] for stem, m in metas.items()},
            'shard_actions_sha256': {stem: m['actions_sha256'] for stem, m in metas.items()},
            'truncated_games': [], 'rows': sum(m['rows'] for m in metas.values()),
            'action_record': {'schema': decl['action_record_schema']},
            'partial_of': decl['partial_of'], 'sealed_after_the_fact': True,
            'declaration_sha256': file_sha256(config), 'provenance': producer_provenance()}
    with (out / 'DONE.json').open('x') as stream:
        json.dump(done, stream)
    return out, done


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--runs', type=Path, required=True)
    args = parser.parse_args(argv)
    out, done = seal(args.config, args.runs)
    print(json.dumps({'out': str(out), 'shards': len(done['shards']), 'rows': done['rows']}))


if __name__ == '__main__':
    main()
