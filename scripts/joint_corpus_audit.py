"""Reconcile a training snapshot with the 100k milestone and sealed 400k continuation."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import json

from scripts.joint_append import CONTINUATION_HEAD, CONTINUATION_SHA, MILESTONE, eligible
from scripts.joint_fit import BACKEND, inventory, publish, source_revision
from scripts.joint_suffix import SIZE, pinned


def reconcile(expected, actual):
    if not actual.keys() <= expected.keys():
        raise ValueError('unexpected or held-out shard')
    for i, rows in actual.items():
        if rows != expected[i]:
            raise ValueError(f'wrong game order, split or winner in shard {i}')
    missing = sorted(expected.keys() - actual.keys())
    included = [s for rows in actual.values() for s, _ in rows]
    dev = sum(s % 20 == 19 for s in included)
    return dict(train=len(included)-dev, dev=dev, missing_shards=missing,
                missing_games=sum(len(expected[i]) for i in missing))


def audit(snapshot, cfg, name, folder, digest):
    first, selected = (11000000, 100000) if name == 'milestone' else (11600000, 400000)
    limit = selected * 95 // 100
    doc = pinned(folder/'DONE.json', digest)
    shards = doc['shards']
    config = doc['config']
    if (doc['selected'] != selected or doc['completed'] < selected
            or doc['split'] != dict(train=[0, limit], test=[limit, selected-limit])
            or config['seeds'][0] != first or config['shard_games'] != SIZE
            or doc['identity']['engine_backend'] != 'cython'
            or sum(m['completed'] for m in shards) != doc['completed']
            or any(m['shard'] != i or not 0 <= m['completed'] <= m['attempts'] <= SIZE
                   for i, m in enumerate(shards))):
        raise ValueError('invalid corpus or split')
    if name == 'greedy' and (doc['config_sha256'] != CONTINUATION_SHA
                             or doc['identity']['source'] != dict(head=CONTINUATION_HEAD, dirty=False)):
        raise ValueError('wrong continuation producer')
    expected, actual = {}, {}
    remaining = limit
    for i, meta in enumerate(shards):
        if not remaining:
            break
        pin = meta['receipt_sha256']
        ref = pinned(folder/f'shard-{i:05d}.receipt.json', pin)
        games = ref['games']
        start = first+i*SIZE
        if (ref['config'] != config or ref['config_sha256'] != doc['config_sha256']
                or any(ref[k] != v for k, v in doc['identity'].items())
                or ref['shard'] != i or ref['data_sha256'] != meta['data_sha256']
                or meta['attempts'] != SIZE or [g['seed'] for g in games] != list(range(start, start+SIZE))
                or sum(g['exported'] for g in games) != meta['completed']
                or any(type(g['native_fallbacks']) is not int or g['native_fallbacks'] < 0
                       for g in games if g['exported'])):
            raise ValueError('invalid source receipt')
        rows = eligible(games, remaining)
        if rows:
            expected[i] = rows
        remaining -= min(remaining, meta['completed'])
    for key in cfg['inputs']:
        if not key.startswith(name+'-'):
            continue
        i = int(key.removeprefix(name+'-'))
        if i not in expected or key != f'{name}-{i}' or cfg['source_sha256'][key] != shards[i]['receipt_sha256']:
            raise ValueError('outside training prefix or unpinned shard')
        seal = pinned(snapshot/key/'DONE.json', cfg['seal_sha256'][key])
        actual[i] = [(g['seed'], g['winner']) for g in seal['outcomes']]
    return dict(corpus=digest, selected=selected, held_out=selected-limit,
                excluded_fallbacks=limit-sum(map(len, expected.values())), **reconcile(expected, actual))


def run(snapshot, pin, milestone, out, greedy=None, corpus_sha=None):
    rev = source_revision()
    cfg = pinned(snapshot/'inventory.json', pin)
    if (rev['dirty'] or BACKEND != 'cython' or bool(greedy) != bool(corpus_sha)
            or (cfg['dev_modulus'], cfg['dev_residue']) != (20, 19)):
        raise ValueError('invalid audit environment or inputs')
    with ExitStack() as stack:
        inventory(snapshot, cfg, stack)
    sources = dict(milestone=audit(snapshot, cfg, 'milestone', milestone, MILESTONE))
    if greedy:
        sources['greedy'] = audit(snapshot, cfg, 'greedy', greedy, corpus_sha)
    complete = bool(greedy) and all(not x['missing_shards'] for x in sources.values())
    report = dict(snapshot=pin, revision=rev, backend=BACKEND, sources=sources, complete=complete)
    publish(out, lambda p: p.write_text(json.dumps(report, indent=2)))
    print(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('pin')
    parser.add_argument('milestone', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--greedy', type=Path)
    parser.add_argument('--corpus-sha')
    run(**vars(parser.parse_args()))
