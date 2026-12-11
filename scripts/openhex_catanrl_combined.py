"""Verify and describe one CatanRL corpus across two independently sealed producers."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from scripts.artifact_guard import publish, refuse_existing  # noqa: E402
from scripts.openhex_catanrl_value_rows import jobs  # noqa: E402


EXPECTED = ((95_000, 5_000), (380_000, 20_000))


def read_source(corpus, config, counts, *, early):
    path = corpus / 'DONE.json'
    receipt = path.read_bytes()
    manifest = json.loads(receipt)
    raw = config.read_bytes()
    declared = json.loads(raw)
    train, test = counts
    if (manifest['kind'] != 'openhex-catanrl-corpus-v1'
            or manifest['config'] != declared or manifest['config_sha256'] != sha256(raw).hexdigest()
            or manifest['split'] != {'train': [0, train], 'test': [train, test]}
            or manifest['selected'] != train + test
            or (manifest.get('selection_kind') == 'early-training-prefix') != early
            or declared['status'] != 'ready'):
        raise ValueError('corpus split or producer declaration differs from the handoff')
    return manifest, receipt


def certify(prefix, continuation, out, *, expected=EXPECTED):
    refuse_existing(out)
    sources = (prefix, continuation)
    checked = [
        read_source(corpus, config, counts, early=(i == 0))
        for i, ((corpus, _, config), counts) in enumerate(zip(sources, expected, strict=True))
    ]
    old, new = [manifest for manifest, _ in checked]
    one, two = old['identity'], new['identity']
    if one['openhex'] != two['openhex'] or any(p['engine_backend'] != 'cython' for p in (one, two)):
        raise ValueError('the two corpora do not use the same authoritative OpenHex engine on Cython')
    core = {'variant', 'graph_kernel'}
    if ({k: v for k, v in one['comparator'].items() if k not in core}
            != {k: v for k, v in two['comparator'].items() if k not in core}
            or one['comparator'].get('variant') != 'openhex-v1-tight-batch'
            or two['comparator'].get('variant') != 'openhex-v1-native-graph'
            or not two['comparator'].get('graph_kernel')
            or two['comparator']['graph_kernel'] != new['config'].get('graph_kernel')):
        raise ValueError('the continuation changes the v1 rules, released checkpoint or kernel pin')

    old_first, old_count = old['config']['seeds']
    new_first, new_count = new['config']['seeds']
    if min(old_count, new_count) <= 0 or new_first < old_first + old_count:
        raise ValueError('the continuation overlaps the original reserved seeds')

    parts = []
    roles = ('milestone_validation', 'final_test')
    for (corpus, raw_shards, _), (manifest, raw), role in zip(sources, checked, roles, strict=True):
        count = sum(1 for _record, _replay in jobs(corpus, raw_shards, manifest))
        if count != manifest['selected'] or (corpus / 'DONE.json').read_bytes() != raw:
            raise ValueError('verified game inventory differs from its sealed corpus')
        parts.append({
            'corpus': str(corpus.resolve()), 'shards': str(raw_shards.resolve()),
            'done_sha256': sha256(raw).hexdigest(), 'index_sha256': manifest['index_sha256'],
            'config_sha256': manifest['config_sha256'], 'producer': manifest['identity'],
            'roles': {'train': manifest['split']['train'], role: manifest['split']['test']},
            'games': count,
        })

    report = {
        'kind': 'openhex-catanrl-combined-corpus-v1',
        'selected': sum(p['games'] for p in parts),
        'counts': {'train': expected[0][0] + expected[1][0],
                   'milestone_validation': expected[0][1], 'final_test': expected[1][1]},
        'parts': parts,
    }
    publish(out, lambda path: path.write_text(json.dumps(report, indent=2) + '\n'))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('prefix', 'prefix-shards', 'continuation', 'continuation-shards', 'continuation-config', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    prefix_config = ROOT / 'experiments/openhex-catanrl-selfplay-500k-v1.json'
    result = certify((args.prefix, args.prefix_shards, prefix_config),
                     (args.continuation, args.continuation_shards, args.continuation_config), args.out)
    print(json.dumps(result['counts'], indent=2))


if __name__ == '__main__':
    main()
