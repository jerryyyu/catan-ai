"""Verify the final CatanRL data splits for either producer handoff outcome."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from scripts.artifact_guard import publish, refuse_existing  # noqa: E402
from scripts.openhex_catanrl_corpus import MILESTONE_SPLIT  # noqa: E402
from scripts.openhex_catanrl_value_rows import jobs  # noqa: E402


EXPECTED = (MILESTONE_SPLIT, (380_000, 20_000))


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
    pins = ('graph_kernel', 'residual_kernel', 'local_critic_sha256')
    core = {'variant', *pins}
    if ({k: v for k, v in one['comparator'].items() if k not in core}
            != {k: v for k, v in two['comparator'].items() if k not in core}
            or one['comparator'].get('variant') != 'openhex-v1-tight-batch'
            or two['comparator'].get('variant') not in ('openhex-v1-native-graph', 'openhex-v1-fused-residual')
            or not two['comparator'].get('graph_kernel')
            or any(two['comparator'].get(key) != new['config'].get(key) for key in pins)
            or (two['comparator']['variant'] == 'openhex-v1-fused-residual') != bool(two['comparator'].get('residual_kernel'))):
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


def certify_original(prefix, full, out, *, expected=EXPECTED):
    """Keep the milestone validation games excluded if the original producer finishes the corpus."""
    refuse_existing(out)
    (early_train, milestone), (later_train, final) = expected
    prefix_dir, prefix_shards, config = prefix
    full_dir, full_shards, full_config = full
    early, early_raw = read_source(prefix_dir, config, (early_train, milestone), early=True)
    train_end = early_train + milestone + later_train
    whole, whole_raw = read_source(full_dir, full_config, (train_end, final), early=False)
    if (early['config_sha256'] != whole['config_sha256'] or early['identity'] != whole['identity']
            or whole['identity']['engine_backend'] != 'cython'
            or whole['identity']['comparator'].get('variant') != 'openhex-v1-tight-batch'):
        raise ValueError('the full corpus does not belong to the original producer')

    with closing(jobs(prefix_dir, prefix_shards, early)) as early_games:
        for i, (record, _) in enumerate(jobs(full_dir, full_shards, whole)):
            if i < early['selected']:
                selected, _ = next(early_games)
                if dict(selected, split='train') != record:
                    raise ValueError(f'game index {i}: milestone is not the original producer prefix')
        if next(early_games, None) is not None:
            raise ValueError('the full corpus ends before the milestone prefix')
    if ((prefix_dir / 'DONE.json').read_bytes() != early_raw
            or (full_dir / 'DONE.json').read_bytes() != whole_raw):
        raise ValueError('an input manifest changed during verification')

    report = {
        'kind': 'openhex-catanrl-original-corpus-splits-v1',
        'selected': whole['selected'],
        'counts': {'train': early_train + later_train, 'milestone_validation': milestone, 'final_test': final},
        'corpus': str(full_dir.resolve()), 'shards': str(full_shards.resolve()),
        'done_sha256': sha256(whole_raw).hexdigest(), 'index_sha256': whole['index_sha256'],
        'config_sha256': whole['config_sha256'], 'producer': whole['identity'],
        'milestone_done_sha256': sha256(early_raw).hexdigest(), 'milestone_index_sha256': early['index_sha256'],
        'roles': {
            'train': [[0, early_train], [early_train + milestone, later_train]],
            'milestone_validation': [early_train, milestone],
            'final_test': [train_end, final],
        },
    }
    publish(out, lambda path: path.write_text(json.dumps(report, indent=2) + '\n'))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('prefix', 'prefix-shards', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--continuation', type=Path)
    mode.add_argument('--original-full', type=Path)
    for name in ('continuation-shards', 'continuation-config', 'original-shards'):
        parser.add_argument(f'--{name}', type=Path)
    args = parser.parse_args()
    prefix_config = ROOT / 'experiments/openhex-catanrl-selfplay-500k-v1.json'
    prefix = (args.prefix, args.prefix_shards, prefix_config)
    if args.original_full:
        if not args.original_shards or args.continuation_shards or args.continuation_config:
            parser.error('--original-full requires --original-shards')
        result = certify_original(prefix, (args.original_full, args.original_shards, prefix_config), args.out)
    else:
        if not args.continuation_shards or not args.continuation_config or args.original_shards:
            parser.error('--continuation requires --continuation-shards and --continuation-config')
        result = certify(prefix, (args.continuation, args.continuation_shards, args.continuation_config), args.out)
    print(json.dumps(result['counts'], indent=2))


if __name__ == '__main__':
    main()
