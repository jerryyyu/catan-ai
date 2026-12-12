"""Bind a completed CatanRL milestone export to the draft value fine-tune."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from scripts.artifact_guard import publish, refuse_existing  # noqa: E402
from scripts.openhex_catanrl_corpus import corpus_usage  # noqa: E402
from scripts.train_value_v2 import expected_shards, iter_shards  # noqa: E402


def bind(corpus, value, out, draft, declaration, power_receipt):
    refuse_existing(out)
    config = json.loads(draft.read_bytes())
    expected = json.loads(declaration.read_bytes())
    raw_corpus = (corpus / 'DONE.json').read_bytes()
    raw_value = (value / 'DONE.json').read_bytes()
    manifest, done = json.loads(raw_corpus), json.loads(raw_value)
    usage = corpus_usage(manifest)
    pin = config['roots']['catanrl']['pin']
    power_bytes = power_receipt.read_bytes()
    power = json.loads(power_bytes)
    power_sha = hashlib.sha256(power_bytes).hexdigest()
    planned = config['power']
    if (power_sha != planned.get('planning_receipt_sha256') or power.get('kind') != 'catanrl-value-power-pilot-v1'
            or not power.get('passed') or not power.get('power', 0) >= .8
            or power.get('producer_config_sha256') != manifest['config_sha256']
            or power.get('test_games') != expected['split']['test'][1]
            or power.get('checkpoint_sha256', {}).get('t12s') != config['reference']['pt_sha256']
            or any(power.get(key) != planned[key] for key in ('alternative_effect', 'planning_sigma', 'power'))):
        raise ValueError('a passing measured power receipt under the declared design is required')
    if (pin['arrays_sha256'] != 'UNBOUND' or value.name != config['roots']['catanrl']['shards']
            or manifest['kind'] != 'openhex-catanrl-corpus-v1'
            or manifest.get('selection_kind') != 'early-training-prefix' or manifest['split'] != expected['split']
            or done['kind'] != 'openhex-catanrl-value-shards-v1' or done['config'] != expected
            or done.get('corpus_usage', usage) != usage
            or done['source']['dirty'] or done['corpus_sha256'] != hashlib.sha256(raw_corpus).hexdigest()
            or done['openhex'] != manifest['identity']['openhex'] or done['openhex']['commit'] != pin['openhex_commit']):
        raise ValueError('milestone corpus or export differs from the draft declaration')

    import numpy as np

    arrays = {}
    for split, (low, games) in sorted(expected['split'].items()):
        info = {}
        counts = np.zeros(games, dtype=np.int32)
        for chunk in iter_shards(value, split, info):
            if chunk['x'].ndim != 2 or chunk['x'].shape[1] != 1324:
                raise ValueError(f'{split}: unexpected tile model feature width')
            np.add.at(counts, chunk['game'] - low, 1)
        if np.any(counts != 4 * expected['turns_per_game']) or int(counts.sum()) != done['rows'][split]:
            raise ValueError(f'{split}: incomplete milestone game rows')
        arrays[split] = info['arrays_sha256']
    # The aggregate used by the trainer is over all NPZ hashes, in shard order.
    shard_hashes = done['shards']
    expected_names = {name for split in arrays for name in expected_shards(expected, split)}
    if set(shard_hashes) != expected_names:
        raise ValueError('milestone value shard inventory differs from the declaration')
    aggregate = hashlib.sha256(''.join(shard_hashes[k] for k in sorted(shard_hashes)).encode()).hexdigest()
    if aggregate != done['arrays_sha256'] or (value / 'DONE.json').read_bytes() != raw_value:
        raise ValueError('milestone export changed or has an invalid aggregate manifest')
    if (corpus / 'DONE.json').read_bytes() != raw_corpus:
        raise ValueError('milestone corpus changed while binding the value export')

    pin['arrays_sha256'] = aggregate
    config['dataset_binding'] = {
        'corpus_usage': usage,
        'power_receipt_sha256': power_sha,
        'value_done_sha256': hashlib.sha256(raw_value).hexdigest(),
        'corpus_done_sha256': hashlib.sha256(raw_corpus).hexdigest(),
        'split_arrays_sha256': arrays,
    }
    config['stage'] = 'data and measured offline design bound'
    config.pop('launch', None)
    publish(out, lambda path: path.write_text(json.dumps(config, indent=2) + '\n'))
    return config['dataset_binding']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus', 'value', 'out', 'power-receipt'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    experiments = ROOT / 'experiments'
    binding = bind(args.corpus, args.value, args.out, experiments / 'value-catanrl-100k.json',
                   experiments / 'value-data-catanrl-100k.json', args.power_receipt)
    print(json.dumps(binding, indent=2))


if __name__ == '__main__':
    main()
