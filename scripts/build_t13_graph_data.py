"""Prepare a replay-derived policy/value cache from the sealed T13 training split."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import monotonic

import numpy as np

from artifact_guard import producer_provenance, publish
from train_value_v2 import file_sha256
from t13_policy_data import decisions, records, training_indices
from catan_ai.engine import BACKEND
from catan_ai.unified_graph import FEATURES, GLOBAL, HISTORY, PHASES


def materialize(task):
    source, output, index, shard_games, deadline = task
    rows = shard_games * 4
    graph = np.empty((rows, GLOBAL + 1, FEATURES), np.float16)
    after = np.zeros_like(graph)
    history = np.empty((rows, HISTORY), np.int16)
    # seed, action target, relative winner, phase, is-value-point, has-afterstate
    labels = np.empty((rows, 6), np.int32)
    choices = []
    offsets = [0]
    size = games = truncated = 0
    first_seed = None
    for record in records(source, 'train', index):
        if monotonic() >= deadline:
            raise TimeoutError('declared extraction budget exhausted; refusing to seal')
        seed = record['seed']
        first_seed = seed if first_seed is None else first_seed
        games += 1
        truncated += record['winner'] is None
        for example in decisions(record, training_indices(record), afterstates=True):
            inputs = example['inputs']
            graph[size], history[size] = inputs['graph'], inputs['history']
            has_afterstate = 'afterstate' in example
            if has_afterstate:
                after[size] = example['afterstate']
            labels[size] = (seed, example['policy_target'], example['value_target'],
                            PHASES.index(example['phase']), example['value_point'], has_afterstate)
            choices.extend(inputs['actions'])
            offsets.append(len(choices))
            size += 1
    stem = f'train-{index:04d}'
    path = output / f'{stem}.npz'

    def write(tmp):
        with tmp.open('xb') as stream:
            np.savez_compressed(stream, graph=graph[:size], after=after[:size], history=history[:size],
                                labels=labels[:size], offsets=np.asarray(offsets, np.int64),
                                actions=np.asarray(choices, np.int16).reshape(-1, 5))

    publish(path, write)
    return stem, {'rows': size, 'games': games, 'truncations': truncated,
                  'first_seed': first_seed, 'sha256': file_sha256(path)}


def build(source, output, declaration, workers):
    if BACKEND != 'cython':
        raise ValueError('build the dataset through scripts/cython_run.py')
    config = json.loads(declaration.read_text())
    manifest = source / 'DONE.json'
    if file_sha256(manifest) != config['t13_done_sha256']:
        raise ValueError('T13 source seal differs from the declaration')
    seal = json.loads(manifest.read_text())
    start, count = seal['config']['split']['train']
    if [start, count] != config['source_train']:
        raise ValueError('T13 training block differs from the declaration')
    shard_games = seal['config']['shard_games']
    num_shards = (count + shard_games - 1) // shard_games
    if workers != config['extraction']['workers']:
        raise ValueError('worker count differs from declaration')
    provenance = producer_provenance()
    output.mkdir(parents=True, exist_ok=False)
    started = monotonic()
    deadline = started + config['extraction']['max_seconds']
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = ((source, output, index, shard_games, deadline) for index in range(num_shards))
        inventory = {}
        for stem, result in pool.map(materialize, tasks, chunksize=1):
            inventory[stem] = result
            print(json.dumps({'shard': stem, **result}), flush=True)
    if monotonic() >= deadline:
        raise TimeoutError('declared extraction budget exhausted; refusing to seal')
    if sum(row['games'] for row in inventory.values()) != count:
        raise ValueError('incomplete training game inventory')
    if producer_provenance()['source_files'] != provenance['source_files']:
        raise ValueError('extractor source changed during production')
    receipt = {'schema': 1, 'declaration_sha256': file_sha256(declaration),
               'source_sha256': config['t13_done_sha256'], 'source_train': [start, count],
               'source_test': seal['config']['split']['test'], 'workers': workers,
               'shards': inventory,
               'rows': sum(row['rows'] for row in inventory.values()),
               'truncations': sum(row['truncations'] for row in inventory.values()),
               'seconds': monotonic() - started, 'provenance': provenance}
    publish(output / 'DONE.json', lambda path: path.write_text(json.dumps(receipt, indent=2) + '\n'))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--declaration', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    build(args.source, args.output, args.declaration, args.workers)


if __name__ == '__main__':
    main()
