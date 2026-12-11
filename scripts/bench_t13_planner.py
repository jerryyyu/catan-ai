"""Time the full experimental policy on a fixed sample of recorded training decisions."""

import argparse
from itertools import islice
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from artifact_guard import producer_provenance, publish
from gate_t13_graph import pick
from t13_policy_data import records
from train_value_v2 import file_sha256
from catan_ai.bots import make_policy
from catan_ai.engine import BACKEND, Game
from catan_ai.observation import Observation
from catan_ai.unified_t13_policy import ARMS, PREFIX

TRAIN_GAMES = 16
DECISION_STRIDE = 5
CONTROL = 'planner_pv2_tiles_va_p1_oh_et'


def trace(games, name):
    samples, work = [], {}
    for record in games:
        seed = record['seed']
        game = Game.new(record['players'], seed)
        bots = [make_policy(name, seed * 4 + seat) for seat in range(4)]
        for step, (seat, action) in enumerate(record['actions']):
            if seat != game.current or game.winner is not None:
                raise ValueError(f'{seed}: invalid recorded actor at step {step}')
            if step % DECISION_STRIDE == seed % DECISION_STRIDE:
                # Benchmark the same normal entry point as the engine client.
                start = perf_counter()
                view = Observation.for_policy(game, seat, bots[seat])
                picked = bots[seat].choose(view, seat)
                elapsed = perf_counter() - start
                if picked.get('type') == 'offer_trade':
                    game.clone().apply(seat, picked)
                elif picked not in view.actions:
                    raise ValueError(f'{name} returned an illegal action at seed {seed}, step {step}')
                samples.append({'seed': seed, 'step': step, 'phase': view.phase, 'seconds': elapsed})
            game.apply(seat, action)
        if (game.winner, game.turn) != (record['winner'], record['turns']):
            raise ValueError(f'{seed}: recorded outcome differs from replay')
        for bot in bots:
            for key, count in bot.stats.items():
                work[key] = work.get(key, 0) + count
    return samples, work


def summarize(rows, work):
    values = [row['seconds'] for row in rows]
    actions = [row['seconds'] for row in rows if row['phase'] == 'actions']
    return {'decisions': len(values), 'action_decisions': len(actions), 'p50': float(np.median(values)),
            'p95': float(np.quantile(values, .95)), 'max': max(values),
            'actions_p95': float(np.quantile(actions, .95)), 'work': work}


def benchmark(args):
    if BACKEND != 'cython':
        raise ValueError('benchmark through scripts/cython_run.py')
    config = json.loads(args.declaration.read_text())
    digest = file_sha256(args.declaration)
    if file_sha256(args.source / 'DONE.json') != config['t13_done_sha256']:
        raise ValueError('benchmark training records do not match the pinned seal')
    models = {arm: pick(getattr(args, arm), arm, config, digest) for arm in ARMS}
    if len({receipt['cache_sha256'] for receipt, _ in models.values()}) != 1:
        raise ValueError('latency comparison requires matched training cache')
    samples = list(islice(records(args.source, 'train', 0), TRAIN_GAMES))
    if len(samples) != TRAIN_GAMES or any(record['winner'] is None for record in samples):
        raise ValueError('incomplete latency sample')
    torch.set_num_threads(1)
    traces = {}
    summary = {}
    names = (CONTROL, *ARMS)
    for arm in names:
        if arm in models:
            receipt, path = models[arm]
            os.environ['CATAN_UNIFIED_T13_MODEL'] = str(path)
            os.environ['CATAN_UNIFIED_T13_SHA256'] = receipt['checkpoint_sha256']
        rows, work = trace(samples, PREFIX + arm if arm in models else arm)
        traces[arm], summary[arm] = rows, summarize(rows, work)
    bound = config['offline']['max_p95_decision_seconds']
    result = {'declaration_sha256': digest, 'models': {a: r['checkpoint_sha256'] for a, (r, _) in models.items()},
              'train_seeds': [record['seed'] for record in samples], 'stride': DECISION_STRIDE, 'torch_threads': 1,
              'summary': summary, 'pass': {arm: summary[arm]['p95'] <= bound for arm in ARMS},
              'samples': traces, 'provenance': producer_provenance()}
    publish(args.output, lambda path: path.write_text(json.dumps(result, indent=2) + '\n'))
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('source', 'flat', 'graph', 'declaration', 'output'):
        parser.add_argument(f'--{field}', type=Path, required=True)
    benchmark(parser.parse_args())


if __name__ == '__main__':
    main()
