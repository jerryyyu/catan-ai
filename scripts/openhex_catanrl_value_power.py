"""Measure a pre-training paired AUC variance proxy on sealed CatanRL games."""

import argparse
import json
from pathlib import Path
from statistics import NormalDist, stdev
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src'), str(ROOT / 'scripts')]

from scripts.artifact_guard import publish, refuse_existing, sha256  # noqa: E402
from scripts.train_value_v2 import shards  # noqa: E402
from tools.openhex.arena import source_revision  # noqa: E402
import value_arms as va  # noqa: E402


PILOT_SPLIT = {'train': [0, 1000], 'test': [1000, 24]}
T9_SHA256 = 'db4bc28e01b37dd74f963ff3b8cddd7789a0f22e8ace1a0bc73f99541cc60c12'


def measure(corpus, value, runs, cfg):
    import numpy as np
    import torch

    source = source_revision()
    producer = json.loads((corpus / 'DONE.json').read_bytes())
    data = json.loads((value / 'DONE.json').read_bytes())
    if (source['dirty'] or producer.get('selection_kind') != 'early-training-prefix'
            or producer['split'] != PILOT_SPLIT or data['config']['split'] != PILOT_SPLIT
            or data['config'].get('turns_per_game') != 2
            or data['corpus_sha256'] != sha256(corpus / 'DONE.json')):
        raise ValueError('expected the verified first 1,024 CatanRL games')
    roots = [shards(value, split) for split in ('train', 'test')]
    rows = {key: np.concatenate([root[key] for root in roots]) for key in ('x', 'y', 'game')}
    games, counts = np.unique(rows['game'], return_counts=True)
    if not np.array_equal(games, np.arange(1024)) or np.any(counts != 8):
        raise ValueError('expected eight sampled rows in each of the 1,024 games')

    torch.set_num_threads(1)
    device = torch.device('cpu')
    board = va.ab.layout()
    predictions, pins = [], {}
    for name, path, digest in (
        ('t9', runs / 'value-arms-v1/t9.pt', T9_SHA256),
        ('t12s', runs / cfg['reference']['pt'], cfg['reference']['pt_sha256']),
    ):
        if sha256(path) != digest:
            raise ValueError(f'{name}: unpinned checkpoint')
        saved = torch.load(path, weights_only=False, map_location='cpu')
        net = va.ab.make_net(torch, 'tiles', board, size=saved.get('size'),
                             phase='phase_vec' in saved['state'])
        net.load_state_dict(saved['state'])
        net.eval()
        with torch.inference_mode():
            prediction, _ = va.ab.score(torch, net, 'tiles', rows['x'], np.arange(len(rows['y'])),
                                        saved['mean'], saved['sd'], device)
        predictions.append(prediction)
        pins[name] = digest

    t9, t12s = predictions
    y = rows['y']
    grouped = np.argsort(rows['game'], kind='stable').reshape(len(games), 8)
    rng = np.random.default_rng(31)
    observe = []
    for _ in range(1000):
        choice = grouped[rng.integers(len(games), size=len(games))].ravel()
        observe.append(va.ab.fast_auc(t12s[choice], y[choice]) - va.ab.fast_auc(t9[choice], y[choice]))
    sigma = stdev(observe)
    if not 0 < sigma < 1:
        raise ValueError('invalid measured planning sigma')
    alternative = cfg['power']['alternative_effect']
    power = NormalDist().cdf(alternative / sigma - NormalDist().inv_cdf(.99))
    return {
        'kind': 'catanrl-value-power-pilot-v1', 'source': source,
        'corpus_sha256': sha256(corpus / 'DONE.json'), 'export_sha256': sha256(value / 'DONE.json'),
        'producer_config_sha256': producer['config_sha256'],
        'games': len(games), 'rows': len(y), 'test_games': 5000, 'seed': 31, 'resamples': 1000,
        'checkpoint_sha256': pins, 'auc_t9': va.ab.fast_auc(t9, y), 'auc_t12s': va.ab.fast_auc(t12s, y),
        'planning_sigma': sigma, 'alternative_effect': alternative, 'power': power, 'passed': power >= .8,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus', 'value', 'runs', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    refuse_existing(args.out)
    cfg = json.loads((ROOT / 'experiments/value-catanrl-100k.json').read_bytes())
    raw = json.dumps(measure(args.corpus, args.value, args.runs, cfg), indent=2) + '\n'
    publish(args.out, lambda path: path.write_text(raw))
    print(raw, end='')


if __name__ == '__main__':
    main()
