"""Read the T13 test split only after both matched checkpoints are sealed."""

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

import arch_bakeoff as ab
from artifact_guard import producer_provenance, publish
from t13_policy_data import decisions, records, training_indices
from train_value_v2 import file_sha256
from catan_ai.engine import BACKEND
from catan_ai.unified_graph import PHASES, collate_decisions
from catan_ai.unified_t13_policy import ARMS, load_model


def pick(run, arm, config, digest):
    seal = json.loads((run / 'DONE.json').read_text())
    trace = seal['trace']
    if (seal['arm'], seal['declaration_sha256'], len(trace)) != (arm, digest, config['train']['epochs']):
        raise ValueError(f'{arm}: training receipt does not match the declaration')
    if [row['epoch'] for row in trace] != list(range(1, config['train']['epochs'] + 1)):
        raise ValueError(f'{arm}: incomplete or misordered epoch inventory')
    valid = [row['validation']['objective'] for row in trace]
    if not np.isfinite(valid).all():
        raise ValueError(f'{arm}: invalid validation losses')
    epoch = int(np.argmin(valid)) + 1
    path = run / f'epoch-{epoch}.pt'
    if seal['checkpoint'] != path.name or file_sha256(path) != seal['checkpoint_sha256']:
        raise ValueError(f'{arm}: selected checkpoint differs from its receipt')
    return seal, path


def value_indices(record, stride):
    steps = (i for i, (_, move) in enumerate(record['actions']) if move['type'] == 'end_turn')
    return {step for k, step in enumerate(steps) if k % stride == record['seed'] % stride}


@torch.inference_mode()
def score_examples(models, examples, device, budget):
    batch = collate_decisions([example for _, example, _ in examples])
    args = [batch[key].to(device) for key in ('graph', 'history', 'actions', 'legal_mask')]
    target = batch['policy_target'].to(device).unsqueeze(1)
    result = []
    for model in models:
        policy, value = model(*args)
        # A stable tie break keeps authoritative engine order.
        ranked = torch.argsort(policy, dim=1, descending=True, stable=True)[:, :budget]
        top1 = ranked[:, :1].eq(target).any(1).cpu().numpy()
        topk = ranked.eq(target).any(1).cpu().numpy()
        result.append((value.softmax(-1)[:, 0].cpu().numpy(), top1, topk))
    return result


def read_shard(source, index, models, device, config):
    batch_size = config['train']['batch_size']
    budget = config['offline']['proposal_budget']
    batch, value_rows, policy_rows = [], [], []

    def flush():
        estimates = score_examples(models, batch, device, budget)
        for i, (seed, row, policy_sample) in enumerate(batch):
            labels = [(estimates[j][1][i], estimates[j][2][i]) for j in range(len(models))]
            if row['value_point']:
                value_rows.append((seed, row['value_target'] == 0, *(estimate[0][i] for estimate in estimates)))
            if policy_sample:
                eligible = row['policy_target'] != -100
                policy_rows.append((seed, PHASES.index(row['phase']), eligible, *labels[0], *labels[1]))
        batch.clear()

    for record in records(source, 'test', index, allow_test=True):
        policy = set(training_indices(record))
        value = value_indices(record, 3)
        for example in decisions(record, policy | value):
            batch.append((record['seed'], example, example['step'] in policy))
            if len(batch) == batch_size:
                flush()
    if batch:
        flush()
    return np.asarray(value_rows, np.float64), np.asarray(policy_rows, np.int64)


def weighted_auc(scores, labels, groups):
    """Return a rank-based AUC callable with one integer weight per game."""
    order = np.argsort(scores, kind='stable')
    ordered_scores = scores[order]
    labels = labels[order]
    groups = groups[order]
    starts = np.r_[0, 1 + np.flatnonzero(ordered_scores[1:] != ordered_scores[:-1])]

    def calculate(game_weights):
        weights = game_weights[groups]
        positives = np.add.reduceat(weights * labels, starts)
        negatives = np.add.reduceat(weights * (1 - labels), starts)
        denominator = positives.sum() * negatives.sum()
        if denominator == 0:
            raise ValueError('AUC requires both win and loss rows')
        return float(np.dot(positives, np.cumsum(negatives) - .5 * negatives) / denominator)

    return calculate


def intervals(values, policy, t12, config):
    start, count = config['test']
    options = config['offline']
    labels = values[:, 1].astype(np.int64)
    game = values[:, 0].astype(np.int64) - start
    auc = [weighted_auc(scores, labels, game) for scores in (t12, values[:, 2], values[:, 3])]
    eligible = policy[:, 2] == 1
    p_game = policy[eligible, 0] - start
    p_diff = np.bincount(p_game, weights=policy[eligible, 6] - policy[eligible, 4], minlength=count)
    p_count = np.bincount(p_game, minlength=count)
    rng = np.random.default_rng(options['bootstrap_seed'])
    unit = np.ones(count, np.int64)
    points = [f(unit) for f in auc]
    sampled = []
    for _ in range(options['bootstrap_repeats']):
        weights = np.bincount(rng.integers(count, size=count), minlength=count)
        reference = auc[0](weights)
        sampled.append((auc[1](weights) - reference, auc[2](weights) - reference,
                        np.dot(weights, p_diff) / np.dot(weights, p_count)))
    bounds = np.sort(sampled, axis=0)[int(options['alpha'] * len(sampled))]
    policy_point = p_diff.sum() / p_count.sum()
    return {
        'values': {arm: {'auc': points[i + 1], 'reference_auc': points[0], 'difference': points[i + 1] - points[0],
                         'lcb': float(bounds[i]), 'pass': bool(bounds[i] > options['auc_paired_lcb_min'])}
                   for i, arm in enumerate(ARMS)},
        'graph_top4': {'difference': policy_point, 'lcb': float(bounds[2]),
                       'pass': bool(policy_point >= options['graph_top4_point_min']
                                    and bounds[2] > options['graph_top4_paired_lcb_min'])},
    }


def coverage(policy):
    by_phase = {}
    for i, phase in enumerate(PHASES):
        rows = policy[policy[:, 1] == i]
        eligible = rows[rows[:, 2] == 1]
        by_phase[phase] = {
            'sampled': len(rows), 'labelled': len(eligible),
            **{arm: (None if not len(eligible) else {
                'top1': float(eligible[:, 3 + j * 2].mean()),
                'top4': float(eligible[:, 4 + j * 2].mean()),
            }) for j, arm in enumerate(ARMS)},
        }
    return by_phase


def gate(args):
    if BACKEND != 'cython':
        raise ValueError('rebuild held-out records through scripts/cython_run.py')
    started = monotonic()
    config = json.loads(args.declaration.read_text())
    digest = file_sha256(args.declaration)
    model_receipts = {}
    device = torch.device(args.device)
    models = []
    torch.set_num_threads(1)
    for arm in ARMS:
        receipt, checkpoint = pick(getattr(args, arm), arm, config, digest)
        model_receipts[arm] = receipt
        models.append(load_model(str(checkpoint), receipt['checkpoint_sha256'], arm, digest).to(device))
    if (model_receipts['flat']['cache_sha256'] != model_receipts['graph']['cache_sha256']
            or model_receipts['flat']['provenance'] != model_receipts['graph']['provenance']):
        raise ValueError('matched arms must share the exact training cache and producer')
    ref = config['reference']
    if file_sha256(args.reference_pt) != ref['pt_sha256'] or file_sha256(args.reference_gate) != ref['gate_sha256']:
        raise ValueError('T12 comparator or its gate differs from the declaration')
    reference_gate = json.loads(args.reference_gate.read_text())
    if not reference_gate['pass'] or reference_gate['model_sha256'] != ref['pt_sha256']:
        raise ValueError('T12 gate does not bind the declared passing checkpoint')
    checkpoint = torch.load(args.reference_pt, weights_only=False, map_location='cpu')
    net = ab.make_net(torch, 'tiles', ab.layout(), size=checkpoint.get('size'))
    net.load_state_dict(checkpoint['state'])
    net.to(device)
    seal_path = args.source / 'DONE.json'
    if file_sha256(seal_path) != config['t13_done_sha256']:
        raise ValueError('T13 source seal differs from the declaration')
    source = json.loads(seal_path.read_text())
    if source['config']['split']['test'] != config['test'] or source['config']['stride'] != 3:
        raise ValueError('held-out split or end-turn stride differs from the declaration')
    names = sorted(stem for stem in source['shards'] if stem.startswith('test-'))
    reference_arrays = hashlib.sha256(''.join(source['shards'][stem] for stem in names).encode()).hexdigest()
    if reference_arrays != reference_gate['parts']['t13']['test_arrays_sha256']:
        raise ValueError('T13 value rows differ from the reference gate')
    args.output.mkdir(parents=True, exist_ok=False)
    all_values, all_policy, reference_scores = [], [], []
    for i, stem in enumerate(names):
        values, policy = read_shard(args.source, i, models, device, config)
        path = args.source / f'{stem}.npz'
        if file_sha256(path) != source['shards'][stem]:
            raise ValueError(f'{stem}: value rows differ from the seal')
        with np.load(path, allow_pickle=False) as data:
            if not np.array_equal(data['game'], values[:, 0]) or not np.array_equal(data['y'], values[:, 1]):
                raise ValueError(f'{stem}: reconstructed value rows do not align with the sealed game/label order')
            scores, _ = ab.score(torch, net, 'tiles', data['x'], np.arange(len(values)),
                                 checkpoint['mean'].to(device), checkpoint['sd'].to(device), device)
        path = args.output / f'{stem}.npz'

        def write(tmp, v=values, p=policy, r=scores):
            with tmp.open('xb') as stream:
                np.savez_compressed(stream, value_rows=v, policy_rows=p, t12=r)

        publish(path, write)
        all_values.append(values)
        all_policy.append(policy)
        reference_scores.append(scores)
        print(json.dumps({'shard': stem, 'value_rows': len(values), 'policy_rows': len(policy)}), flush=True)
    values, policy, reference_scores = map(np.concatenate, (all_values, all_policy, reference_scores))
    if len(np.unique(values[:, 0])) != config['test'][1]:
        raise ValueError('incomplete held-out value game inventory')
    verdict = intervals(values, policy, reference_scores, config)
    result = {'declaration_sha256': digest, 't13_done_sha256': config['t13_done_sha256'],
              'arms': {arm: model_receipts[arm]['checkpoint_sha256'] for arm in ARMS},
              'reference': ref, 'value_rows': len(values), 'coverage': coverage(policy),
              'offline': verdict, 'latency': 'pending actual planner benchmark',
              'shards': {p.name: file_sha256(p) for p in sorted(args.output.glob('*.npz'))},
              'provenance': producer_provenance(), 'seconds': monotonic() - started}
    publish(args.output / 'DONE.json', lambda path: path.write_text(json.dumps(result, indent=2) + '\n'))
    print(json.dumps(verdict), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('source', 'flat', 'graph', 'reference-pt', 'reference-gate', 'declaration', 'output'):
        parser.add_argument(f'--{field}', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'mps'), default='mps')
    gate(parser.parse_args())


if __name__ == '__main__':
    main()
