"""Train the two predeclared T13 policy/value encoders from the same sealed cache."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from artifact_guard import producer_provenance, publish
from t13_policy_data import board_layout
from train_value_v2 import file_sha256
from catan_ai.unified_graph import GLOBAL, GraphPolicyValue


def batch_from_arrays(arrays, indices, device):
    starts = arrays['offsets'][indices]
    counts = arrays['offsets'][indices + 1] - starts
    slots = np.arange(max(1, counts.max()))
    mask = slots[None, :] < counts[:, None]
    actions = np.zeros((*mask.shape, 5), np.int16)
    actions[mask] = arrays['actions'][(starts[:, None] + slots)[mask]]
    labels = arrays['labels'][indices]
    keep = np.flatnonzero(labels[:, 5])
    return {
        'graph': torch.from_numpy(arrays['graph'][indices]).to(device, torch.float32),
        'history': torch.from_numpy(arrays['history'][indices]).to(device, torch.long),
        'actions': torch.from_numpy(actions).to(device, torch.long),
        'mask': torch.from_numpy(mask).to(device),
        'policy_target': torch.from_numpy(labels[:, 1]).to(device, torch.long),
        'value_target': torch.from_numpy(labels[:, 2]).to(device, torch.long),
        'keep': torch.from_numpy(keep).to(device),
        'after': torch.from_numpy(arrays['after'][indices[keep]]).to(device, torch.float32),
        'policy_count': int(np.count_nonzero(labels[:, 1] != -100)),
        'after_count': len(keep),
    }


def losses(model, batch):
    graph = batch['graph']
    tokens = model.encode(graph, batch['history'])
    policy = model.policy_logits(tokens, batch['actions'], batch['mask'])
    target = batch['value_target']
    value = model.value(tokens[:, GLOBAL])
    root_loss = F.cross_entropy(value, target, reduction='sum')
    policy_loss = F.cross_entropy(policy, batch['policy_target'], reduction='sum')
    after_loss = root_loss.new_zeros(())
    if batch['after_count']:
        keep = batch['keep']
        leaf = model.plan_values(tokens[keep], graph[keep], batch['after'].unsqueeze(1)).squeeze(1)
        after_loss = F.cross_entropy(leaf, target[keep], reduction='sum')
    return policy_loss, root_loss, after_loss


def epoch(model, data, inventory, split, recipe, rng, deadline, optimizer=None):
    model.train(optimizer is not None)
    start, count = split
    order = sorted(inventory)
    if optimizer is not None:
        order = rng.permutation(order)
    total = np.zeros(3, np.float64)
    denominators = np.zeros(3, np.int64)
    for name in order:
        path = data / f'{name}.npz'
        if file_sha256(path) != inventory[name]['sha256']:
            raise ValueError(f'{name}: cache shard changed')
        with np.load(path, allow_pickle=False) as loaded:
            seeds = loaded['labels'][:, 0]
            indices = np.flatnonzero((seeds >= start) & (seeds < start + count))
            if not len(indices):
                continue
            arrays = dict(loaded)
        if optimizer is not None:
            rng.shuffle(indices)
        for offset in range(0, len(indices), recipe['batch_size']):
            if monotonic() >= deadline:
                raise TimeoutError('declared training budget exhausted; no verdict')
            part = indices[offset:offset + recipe['batch_size']]
            batch = batch_from_arrays(arrays, part, recipe['device'])
            counts = [batch['policy_count'], len(part), batch['after_count']]
            with torch.set_grad_enabled(optimizer is not None):
                terms = losses(model, batch)
                objective = (terms[0] / max(1, counts[0]) + terms[1] / counts[1]
                             + recipe['afterstate_loss_weight'] * terms[2] / max(1, counts[2]))
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                    objective.backward()
                    optimizer.step()
            total += torch.stack([term.detach() for term in terms]).cpu().numpy()
            denominators += counts
    if np.any(denominators == 0) or not np.isfinite(total).all():
        raise ValueError(f'missing or invalid loss components for split {split}')
    average = (total / denominators).tolist()
    return {'terms': average, 'counts': denominators.tolist(),
            'objective': average[0] + average[1] + recipe['afterstate_loss_weight'] * average[2]}


def train(data, output, declaration, arm):
    config = json.loads(declaration.read_text())
    manifest = data / 'DONE.json'
    seal = json.loads(manifest.read_text())
    declared_hash = file_sha256(declaration)
    if seal['declaration_sha256'] != declared_hash or seal['source_sha256'] != config['t13_done_sha256']:
        raise ValueError('cache does not bind this declaration and T13 source')
    train_start, train_count = config['source_train']
    fit, validation = config['fit'], config['validation']
    if (fit[0] != train_start or validation[0] != fit[0] + fit[1]
            or validation[0] + validation[1] != train_start + train_count
            or seal['source_test'] != config['test']
            or sum(row['games'] for row in seal['shards'].values()) != train_count):
        raise ValueError('invalid or incomplete declared split')
    recipe = config['train']
    if recipe['device'] == 'mps' and not torch.backends.mps.is_available():
        raise ValueError('this declaration requires MPS')
    torch.manual_seed(recipe['seed'])
    torch.set_num_threads(1)
    rng = np.random.default_rng(recipe['seed'])
    model = GraphPolicyValue(board_layout(), width=recipe['width'], graph=arm == 'graph').to(recipe['device'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe['learning_rate'],
                                  weight_decay=recipe['weight_decay'])
    output.mkdir(parents=True, exist_ok=False)
    source = producer_provenance()
    started = monotonic()
    deadline = started + recipe['max_seconds_per_arm']
    trace = []
    for i in range(recipe['epochs']):
        fit_metrics = epoch(model, data, seal['shards'], fit, recipe, rng, deadline, optimizer)
        validation_metrics = epoch(model, data, seal['shards'], validation, recipe, rng, deadline)
        entry = {'epoch': i + 1, 'train': fit_metrics, 'validation': validation_metrics}
        trace.append(entry)
        print(json.dumps(entry), flush=True)
        best = min(trace, key=lambda row: row['validation']['objective'])
        if best is entry:
            selected = output / f'epoch-{i + 1}.pt'
            checkpoint = {'state': {key: value.detach().cpu() for key, value in model.state_dict().items()},
                          'arm': arm, 'width': recipe['width'], 'epoch': i + 1,
                          'declaration_sha256': declared_hash, 'cache_sha256': file_sha256(manifest)}
            publish(selected, lambda path, payload=checkpoint: torch.save(payload, path))
    if producer_provenance()['source_files'] != source['source_files']:
        raise ValueError('training source changed; refusing to seal')
    result = {'arm': arm, 'trace': trace, 'checkpoint': selected.name, 'checkpoint_sha256': file_sha256(selected),
              'declaration_sha256': declared_hash, 'cache_sha256': file_sha256(manifest),
              'provenance': source, 'seconds': monotonic() - started}
    publish(output / 'DONE.json', lambda path: path.write_text(json.dumps(result, indent=2) + '\n'))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--declaration', type=Path, required=True)
    parser.add_argument('--arm', choices=('flat', 'graph'), required=True)
    args = parser.parse_args()
    train(args.data, args.output, args.declaration, args.arm)


if __name__ == '__main__':
    main()
