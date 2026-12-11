"""Fit a candidate readout on T9 scores from verified historical replays."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from time import monotonic, perf_counter

import torch

from artifact_guard import producer_provenance
from reencode_v2 import replay
from catan_ai.unified_readout import UnifiedReadout, candidate_batch, history_ids, plan_probabilities, predict
from unified_replay import POLICY, ROOT_IDENTITY, write_json


def samples(source, witness, seeds, teacher, config):
    for seed in seeds:
        path = source / 'games' / f'{seed}.json'
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != witness[str(seed)]:
            raise ValueError(f'{seed}: source does not match sealed shard')
        batch = []

        def capture(game, view, bot, chosen, batch=batch):
            if (view.phase != 'actions' or not any(a['type'] == 'end_turn' for a in view.actions)
                    or len(game.events) % config['decision_stride']):
                return
            root, rows, options = candidate_batch(teacher, view, view.seat, config['candidates'])
            if len(options) < 2 or not rows:
                return
            start = perf_counter()
            logits = teacher._logits(rows)
            elapsed = perf_counter() - start
            probabilities = [1 / (1 + math.exp(-float(x))) for x in logits]
            batch.append((root, history_ids(view.events, view.seat), rows, options, probabilities, elapsed))

        _, _, _, _, replay_digest, truncated = replay(
            (seed, path, ROOT_IDENTITY, 'end_turn', 3, 1000, POLICY), on_decision=capture,
        )
        if replay_digest != digest:
            raise ValueError(f'{seed}: source changed during replay')
        yield seed, digest, truncated, [] if truncated else batch


def fit(model, data, config):
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    batch_size = config.get('batch_size', 1)
    ranking_weight = config.get('ranking_weight', 0.0)
    for _ in range(config['epochs']):
        order = torch.randperm(len(data)).tolist()
        for offset in range(0, len(order), batch_size):
            chunk = [data[i] for i in order[offset:offset + batch_size]]
            width = max(len(row[2]) for row in chunk)
            roots, histories, features, targets, masks = [], [], [], [], []
            for root, history, rows, _, probabilities, _ in chunk:
                padding = width - len(rows)
                roots.append(root)
                histories.append(history)
                features.append(rows + [root] * padding)
                targets.append(probabilities + [0.5] * padding)
                masks.append([True] * len(rows) + [False] * padding)
            mask = torch.tensor(masks)
            logits = model(torch.tensor(roots), torch.tensor(histories), torch.tensor(features))
            target = torch.tensor(targets)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[mask], target[mask])
            if ranking_weight:
                # BCE sees all close alternatives as nearly the same label. Give
                # differences within one decision their own scale and loss.
                teacher = target.clamp(1e-5, 1 - 1e-5).logit()
                gaps = teacher[:, :, None] - teacher[:, None, :]
                predicted_gaps = logits[:, :, None] - logits[:, None, :]
                pairs = (mask[:, :, None] & mask[:, None, :]).triu(diagonal=1)
                if pairs.any():
                    scale = gaps[pairs].abs().mean().clamp(min=0.05).detach()
                    rank_loss = torch.nn.functional.smooth_l1_loss(
                        predicted_gaps[pairs] / scale, gaps[pairs] / scale,
                    )
                    loss = loss + ranking_weight * rank_loss
            opt.zero_grad()
            loss.backward()
            opt.step()


def compare(model, data):
    results = []
    for root, history, rows, options, probabilities, teacher_seconds in data:
        started = perf_counter()
        predicted = predict(model, root, history, rows)
        readout_seconds = perf_counter() - started
        control = plan_probabilities(options, probabilities)
        candidate = plan_probabilities(options, predicted)
        best = max(range(len(control)), key=control.__getitem__)
        pick = max(range(len(candidate)), key=candidate.__getitem__)
        results.append({'agreement': pick == best, 'teacher_probability_gap': control[best] - control[pick],
                        'teacher_seconds': teacher_seconds, 'readout_seconds': readout_seconds})
    return results


def main():
    from catan_ai.bots import make_policy

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'source', 'witness', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    started = monotonic()
    torch.manual_seed(config['seed'])
    torch.set_num_threads(config['threads'])
    args.output.mkdir(parents=True, exist_ok=False)
    provenance = producer_provenance()
    proof_raw = args.witness.read_bytes()
    proof = json.loads(proof_raw)
    if proof['split'] != 'train':
        raise ValueError('use historical training data for this smoke test')
    witness = proof['source_sha256']
    fit_seeds = range(config['fit_seeds'][0], config['fit_seeds'][1] + 1)
    test_seeds = range(config['test_seeds'][0], config['test_seeds'][1] + 1)
    if set(fit_seeds) & set(test_seeds):
        raise ValueError('fit and test games overlap')
    teacher = make_policy('planner_pv2_tiles_va_t9', config['seed'])
    train = list(samples(args.source, witness, fit_seeds, teacher, config))
    validation = list(samples(args.source, witness, test_seeds, teacher, config))
    model = UnifiedReadout()
    fit(model, [row for _, _, _, rows in train for row in rows], config)
    model.eval()
    games = [{'seed': seed, 'source_sha256': digest, 'truncated': truncated, 'comparisons': compare(model, rows)}
             for seed, digest, truncated, rows in validation]
    results = [item for game in games for item in game['comparisons']]
    if not results:
        raise ValueError('no comparable validation decisions')
    agreement = sum(x['agreement'] for x in results) / len(results)
    p95 = {k: sorted(x[k] for x in results)[math.ceil(.95 * len(results)) - 1]
           for k in ('teacher_seconds', 'readout_seconds')}
    elapsed = monotonic() - started
    bar = config['smoke_bar']
    truncations = sum(t for _, _, t, _ in train) + sum(g['truncated'] for g in games)
    weights = args.output / 'readout.pt'
    torch.save(model.state_dict(), weights)
    receipt = {
        'config': config, 'provenance': provenance, 'torch_version': torch.__version__,
        'teacher_npz_sha256': teacher.net.meta['npz_sha256'],
        'witness_sha256': hashlib.sha256(proof_raw).hexdigest(),
        'weights_sha256': hashlib.sha256(weights.read_bytes()).hexdigest(),
        'fit_games': [{'seed': s, 'source_sha256': d, 'truncated': t, 'decisions': len(r)} for s, d, t, r in train],
        'test_games': games, 'decisions': len(results), 'agreement': agreement, 'p95_seconds': p95,
        'truncations': truncations, 'seconds': elapsed,
        'pass': (not truncations and agreement >= bar['minimum_rank_agreement']
                 and p95['readout_seconds'] <= bar['maximum_p95_scoring_seconds']
                 and elapsed <= config['compute_budget_seconds']),
    }
    write_json(args.output / 'DONE.json', receipt)
    print(json.dumps({k: receipt[k] for k in ('decisions', 'agreement', 'p95_seconds', 'seconds', 'pass')}))


if __name__ == '__main__':
    main()
