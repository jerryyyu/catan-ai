"""Calibrate offer intent on a frozen policy without changing the legal action menu."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn

from catan_ai.engine import BACKEND
from catan_ai.unified_graph_features import GLOBAL, PLAYER_START
from scripts.artifact_guard import sha256, publish
from scripts.joint_cache import unpack
from scripts.joint_fit import inventory, tensors
from scripts.joint_inputs import KINDS
from scripts.joint_model import JointModel
from scripts.joint_routing import scale_identity
from scripts.t13_policy_data import board_layout
from tools.openhex.arena import source_revision

OFFER = KINDS.index('offer_trade')


def features(graph, tokens, actions, legal, scores):
    """No target, cohort, seed or private labels enter this path."""
    kinds = actions[..., 1]
    offers = legal & kinds.eq(OFFER)
    other = legal & ~offers
    if not (offers.any(1) & other.any(1)).all():
        raise ValueError('expected mixed legal menus')
    a = scores.masked_fill(~offers, -torch.inf)
    b = scores.masked_fill(~other, -torch.inf)
    mass = a.logsumexp(1) - b.logsumexp(1)
    gap = a.amax(1) - b.amax(1)
    counts = scores.new_zeros(len(scores), len(KINDS))
    counts.scatter_add_(1, kinds.masked_fill(~legal, 0), legal.float())
    x = torch.cat([mass[:, None], gap[:, None], counts.log1p(), tokens[:, GLOBAL],
                   graph[:, PLAYER_START], graph[:, GLOBAL]], 1)
    return x, a.argmax(1), b.argmax(1)


class Intent(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.delta = nn.Sequential(nn.Linear(size, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x):
        return x[:, 0] + self.delta(x).squeeze(1)


def rows(entries, archives):
    for name, seed in entries:
        d = unpack(archives[name].read(str(seed)))
        offsets = d['offsets']
        offered = np.r_[0, np.cumsum(d['actions'][:, 1] == OFFER)]
        n = np.diff(offered[offsets])
        for i in np.flatnonzero((n > 0) & (n < np.diff(offsets)) & (d['labels'][:, 0] >= 0)):
            yield seed, (d['graph'][i].copy(), d['history'][i],
                         d['actions'][offsets[i]:offsets[i+1]], d['labels'][i], d['belief'][i])


@torch.no_grad()
def extract(entries, archives, model):
    from itertools import islice
    stream = rows(entries, archives)
    batches = []
    while batch := list(islice(stream, 128)):
        seeds, examples = zip(*batch)
        (graph, history, actions, mask), ys = tensors(examples, 'cpu')
        tokens = model.encode(graph, history)
        scores = model.policy_logits(tokens, actions, mask)
        x, offer, other = features(graph, tokens, actions, mask, scores)
        target = ys['policy']
        truth = actions[torch.arange(len(target)), target, 1].eq(OFFER)
        batches.append((x, truth, offer.eq(target), other.eq(target),
                        actions[torch.arange(len(target)), scores.argmax(1), 1].eq(OFFER), torch.tensor(seeds)))
    return tuple(torch.cat(parts) for parts in zip(*batches))


def fit(x, truth, cfg):
    gate = Intent(x.size(1))
    optimizer = torch.optim.AdamW(gate.parameters(), lr=cfg['lr'])
    for _ in range(cfg['epochs']):
        for ix in torch.randperm(len(x)).split(cfg['batch']):
            loss = nn.functional.binary_cross_entropy_with_logits(gate(x[ix]), truth[ix].float())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return gate.eval()


@torch.no_grad()
def evaluate(data, gate, entries, cfg):
    x, truth, bundle, ordinary, flat, seeds = data
    logits = gate(x)
    columns = dict(n=torch.ones_like(truth), offers=truth, bundle=bundle)
    for name, decision in [('flat', flat), ('grouped', x[:, 0] > 0), ('gate', logits > 0)]:
        columns[name+'_tp'] = decision & truth
        columns[name+'_fp'] = decision & ~truth
        columns[name+'_offer_exact'] = decision & bundle
        columns[name+'_exact'] = torch.where(decision, bundle, ordinary)
    for name, score in [('grouped', x[:, 0]), ('gate', logits)]:
        columns[name+'_loss'] = nn.functional.binary_cross_entropy_with_logits(
            score, truth.float(), reduction='none')
    ids = np.array(sorted(seed for _, seed in entries))
    sums = np.zeros((len(ids), len(columns)))
    np.add.at(sums, np.searchsorted(ids, seeds.numpy()), torch.stack(list(columns.values()), 1).numpy())
    if not np.isfinite(sums).all():
        raise ValueError('invalid gate output')
    games = {int(seed): dict(zip(columns, row.tolist())) for seed, row in zip(ids, sums)}
    totals = dict(zip(columns, sums.sum(0)))
    n, pos = totals['n'], totals['offers']
    if not 0 < pos < n:
        raise ValueError('missing class')
    metrics = dict(n=int(n), offers=int(pos), bundle_accuracy=totals['bundle']/pos)
    for name in ('flat', 'grouped', 'gate'):
        metrics[name] = dict(recall=totals[name+'_tp']/pos, fpr=totals[name+'_fp']/(n-pos),
                             exact=totals[name+'_exact']/n, offer_exact=totals[name+'_offer_exact']/pos)
        if name != 'flat':
            metrics[name]['nll'] = totals[name+'_loss']/n
    weights = np.random.default_rng(cfg['seed']).multinomial(len(ids), np.full(len(ids), 1/len(ids)), cfg['bootstrap'])
    samples = dict(zip(columns, (weights @ sums).T))
    metrics['relative_nll_reduction_ci95'] = np.quantile(
        1-samples['gate_loss'][samples['n']>0]/samples['grouped_loss'][samples['n']>0], [.025, .975]).tolist()
    result, base = metrics['gate'], metrics['grouped']
    metrics['passed'] = bool(result['nll'] <= base['nll']*(1-cfg['minimum_nll_reduction'])
        and result['recall'] >= cfg['minimum_recall'] and result['fpr'] <= cfg['maximum_fpr']
        and metrics['bundle_accuracy'] >= cfg['minimum_bundle_accuracy']
        and result['exact']-base['exact'] >= cfg['minimum_exact_gain_vs_grouped'])
    return metrics, games


def run(root, directory, out):
    start = time.monotonic()
    revision = source_revision()
    if revision['dirty'] or BACKEND != 'cython':
        raise ValueError('clean Cython checkout required')
    cfg = json.loads(Path('experiments/joint-172-intent.json').read_bytes())
    scale = json.loads(Path('experiments/joint-172-scale.json').read_bytes())
    identity = scale_identity(directory, root, cfg)
    torch.set_num_threads(1)
    torch.manual_seed(cfg['seed'])
    rng = random.Random(cfg['seed'])
    model = JointModel(board_layout(), width=scale['width'])
    checkpoint = directory / f"epoch-{scale['epochs']}.pt"
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['state_dict'])
    model.eval()
    out.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        archives, _, roles = inventory(root, scale, stack)
        train, dev = [], {}
        for src in cfg['sources']:
            train.extend(rng.sample([e for e in roles['train'] if e[0].startswith(src+'-')],
                                    cfg['train_games_per_source']))
            dev[src] = [e for e in roles['dev'] if e[0].startswith(src+'-')]
        data = extract(train, archives, model)
        print('train positions', len(data[0]), flush=True)
        gate = fit(*data[:2], cfg)
        path = out / 'gate.pt'
        publish(path, lambda p: torch.save(dict(state_dict=gate.state_dict(), size=data[0].size(1),
                                               identity=identity), p))
        metrics, outcomes = {}, {}
        for src, entries in dev.items():
            metrics[src], outcomes[src] = evaluate(extract(entries, archives, model), gate, entries, cfg)
            print(src, metrics[src], flush=True)
    if source_revision() != revision or scale_identity(directory, root, cfg) != identity:
        raise ValueError('changed inputs')
    report = dict(revision=revision, config=cfg, identity=identity, gate_sha256=sha256(path),
                  train=train, train_positions=len(data[0]), metrics=metrics, outcomes=outcomes,
                  passed=all(m['passed'] for m in metrics.values()), elapsed_s=time.monotonic()-start,
                  truncated_seeds=[], backend=BACKEND)
    publish(out/'DONE.json', lambda p: p.write_text(json.dumps(report, allow_nan=False)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('root', 'directory', 'out'):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
