"""Frozen full500 readout comparison on internal Greedy games disjoint from #308."""
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from catan_ai.unified_graph_features import PLAYER_START
from scripts.joint_scale_value import (BACKEND, GLOBAL, PARENT, fixed_batches, inventory,
                                       publish, sha256, source_revision, turn_rows, unpack)
from scripts.joint_value_panel import load, read

PLAN = dict(seed=172309, shards=[f'greedy-{j}' for j in range(4, 17)], epochs=6,
            batch=2048, lr=.001, encoder_batch=512, clip=1., draws=10000, alpha=.05/3,
            gate='positive game-bootstrap Brier gain lower bound, nonworse actor NLL and 7+ Brier')


def subset(done):
    cfg = done['config']
    names = PLAN['shards']
    pins = {k: {n: cfg[k][n] for n in names} for k in
            ('shard_revisions', 'seed_sha256', 'source_sha256', 'seal_sha256')}
    return dict(inputs=names, dev_modulus=20, dev_residue=19, **pins)


def strategic(graph):
    """Actor-private VP and hand only. Rivals supply public points and counts."""
    players = graph[:, PLAYER_START:GLOBAL]
    own = players[:, 0]
    public = np.rint(10*own[:, 6])
    total = public + np.rint(5*own[:, 17])
    leader = np.rint(10*players[:, 1:, 6].max(1))
    features = np.column_stack((public/10, total/10, leader/10, (total-leader)/10,
                                total >= 9, leader >= 9, graph[:, GLOBAL, 16:18],
                                own[:, 8:13], players[:, 1:, 4:6].reshape(len(graph), 6)))
    return features.astype(np.float32), public.astype(np.int64)


@torch.no_grad()
def extract(model, archives, entries):
    blocks, counts = [], []
    for start in range(0, len(entries), 48):
        rows = []
        for name, seed in entries[start:start+48]:
            d = unpack(archives[name].read(str(seed)))
            idx = turn_rows(d)
            g = d['graph'][idx]
            if np.any(g[:, GLOBAL, 11] != 0):
                raise ValueError('unexpected post-setup counter')
            counts.append(len(idx))
            rows.append((g, d['history'][idx], d['labels'][idx]))
        graph, history, labels = (np.concatenate(a) for a in zip(*rows, strict=True))
        features, points = strategic(graph)
        x = torch.from_numpy(graph)
        h = torch.as_tensor(history, dtype=torch.long)
        tokens = []
        for i, n in fixed_batches(len(x), PLAN['encoder_batch']):
            t = model.encode(x[i].to('mps'), h[i].to('mps'))
            tokens.append(t[:n, GLOBAL].contiguous().cpu())
            del t
        blocks.append((torch.cat(tokens), torch.from_numpy(features), torch.from_numpy(points),
                       torch.as_tensor(labels[:, 1], dtype=torch.long), torch.from_numpy(labels[:, 0] < 0)))
        if start % 960 == 0:
            print('encoded', len(counts), sum(counts), flush=True)
    data = tuple(torch.cat(a) for a in zip(*blocks, strict=True))
    if not all(torch.isfinite(a).all() for a in data[:2]) or not ((data[3] >= 0) & (data[3] < 4)).all():
        raise ValueError('invalid frozen features or targets')
    return data, counts


def actor(logits):
    return logits[:, 0] - logits[:, 1:].logsumexp(1)


def heads(base, n):
    layers = nn.ModuleDict(dict(four=deepcopy(base).requires_grad_(True), actor=nn.Linear(base.in_features, 1),
                                residual=nn.Sequential(nn.Linear(base.in_features+n, 32), nn.GELU(), nn.Linear(32, 1))))
    for layer in (layers.actor, layers.residual[-1]):
        nn.init.zeros_(layer.weight)
        nn.init.zeros_(layer.bias)
    return layers


def outputs(layers, x, f, score):
    return dict(four=layers.four(x), actor=score + layers.actor(x).squeeze(1),
                residual=score + layers.residual(torch.cat((x, f), 1)).squeeze(1))


def fit(base, data):
    x, f, _, y, _ = data
    score = actor(base(x)).detach()
    layers = heads(base, f.size(1))
    optimizer = torch.optim.AdamW(layers.parameters(), lr=PLAN['lr'])
    for epoch in range(PLAN['epochs']):
        for i in torch.randperm(len(y)).split(PLAN['batch']):
            optimizer.zero_grad(set_to_none=True)
            pred = outputs(layers, x[i], f[i], score[i])
            loss = F.cross_entropy(pred.pop('four'), y[i])
            for z in pred.values():
                loss = loss + F.binary_cross_entropy_with_logits(z, (y[i] == 0).float())
            loss.backward()
            for layer in layers.values():
                nn.utils.clip_grad_norm_(layer.parameters(), PLAN['clip'], error_if_nonfinite=True)
            optimizer.step()
        print('epoch', epoch+1, flush=True)
    return layers.eval()


def summarize(y, scores, counts, mask, alpha):
    # Keep all turns from each game together, including games with no matching turn.
    if sum(counts) != len(y) or min(counts) < 1:
        raise ValueError('invalid game boundaries')
    starts = np.cumsum([0, *counts[:-1]])
    result = {}
    terms = []
    for key, logit in scores.items():
        p = np.exp(-np.logaddexp(0., -logit))
        err = p-y
        loss = err**2
        nll = np.logaddexp(0., logit)-y*logit
        if key == 'base':
            baseline = loss
        terms.append(err if key == 'base' else baseline-loss)
        result[key] = dict(predicted=p[mask].mean(), brier=loss[mask].mean(), nll=nll[mask].mean())
    rows = np.column_stack((mask, *terms))*mask[:, None]
    games = np.add.reduceat(rows, starts, axis=0)
    games = games[games[:, 0] > 0]
    if len(games) < 2:
        raise ValueError('insufficient matched games')
    rng = np.random.default_rng(PLAN['seed'])
    samples = []
    for _ in range(PLAN['draws']//100):
        b = games[rng.integers(len(games), size=(100, len(games)))].sum(1)
        samples.append(b[:, 1:]/b[:, :1])
    lower = np.quantile(np.concatenate(samples), alpha, axis=0)
    for key, bound in zip(scores, lower, strict=True):
        result[key]['bias_lower' if key == 'base' else 'gain_lower'] = bound
    return dict(n=int(mask.sum()), games=len(games), observed=y[mask].mean(), metrics=result)


def report(y, scores, counts, points, masked):
    panels = {name: summarize(y, scores, counts, mask, PLAN['alpha'] if name != 'nine' else .05)
              for name, mask in [('all', points >= 0), ('late', points >= 7), ('nine', points == 9), ('masked', masked)]}
    a, late = panels['all']['metrics'], panels['late']['metrics']
    return dict(panels=panels, replicated=bool(panels['nine']['metrics']['base']['bias_lower'] > 0),
                passed={k: bool(a[k]['gain_lower'] > 0 and a[k]['nll'] <= a['base']['nll']
                                and late[k]['brier'] <= late['base']['brier']) for k in ('four', 'actor', 'residual')})


def run(root, full, out):
    start = time.monotonic()
    rev = source_revision()
    if rev['dirty'] or BACKEND != 'cython' or not torch.backends.mps.is_available():
        raise ValueError('clean Cython and MPS required')
    torch.set_num_threads(1)
    torch.manual_seed(PLAN['seed'])
    done = read(full/'DONE.json', PARENT)
    cfg = subset(done)
    model, digest = load('full', full, PARENT)
    model.requires_grad_(False)
    base = deepcopy(model.value)
    model.to('mps')
    out.mkdir()
    with ExitStack() as stack:
        archives, hashes, roles = inventory(root, cfg, stack)
        for role, size in [('train', 24963), ('dev', 1314)]:
            if (len(roles[role]) != size or set(roles[role]) !=
                    {(n, s) for n, s in done['roles'][role] if n in cfg['inputs']}):
                raise ValueError('different split')
        train, train_counts = extract(model, archives, roles['train'])
        layers = fit(base, train)
        del train
        path = out/'heads.pt'
        publish(path, lambda p: torch.save(layers.state_dict(), p))
        pin = sha256(path)
        (x, f, points, labels, masked), counts = extract(model, archives, roles['dev'])
    with torch.no_grad():
        z = actor(base(x))
        pred = outputs(layers, x, f, z)
        pred['four'] = actor(pred['four'])
        scores = {k: v.double().numpy() for k, v in dict(base=z, **pred).items()}
    result = report((labels.numpy() == 0).astype(float), scores, counts, points.numpy(), masked.numpy())
    raw = out/'dev.npz'
    with ExitStack() as stack:
        if (inventory(root, cfg, stack)[1:] != (hashes, roles) or sha256(full/'DONE.json') != PARENT
                or sha256(path) != pin or source_revision() != rev):
            raise ValueError('changed inputs')
    def save(p):
        with p.open('wb') as stream:
            np.savez(stream, **scores, counts=counts, points=points.numpy(), labels=labels.numpy(), masked=masked.numpy())
    publish(raw, save)
    result.update(plan=PLAN, parent=PARENT, checkpoint=digest, revision=rev, backend=BACKEND,
                  device='MPS encoder, CPU readouts', roles=roles, inputs=hashes, train_counts=train_counts,
                  heads=pin, dev=sha256(raw), elapsed_s=time.monotonic()-start)
    publish(out/'DONE.json', lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print(result['passed'], sha256(out/'DONE.json'))


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
