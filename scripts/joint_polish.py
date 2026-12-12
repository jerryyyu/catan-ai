"""Frozen full-corpus encoder, independent DEV pilots on Greedy shards 0–9."""
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from scripts.joint_fit import (BACKEND, GLOBAL, KINDS, JointModel, board_layout, inventory,
                               publish, sha256, source_revision, unpack)

PARENT = 'd94855695609aa21ded98fdc230decb9a3f8cacf25b6d81029b50505eb9ef4e8'
SEED = 172301
HEADS = ('placement_value', 'value')


def select(data):
    policy, value, placement = data['labels'].T
    setup = np.flatnonzero(placement >= 0)
    valid = np.flatnonzero(policy >= 0)
    kinds = data['actions'][data['offsets'][valid] + policy[valid], 1]
    turns = valid[kinds == KINDS.index('end_turn')]
    if not np.array_equal(setup, np.arange(1, 16, 2)) or not len(turns) or turns.min() < 16:
        raise ValueError('missing setup or labeled turn ends')
    labels = np.concatenate((placement[setup], value[turns]))
    if not np.isin(labels, range(4)).all():
        raise ValueError('invalid relative winners')
    return np.concatenate((setup, turns)), labels


def fixed_batches(size, width=512):
    for start in range(0, size, width):
        yield torch.arange(start, start+width).clamp_max(size-1), min(width, size-start)


@torch.no_grad()
def cache(model, archives, entries):
    blocks, graphs, histories, labels, games = [], [], [], [], []
    for name, seed in entries:
        data = unpack(archives[name].read(str(seed)))
        idx, y = select(data)
        graphs.append(data['graph'][idx])
        histories.append(data['history'][idx])
        labels.append(y)
        games.append(len(y))
        if len(graphs) == 64 or len(games) == len(entries):
            # A unique MPS attention graph per variable batch can exhaust device memory.
            # Duplicate the last row for padding, then exclude every duplicate from the fit.
            x = torch.from_numpy(np.concatenate(graphs))
            h = torch.as_tensor(np.concatenate(histories), dtype=torch.long)
            for idxs, n in fixed_batches(len(x)):
                tokens = model.encode(x[idxs].to('mps'), h[idxs].to('mps'))
                blocks.append(tokens[:n, GLOBAL].contiguous().cpu())
                del tokens
            torch.mps.empty_cache()
            graphs.clear()
            histories.clear()
        if len(games) % 1000 == 0:
            print('encoded', len(games), flush=True)
    x = torch.cat(blocks)
    if not x.isfinite().all():
        raise ValueError('nonfinite activations')
    y = torch.as_tensor(np.concatenate(labels), dtype=torch.long)
    ids = np.repeat(np.arange(len(games)), games)
    mask = np.arange(len(ids)) - np.repeat(np.cumsum(games)-games, games) < 8
    return [(x[m], y[m], ids[m]) for m in (mask, ~mask)]


def measure(layer, panel):
    x, y, ids = panel
    p = layer(x).detach().double().log_softmax(1)
    return np.column_stack([np.bincount(ids), np.bincount(ids, (p[:, 0].exp()-y.eq(0).double()).square()),
                            np.bincount(ids, -p.gather(1, y[:, None]).flatten())])


def compare(a, b):
    if not np.isfinite([a, b]).all() or not np.array_equal(a[:, 0], b[:, 0]) or min(a[:, 0]) <= 0:
        raise ValueError('invalid paired panel')
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(a), size=(4000, len(a)))
    gain = (a[:, 1]-b[:, 1])[draws].sum(1) / a[draws, 0].sum(1)
    lower = float(np.quantile(gain, .025))
    n = int(a[:, 0].sum())
    return dict(rows=n, brier=[float(t[:, 1].sum()/n) for t in (a, b)],
                nll=[float(t[:, 2].sum()/n) for t in (a, b)], lower=lower,
                passed=bool(lower > 0 and b[:, 2].sum() <= a[:, 2].sum()))


def fit(parent, train, dev):
    layer = deepcopy(parent).requires_grad_(True)
    opt = torch.optim.AdamW(layer.parameters(), lr=.001, weight_decay=.01)
    x, y, _ = train
    rng = torch.Generator().manual_seed(SEED)
    for _ in range(8):
        for i in torch.randperm(len(x), generator=rng).split(1024):
            opt.zero_grad(set_to_none=True)
            torch.nn.functional.cross_entropy(layer(x[i]), y[i]).backward()
            opt.step()
    a, b = measure(parent, dev), measure(layer, dev)
    return layer, compare(a, b), np.column_stack((a, b[:, 1:]))


def run(root, out):
    start = time.monotonic()
    rev = source_revision()
    receipt = root/'fit/DONE.json'
    path = root/'fit/epoch-1.pt'
    if rev['dirty'] or BACKEND != 'cython' or sha256(receipt) != PARENT:
        raise ValueError('unverified producer or fit')
    done = json.loads(receipt.read_bytes())
    if sha256(path) != done['epochs'][0]['sha256']:
        raise ValueError('checkpoint changed')
    saved = torch.load(path, map_location='cpu', weights_only=True)
    model = JointModel(board_layout(), width=saved['width'])
    model.load_state_dict(saved['state_dict'], strict=True)
    model.eval().requires_grad_(False).to('mps')
    cfg = done['config']
    names = cfg['inputs'] = [f'greedy-{i}' for i in range(10)]
    for key in ('shard_revisions', 'source_sha256', 'seed_sha256', 'seal_sha256'):
        cfg[key] = {n: cfg[key][n] for n in names}
    out.mkdir()
    with ExitStack() as stack:
        archives, hashes, roles = inventory(root/'input', cfg, stack)
        for role, entries in roles.items():
            if sorted([list(e) for e in entries]) != sorted(e for e in done['roles'][role] if e[0] in names):
                raise ValueError('parent split mismatch')
        train, dev = [cache(model, archives, roles[k]) for k in ('train', 'dev')]
    model.cpu()
    report = dict(source=rev, parent=PARENT, shards=hashes, seed=SEED, roles=roles,
                  cache_s=time.monotonic()-start, heads={})
    for j, name in enumerate(HEADS):
        layer, metrics, paired = fit(getattr(model, name), train[j], dev[j])
        copy = dict(saved, state_dict=dict(saved['state_dict']))
        for key, weight in layer.state_dict().items():
            copy['state_dict'][name+'.'+key] = weight
        target = out/(name+'.pt')
        publish(target, lambda tmp, state=copy: torch.save(state, tmp))
        report['heads'][name] = dict(metrics, train_rows=len(train[j][0]), paired=paired.tolist(),
                                    sha256=sha256(target))
        print(name, metrics)
    if source_revision() != rev:
        raise ValueError('source changed')
    report['elapsed_s'] = time.monotonic()-start
    publish(out/'DONE.json', lambda tmp: tmp.write_text(json.dumps(report, allow_nan=False)))
    print(sha256(out/'DONE.json'))


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
