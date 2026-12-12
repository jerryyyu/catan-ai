"""Matched full-network CPU ablation on the exact #264 TRAIN panel."""
from collections import defaultdict
from contextlib import ExitStack
import copy
import io
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

from scripts.joint_fit import (BACKEND, inventory, batches, unpack, tensors, JointModel,
                               board_layout, joint_losses, source_revision, sha256, publish)
from scripts.joint_redraw import PIN, PLAN, draws, keys, recipe, summary

AUDIT = '47a49af328cbcbfceaa3f05b499af0adca7df02473969e0204294e73ee9508c7'
PARENT = '3964285b63679a5c9ae09ef3fdb95a35fe6328d7801eb31561f9288235887070'
SEAL = '883039fddb7b3bb4d9597a18299af9e34b585cbd3f1235f622feeb6d586c0a3a'
SOURCES = ('greedy', 'milestone', 't10', 't13', 't14', 'public')
TEST = dict(seed=172265, dev_per_source=48, bootstrap=4000, min_policy_gain=.001,
            max_regression=.01, arms=['common', 'baseline', 'redraw'],
            metric='Equal-source mean of game mean NLL. Paired stratified bootstrap.')


def replace(groups, earlier, current, uniform, record):
    # Match slots even across minibatch boundaries.
    pools = defaultdict(list)
    for i in record['replacements']:
        if i in current or i in earlier:
            raise ValueError('replacement already seen')
        pools[groups[i]].append(i)
    changes = {}
    for i in record['swaps']:
        if i not in current & earlier or i in uniform or not pools[groups[i]]:
            raise ValueError('invalid swap')
        changes[i] = pools[groups[i]].pop()
    rows = [changes.get(i, i) for i in sorted(current)]
    if (len(set(rows)) != len(rows) or len(rows) != record['rows'] or any(pools.values())
            or len(changes) != record['redraw'] - record['baseline']):
        raise ValueError('budget mismatch')
    return rows


def schedule(archives, roles, root, cfg, audit):
    sizes = {g['seed']: g['rows'] for n in cfg['inputs']
             for g in json.loads((root/n/'DONE.json').read_bytes())['outcomes']}
    panel, records = {}, {}
    for name, seed in roles['train']:
        src = name.split('-')[0]
        record = audit['games'][src].get(str(seed))
        if record is not None:
            records[seed] = record
            with np.load(io.BytesIO(archives[name].read(str(seed))), allow_pickle=False) as game:
                panel[seed] = {k: game[k] for k in ('labels', 'actions', 'offsets')}
    if len(panel) != PLAN['games_per_source'] * len(SOURCES):
        raise ValueError('missing TRAIN games')
    prior = dict(draws(roles['train'], sizes, panel, dict(cfg, seed=PLAN['previous'])))
    current = dict(draws(roles['train'], sizes, panel, cfg))
    plan = {}
    for s, (rows, uniform) in current.items():
        old = prior[s][0]
        plan[s] = [sorted(old), sorted(rows), replace(keys(panel[s]), old, rows, uniform, records[s])]
    return plan, [list(prior), list(current)]


def fit(model, archives, names, plan, order, arm, cfg):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'])
    start = time.monotonic()
    count = 0

    def step(rows):
        x, y = tensors(rows, 'cpu')
        optimizer.zero_grad(set_to_none=True)
        losses = joint_losses(model(*x), y)
        loss = sum(cfg['weights'][k]*v for k, v in losses.items())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()

    pending = []
    for j, seed in enumerate(order):
        data = unpack(archives[names[seed]].read(str(seed)))
        for i in plan[seed][arm]:
            lo, hi = data['offsets'][i:i+2]
            pending.append((data['graph'][i].copy(), data['history'][i], data['actions'][lo:hi],
                            data['labels'][i], data['belief'][i]))
            count += 1
            if len(pending) == cfg['batch']:
                step(pending)
                pending = []
        if j % 64 == 0:
            print(arm, j, count, time.monotonic()-start, flush=True)
    if pending:
        step(pending)
    return dict(rows=count, seconds=time.monotonic()-start)


@torch.no_grad()
def score(models, archives, entry, cfg):
    totals = {k: [0, 0., 0.] for k in ('policy', 'value', 'placement_value')}
    for rows in batches([entry], archives, cfg, 0):
        x, y = tensors(rows, 'cpu')
        for i, model in enumerate(models):
            out = model(*x)
            for k, values in totals.items():
                if i == 0:
                    values[0] += int(y[k].ne(-100).sum())
                values[i+1] += torch.nn.functional.cross_entropy(out[k], y[k], reduction='sum').item()
    return totals


def compare(results):
    rng = np.random.default_rng(TEST['seed'])
    stats = {}
    passed = True
    if set(results) != set(SOURCES):
        raise ValueError('missing sources')
    for metric in ('policy', 'value', 'placement_value'):
        means, samples = [], []
        for source in SOURCES:
            data = np.array([v[metric] for v in results[source].values()])
            if (data.shape != (TEST['dev_per_source'], 3) or not np.isfinite(data).all()
                    or (data[:, 0] <= 0).any() or (data[:, 1:] < 0).any()):
                raise ValueError('bad DEV data')
            losses = data[:, 1:] / data[:, :1]
            means.append(losses.mean(0))
            samples.append(losses[rng.integers(len(data), size=(TEST['bootstrap'], len(data)))].mean(1))
        a, b = np.mean(means, axis=0)
        x, y = np.mean(samples, axis=0).T
        if np.any(x <= 0):
            raise ValueError('undefined gain')
        ci = np.quantile(1-y/x, [.025, .975]).tolist()
        stats[metric] = dict(nll=[float(a), float(b)], gain=float(1-b/a), ci95=ci,
                             per_source=np.asarray(means).tolist())
        if metric == 'policy':
            passed &= bool(1-b/a >= TEST['min_policy_gain'] and ci[0] > 0
                           and all(v <= u*(1+TEST['max_regression']) for u, v in means))
        else:
            passed &= bool(b <= a*(1+TEST['max_regression']))
    return dict(stats=stats, passed=passed)


def run(root, audit_path, parent, out):
    start = time.monotonic()
    rev = source_revision()
    paths = {root/'inventory.json': PIN, audit_path: AUDIT, parent/'DONE.json': SEAL,
             parent/'epoch-2.pt': PARENT}

    def check():
        if (BACKEND != 'cython' or rev['dirty'] or source_revision() != rev
                or any(sha256(p) != h for p, h in paths.items())):
            raise ValueError('wrong inputs or backend')

    check()
    audit = json.loads(audit_path.read_bytes())
    cfg = dict(recipe('continue'), **json.loads((root/'inventory.json').read_bytes()), seed=PLAN['seed'])
    if (audit['config'] != cfg or audit['plan'] != PLAN or not audit['passed']
            or any(audit[k] != v for k, v in summary(audit['games']).items())):
        raise ValueError('invalid exposure study')
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(TEST['seed'])
    rng = random.Random(TEST['seed'])
    with ExitStack() as stack:
        archives, hashes, roles = inventory(root, cfg, stack)
        plan, orders = schedule(archives, roles, root, cfg, audit)
        names = {s: n for n, s in roles['train']}
        model = JointModel(board_layout(), width=cfg['width'])
        model.load_state_dict(torch.load(parent/'epoch-2.pt', map_location='cpu', weights_only=True)['state_dict'])
        fits, models = [], []
        for arm, tag in enumerate(TEST['arms']):
            net = model if arm == 0 else copy.deepcopy(model)
            meta = fit(net, archives, names, plan, orders[int(arm > 0)], arm, cfg)
            path = out/(tag+'.pt')
            publish(path, lambda p, m=net: torch.save(dict(state_dict=m.state_dict()), p))
            fits.append(dict(meta, sha256=sha256(path)))
            if arm:
                models.append(net.eval())
        if fits[1]['rows'] != fits[2]['rows']:
            raise ValueError('unequal training budget')
        results = {}
        for src in SOURCES:
            dev = rng.sample([e for e in roles['dev'] if e[0].startswith(src+'-')], TEST['dev_per_source'])
            results[src] = {s: score(models, archives, (n, s), cfg) for n, s in dev}
            print(src, len(dev), flush=True)
        check()
        with ExitStack() as again:
            if inventory(root, cfg, again)[1] != hashes:
                raise ValueError('input changed')
    result = dict(config=cfg, test=TEST, backend=BACKEND, device='cpu', revision=rev,
                  parent=PARENT, audit=AUDIT, inventory=PIN, fits=fits, train=plan, orders=orders,
                  results=results, elapsed_s=time.monotonic()-start, **compare(results))
    publish(out/'DONE.json', lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print(sha256(out/'DONE.json'), result['passed'], result['stats'])


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
