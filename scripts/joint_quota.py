"""Matched public trade sampler ablation on the frozen five-source encoder."""
import argparse
from contextlib import ExitStack
import copy
import hashlib
import io
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from catan_ai.engine import BACKEND
from scripts.artifact_guard import publish, sha256
from scripts.joint_cache import unpack
from scripts.joint_continue import check_lineage
from scripts.joint_fit import KINDS, inventory, select, tensors
from scripts.joint_model import JointModel
from scripts.joint_panels import recipe, verify
from scripts.t13_policy_data import board_layout
from tools.openhex.arena import source_revision

CFG = dict(seed=172230, batch=64, lr=.0001, bootstrap=5000,
           parent='83406e6dadb9128f865e2a309c6088635f8c2ce0d4cbfc5124ac411299c6b4df',
           gate='Require >= 1.5x sampled counters at equal rows, positive paired game 95% lower '
                'bound on counter-target NLL reduction and <= 1% regression in both full reply '
                'and ordinary proposal menu NLL. One policy MLP pass, no promotion.')


def masks(data):
    labels = data['labels'][:, 0]
    valid = labels >= 0
    edges = data['offsets']
    kinds = data['actions'][:, 1]

    def present(kind):
        prefix = np.r_[0, np.cumsum(kinds == KINDS.index(kind))]
        return np.diff(prefix[edges]) > 0

    offer = present('offer_trade') & valid
    reply = present('reject_trade') & offer
    target = np.zeros(len(valid), bool)
    target[valid] = kinds[edges[:-1][valid]+labels[valid]] == KINDS.index('offer_trade')
    return reply, offer & ~reply, target


def paired(data, cfg, rng, seed):
    """Replace at most one ordinary proposal. Preserve uniform draws and per-game batch slots."""
    protected = set(copy.copy(rng).sample(range(len(data['labels'])), min(len(data['labels']), cfg['uniform_value_rows'])))
    base = select(data, cfg, rng, (random.Random(f"{cfg['seed']}/{seed}"), 1))
    reply, ordinary, target = masks(data)
    changed = base.copy()
    options = np.flatnonzero(reply & target).tolist()
    slots = [i for i, j in enumerate(base) if ordinary[j] and target[j] and j not in protected]
    if options and slots and not any(reply[j] and target[j] for j in base):
        draw = random.Random(f"quota/{CFG['seed']}/{seed}")
        changed[draw.choice(slots)] = draw.choice(options)
    return base, changed


def trade_rows(data, idx):
    reply, ordinary, target = masks(data)
    for i in idx:
        if reply[i] or ordinary[i]:
            lo, hi = data['offsets'][i:i+2]
            row = (data['graph'][i], data['history'][i], data['actions'][lo:hi],
                   data['labels'][i], data['belief'][i])
            yield row, bool(reply[i]), bool(target[i])


def step(model, optimizer, rows):
    x, y = tensors(rows, 'cpu')
    optimizer.zero_grad(set_to_none=True)
    logits = model(*x)['policy']
    loss = torch.nn.functional.cross_entropy(logits, y['policy'])
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()


@torch.no_grad()
def evaluate(models, data):
    totals = np.zeros((3, 3))
    rows = list(trade_rows(data, range(len(data['labels']))))
    for i in range(0, len(rows), CFG['batch']):
        part = rows[i:i+CFG['batch']]
        x, y = tensors([r[0] for r in part], 'cpu')
        tokens = models[0].encode(*x[:2])
        losses = [torch.nn.functional.cross_entropy(model.policy_logits(tokens, *x[2:]),
                                                     y['policy'], reduction='none').numpy() for model in models]
        for (_, reply, target), old, new in zip(part, *losses, strict=True):
            totals[int(reply)] += [1, old, new]
            if reply and target:
                totals[2] += [1, old, new]
    return totals.tolist()


def summary(results, counts):
    values = np.asarray(list(results.values()))
    draws = np.random.default_rng(CFG['seed']).integers(len(values), size=(CFG['bootstrap'], len(values)))
    totals = values.sum(0)
    sample = values[draws].sum(1)
    if not np.isfinite(values).all() or (sample[:, :, :2] <= 0).any() or counts[0] <= 0:
        raise ValueError('invalid DEV groups')
    ci = np.quantile(1-sample[:, :, 2]/sample[:, :, 1], [.025, .975], axis=0)
    gain = 1-totals[:, 2]/totals[:, 1]
    return dict(groups=['ordinary', 'reply', 'counter'], n=totals[:, 0].tolist(),
                nll=(totals[:, 1:]/totals[:, :1]).tolist(), gain=gain.tolist(), ci95=ci.T.tolist(),
                passed=bool(counts[1]>=1.5*counts[0] and ci[0, 2]>0 and min(gain[:2])>=-.01))


def run(root, old, scale, expand, out):
    start = time.monotonic()
    rev = source_revision()
    if rev['dirty'] or BACKEND != 'cython':
        raise ValueError('requires clean Cython')
    out.mkdir(exist_ok=False, parents=True)
    cfg = recipe('continue')
    torch.manual_seed(CFG['seed'])
    torch.set_num_threads(1)
    with ExitStack() as stack:
        _, _, identity = verify(old, scale, expand, None, stack)
        raw = (expand/'epoch-2.pt').read_bytes()
        if identity['receipt'] != CFG['parent'] or hashlib.sha256(raw).hexdigest() != identity['checkpoint']:
            raise ValueError('changed checkpoint')
        model = JointModel(board_layout(), width=cfg['width'])
        model.load_state_dict(torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)['state_dict'])
        model.eval().requires_grad_(False)
        model.policy.requires_grad_(True)
        models = [model, copy.deepcopy(model)]
        opts = [torch.optim.AdamW(m.policy.parameters(), lr=CFG['lr']) for m in models]
        archives, hashes, roles = inventory(root, cfg, stack)
        check_lineage(old, root, recipe('six'), cfg)
        metadata = {r['seed']: r for name in hashes
                    for r in json.loads((root/name/'DONE.json').read_bytes())['outcomes']}
        rng = random.Random(cfg['seed']+1)
        entries = roles['train'].copy()
        rng.shuffle(entries)
        pending = [[], []]
        counts = [0, 0]
        train = {}
        for name, seed in entries:
            meta = metadata[seed]
            if not name.startswith('public-'):
                rng.sample(range(meta['rows']), min(meta['rows'], cfg['uniform_value_rows']))
                continue
            data = unpack(archives[name].read(str(seed)))
            indices = paired(data, cfg, rng, seed)
            train[seed] = indices
            for pair in zip(*(trade_rows(data, idx) for idx in indices), strict=True):
                for j, (row, reply, target) in enumerate(pair):
                    counts[j] += int(reply and target)
                    pending[j].append(row)
                if len(pending[0]) == CFG['batch']:
                    for m, opt, rows in zip(models, opts, pending, strict=True):
                        step(m, opt, rows)
                        rows.clear()
            if len(train)%100 == 0:
                print(len(train), counts, flush=True)
        if pending[0]:
            for m, opt, rows in zip(models, opts, pending, strict=True):
                step(m, opt, rows)
        if len(train)!=1463 or counts[0]!=905:
            raise ValueError('different training sample')
        states = []
        for i, m in enumerate(models):
            path = out/f'policy-{i}.pt'
            publish(path, lambda p, m=m: torch.save(m.policy.state_dict(), p))
            states.append(sha256(path))
        results = {s: evaluate(models, unpack(archives[n].read(str(s))))
                   for n, s in roles['dev'] if n.startswith('public-')}
    with ExitStack() as stack:
        if (len(results)!=76 or set(results)&set(train) or rev!=source_revision()
                or inventory(root, cfg, stack)[1]!=hashes or verify(old, scale, expand, None, stack)[2]!=identity):
            raise ValueError('changed inputs or invalid split')
    report = dict(config=CFG, revision=rev, backend=BACKEND, fit=identity, inputs=hashes, train=train,
                  counts=counts, states=states, dev=results, metrics=summary(results, counts),
                  elapsed_s=time.monotonic()-start, truncated_seeds=[])
    publish(out/'DONE.json', lambda p: p.write_text(json.dumps(report, allow_nan=False)))
    print(report['metrics'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('root', 'old', 'scale', 'expand', 'out'):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
