"""Fit a conditional counteroffer scorer without changing the decision to counter."""
import argparse
import copy
from contextlib import ExitStack
import hashlib
import io
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from catan_ai.engine import BACKEND
from scripts.artifact_guard import publish, sha256
from scripts.joint_cache import unpack
from scripts.joint_fit import KINDS, inventory, tensors
from scripts.joint_model import JointModel
from scripts.joint_panels import recipe, verify
from scripts.joint_quota import masks, trade_rows
from scripts.t13_policy_data import board_layout
from tools.openhex.arena import source_revision

CFG = dict(seed=172234, batch=64, lr=.0003, bootstrap=5000,
           baseline='1774be6270e47686846a4416f392dcca168b49f1e4c6402baf7d4e2d58ae46c6',
           gate='One pass over every supervised public training counter. Require positive paired '
                '95% game-bootstrap lower bound on counter NLL gain, conditional top-1 no worse, '
                'no ordinary proposal change, reply NLL no worse and mass error <= 2e-6. '
                'Reused #230 DEV, exploratory only.')


def counter_mask(actions, legal):
    kind = actions[:, :, 1]
    reply = ((kind == KINDS.index('reject_trade')) & legal).any(1, keepdim=True)
    return reply & legal & (kind == KINDS.index('offer_trade'))


def redistribute(base, specialist, mask):
    """Preserve logsumexp of legal counter logits, including mixed batches without counters."""
    def total(x):
        return x.masked_fill(~mask, -torch.inf).logsumexp(1, keepdim=True)
    active = mask.any(1, keepdim=True)
    delta = torch.where(active, total(base), 0.) - torch.where(active, total(specialist), 0.)
    return torch.where(mask, specialist + delta, base)


def fit_batch(model, optimizer, rows):
    x, y = tensors(rows, 'cpu')
    mask = counter_mask(*x[2:])
    if not mask.gather(1, y['policy'][:, None]).all():
        raise ValueError('not a counter target')
    optimizer.zero_grad(set_to_none=True)
    logits = model.policy_logits(model.encode(*x[:2]), *x[2:])
    loss = F.cross_entropy(logits.masked_fill(~mask, -torch.inf), y['policy'])
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()


@torch.inference_mode()
def evaluate(base, specialist, data):
    totals = np.zeros((3, 3))
    hits = np.zeros(2)
    error = 0.
    rows = list(trade_rows(data, range(len(data['labels']))))
    for start in range(0, len(rows), CFG['batch']):
        part = rows[start:start+CFG['batch']]
        x, y = tensors([row for row, _, _ in part], 'cpu')
        tokens = base.encode(*x[:2])
        mask = counter_mask(*x[2:])
        old = base.policy_logits(tokens, *x[2:])
        new = redistribute(old, specialist.policy_logits(tokens, *x[2:]), mask)
        if not torch.equal(old[~mask], new[~mask]):
            raise ValueError('changed non-counter logits')
        diff = ((old.softmax(1)-new.softmax(1))*mask).sum(1)
        if not torch.isfinite(diff).all():
            raise ValueError('nonfinite probabilities')
        error = max(error, diff.abs().max().item())
        targets = y['policy']
        reply = mask.any(1)
        counter = mask.gather(1, targets[:, None]).flatten()
        for j, scores in enumerate((old, new)):
            losses = F.cross_entropy(scores, targets, reduction='none')
            for i, group in enumerate((~reply, reply, counter)):
                totals[i, 0] += int(group.sum()) if j == 0 else 0
                totals[i, j+1] += losses[group].double().sum().item()
            pick = scores.masked_fill(~mask, -torch.inf).argmax(1)
            hits[j] += int(((pick == targets) & counter).sum())
    return dict(totals=totals.tolist(), hits=hits.tolist(), mass_error=error)


def summarize(results):
    values = np.asarray([v['totals'] for v in results.values()])
    error = max(v['mass_error'] for v in results.values())
    totals = values.sum(0)
    ids = np.random.default_rng(CFG['seed']).integers(len(values), size=(CFG['bootstrap'], len(values)))
    sample = values[ids].sum(1)
    if not np.isfinite(values).all() or (sample[:, :, :2] <= 0).any() or not np.isfinite(error):
        raise ValueError('invalid DEV data')
    ci = np.quantile(1-sample[:, :, 2]/sample[:, :, 1], [.025, .975], axis=0)
    hits = np.sum([v['hits'] for v in results.values()], axis=0)/totals[2, 0]
    passed = (ci[0, 2]>0 and hits[1]>=hits[0] and totals[0, 1]==totals[0, 2]
              and totals[1, 2]<=totals[1, 1] and error<=2e-6)
    return dict(groups=['ordinary', 'reply', 'counter'], n=totals[:, 0].tolist(),
                nll=(totals[:, 1:]/totals[:, :1]).tolist(), gain_ci95=ci.T.tolist(),
                conditional_top1=hits.tolist(), max_mass_error=error, passed=bool(passed))


def checked(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError('artifact changed')
    return raw


def run(root, old, scale, expand, quota, out):
    start = time.monotonic()
    rev = source_revision()
    if rev['dirty'] or BACKEND != 'cython':
        raise ValueError('requires clean Cython')
    out.mkdir(exist_ok=False, parents=True)
    parent = json.loads(checked(quota/'DONE.json', CFG['baseline']))
    cfg = recipe('continue')
    torch.manual_seed(CFG['seed'])
    torch.set_num_threads(1)
    with ExitStack() as stack:
        _, _, identity = verify(old, scale, expand, None, stack)
        archives, hashes, roles = inventory(root, cfg, stack)
        if identity != parent['fit'] or hashes != parent['inputs']:
            raise ValueError('different inputs')
        model = JointModel(board_layout(), width=cfg['width'])
        raw = checked(expand/'epoch-2.pt', identity['checkpoint'])
        model.load_state_dict(torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)['state_dict'])
        policy = checked(quota/'policy-0.pt', parent['states'][0])
        model.policy.load_state_dict(torch.load(io.BytesIO(policy), map_location='cpu', weights_only=True))
        model.eval().requires_grad_(False)
        specialist = copy.deepcopy(model)
        specialist.policy.requires_grad_(True)
        optimizer = torch.optim.AdamW(specialist.policy.parameters(), lr=CFG['lr'])
        entries = {k: [(n,s) for n,s in roles[k] if n.startswith('public-')] for k in ('train','dev')}
        for k, pairs in entries.items():
            if sorted(str(s) for _,s in pairs)!=sorted(parent[k]):
                raise ValueError('changed roles')
        random.Random(CFG['seed']).shuffle(entries['train'])
        pending, train = [], {}
        for name, seed in entries['train']:
            data = unpack(archives[name].read(str(seed)))
            reply, _, target = masks(data)
            idx = train[seed] = np.flatnonzero(reply & target).tolist()
            for row, _, _ in trade_rows(data, idx):
                pending.append(row)
                if len(pending)==CFG['batch']:
                    fit_batch(specialist, optimizer, pending)
                    pending.clear()
            if len(train)%100==0:
                print(len(train), flush=True)
        if pending:
            fit_batch(specialist, optimizer, pending)
        if sum(map(len, train.values()))!=19367:
            raise ValueError('incomplete counter corpus')
        path = out/'counter.pt'
        publish(path, lambda p: torch.save(specialist.policy.state_dict(), p))
        results = {s: evaluate(model, specialist, unpack(archives[n].read(str(s)))) for n,s in entries['dev']}
    with ExitStack() as stack:
        if (set(results)&set(train) or rev!=source_revision() or inventory(root, cfg, stack)[1]!=hashes
                or verify(old, scale, expand, None, stack)[2]!=identity):
            raise ValueError('changed inputs or invalid split')
    report = dict(config=CFG, revision=rev, backend=BACKEND, fit=identity, inputs=hashes, train=train,
                  specialist=sha256(path), dev=results, metrics=summarize(results),
                  elapsed_s=time.monotonic()-start, truncated_seeds=[])
    publish(out/'DONE.json', lambda p: p.write_text(json.dumps(report, allow_nan=False)))
    print(report['metrics'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('root', 'old', 'scale', 'expand', 'quota', 'out'):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
