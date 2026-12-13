"""#172 selective critic pilot (issue comment 7665754574). Never mutate the policy."""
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

from scripts import joint_actor_ablation as ref

PLAN = dict(seed=172309, epochs=6, batch=2048, lr=.001, tail_lr=.0001, clip=1.,
            decay=.01, encoder_batch=512, draws=10000, alpha=.05, min_gain=.0005)


class Tail(nn.Module):
    """After norm1 the last encoder block acts independently on each token."""

    def __init__(self, layer):
        super().__init__()
        if layer.norm_first or layer.activation is not F.relu or layer.dropout.p or layer.dropout2.p:
            raise ValueError('expected post-norm ReLU encoder without FFN dropout')
        self.linear1 = deepcopy(layer.linear1)
        self.linear2 = deepcopy(layer.linear2)
        self.norm2 = deepcopy(layer.norm2)

    def forward(self, x):
        return self.norm2(x + self.linear2(F.relu(self.linear1(x))))


@torch.no_grad()
def tokens(model, graph, history):
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError('requires frozen parent')
    saved = []
    hook = model.global_attention.norm1.register_forward_hook(
        lambda mod, args, out: saved.append(out[:, ref.GLOBAL].contiguous()))
    try:
        final = model.encode(graph, history)[:, ref.GLOBAL].contiguous()
    finally:
        hook.remove()
    before, = saved
    return before.cpu(), final.cpu()


@torch.no_grad()
def extract(model, tail, archives, entries):
    blocks, counts = [], []
    device = model.node_position.device
    peak = 0.
    for start in range(0, len(entries), 48):
        games = []
        for name, seed in entries[start:start+48]:
            d = ref.unpack(archives[name].read(str(seed)))
            idx = ref.turn_rows(d)
            counts.append(len(idx))
            games.append((d['graph'][idx], d['history'][idx], d['labels'][idx]))
        g, h, y = (np.concatenate(a) for a in zip(*games, strict=True))
        if np.any(g[:, ref.GLOBAL, 11]) or np.any(g[:, ref.GLOBAL-3:ref.GLOBAL, 8:18]):
            raise ValueError('unexpected setup or private opponent channels')
        own = g[:, ref.GLOBAL-4]
        public = np.rint(10*own[:, 6]).astype(int)
        total = public + np.rint(5*own[:, 17]).astype(int)
        cache = []
        for i, n in ref.fixed_batches(len(g), PLAN['encoder_batch']):
            before, final = tokens(model, torch.from_numpy(g)[i].to(device),
                                   torch.as_tensor(h, dtype=torch.long)[i].to(device))
            error = (tail(before[:n])-final[:n]).abs().max().item()
            if not error <= .001:
                raise ValueError('cache parity failure')
            peak = max(peak, error)
            cache.append(before[:n])
        blocks.append((torch.cat(cache), torch.as_tensor(y[:, 1], dtype=torch.long),
                       torch.from_numpy(public), torch.from_numpy(total), torch.from_numpy(y[:, 0] < 0)))
        if start % 960 == 0:
            print('encoded', len(counts), sum(counts), flush=True)
    data = tuple(torch.cat(parts) for parts in zip(*blocks, strict=True))
    if not ((data[1] >= 0) & (data[1] < 4)).all():
        raise ValueError('bad relative winner')
    return data, counts, peak


def fit(tail, value, x, y):
    if any(p.requires_grad for p in tail.parameters()):
        raise ValueError('control tail must be frozen')
    arms = nn.ModuleDict(dict(linear=deepcopy(value), tuned=deepcopy(value), tail=deepcopy(tail)))
    arms.requires_grad_(True)
    opt = torch.optim.AdamW([dict(params=arms.linear.parameters()), dict(params=arms.tuned.parameters()),
                             dict(params=arms.tail.parameters(), lr=PLAN['tail_lr'])],
                            lr=PLAN['lr'], weight_decay=PLAN['decay'])
    rng = torch.Generator().manual_seed(PLAN['seed'])
    diagnostics = []
    for epoch in range(PLAN['epochs']):
        norms = []
        for idx in torch.randperm(len(y), generator=rng).split(PLAN['batch']):
            rows, labels = x[idx], y[idx]
            opt.zero_grad(set_to_none=True)
            loss = (F.cross_entropy(arms.linear(tail(rows)), labels)
                    + F.cross_entropy(arms.tuned(arms.tail(rows)), labels))
            loss.backward()
            groups = [list(arms.linear.parameters()), [*arms.tuned.parameters(), *arms.tail.parameters()]]
            norms.append([float(nn.utils.clip_grad_norm_(params, PLAN['clip'], error_if_nonfinite=True))
                          for params in groups])
            opt.step()
        diagnostics.append(dict(steps=len(norms), clip_rate=(np.asarray(norms) > PLAN['clip']).mean(0).tolist()))
        print('epoch', epoch+1, diagnostics[-1], flush=True)
    return arms.eval(), diagnostics


def report(labels, scores, counts, public, total, masked):
    masks = dict(all=public >= 0, public7=public >= 7, total7=total >= 7,
                 public9=public == 9, total9=total == 9, masked=masked)
    # #309's paired bootstrap treats the first score named base as the control.
    paired = dict(base=scores['linear'], tuned=scores['tuned'])
    panels = {}
    for key, mask in masks.items():
        panel = ref.summarize((labels == 0).astype(float), paired, counts, mask, PLAN['alpha'])
        metrics = panel['metrics']
        metrics['linear'] = metrics.pop('base')
        panel['gain'] = metrics['linear']['brier'] - metrics['tuned']['brier']
        panels[key] = panel
    overall = panels['all']
    a = overall['metrics']
    passed = (overall['gain'] >= PLAN['min_gain'] and a['tuned']['gain_lower'] > 0
              and a['tuned']['nll'] <= a['linear']['nll']
              and min(panels[k]['gain'] for k in ('public7', 'total7')) >= 0)
    return dict(panels=panels, advance=bool(passed))


def run(root, full, out):
    start = time.monotonic()
    rev = ref.source_revision()
    if rev['dirty'] or ref.BACKEND != 'cython' or not torch.backends.mps.is_available():
        raise ValueError('clean Cython and MPS required')
    torch.set_num_threads(1)
    torch.manual_seed(PLAN['seed'])
    done = ref.read(full/'DONE.json', ref.PARENT)
    cfg = ref.subset(done)
    model, digest = ref.load('full', full, ref.PARENT)
    model.requires_grad_(False)
    value, tail = deepcopy(model.value), Tail(model.global_attention)
    model.to('mps')
    out.mkdir()
    with ExitStack() as stack:
        archives, hashes, roles = ref.inventory(root, cfg, stack)
        for role, size in [('train', 24963), ('dev', 1314)]:
            if (len(roles[role]) != size or set(roles[role]) !=
                    {(n, s) for n, s in done['roles'][role] if n in cfg['inputs']}):
                raise ValueError('different split')
        train, train_counts, train_peak = extract(model, tail, archives, roles['train'])
        arms, diagnostics = fit(tail, value, *train[:2])
        del train
        path = out/'critics.pt'
        ref.publish(path, lambda p: torch.save(arms.state_dict(), p))
        pin = ref.sha256(path)
        dev, counts, dev_peak = extract(model, tail, archives, roles['dev'])
    x, y, public, total, masked = dev
    with torch.no_grad():
        scores = {k: ref.actor(v).double().numpy() for k, v in
                  dict(linear=arms.linear(tail(x)), tuned=arms.tuned(arms.tail(x))).items()}
    arrays = dict(labels=y.numpy(), public=public.numpy(), total=total.numpy(), masked=masked.numpy())
    result = report(scores=scores, counts=counts, **arrays)
    with ExitStack() as stack:
        if (ref.inventory(root, cfg, stack)[1:] != (hashes, roles) or ref.sha256(full/'DONE.json') != ref.PARENT
                or ref.sha256(path) != pin or ref.source_revision() != rev):
            raise ValueError('changed inputs')
    raw = out/'dev.npz'

    def save(p):
        with p.open('wb') as stream:
            np.savez(stream, **scores, **arrays, counts=counts)

    ref.publish(raw, save)
    result.update(plan=PLAN, parent=ref.PARENT, checkpoint=digest, revision=rev, backend=ref.BACKEND,
                  device='MPS encoder, CPU readouts', roles=roles, inputs=hashes, train_counts=train_counts,
                  max_cache_error=max(train_peak, dev_peak), diagnostics=diagnostics,
                  critics=pin, dev=ref.sha256(raw), elapsed_s=time.monotonic()-start)
    ref.publish(out/'DONE.json', lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print(result['advance'], ref.sha256(out/'DONE.json'))


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
