"""Fit a three-class residual head on the frozen joint graph and public first replies."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from catan_ai.engine import BACKEND, COSTS, RESOURCES
from catan_ai.unified_graph_features import GLOBAL, PLAYER_START
from scripts.artifact_guard import publish, sha256
from scripts.joint_cache import unpack
from scripts.joint_counter_live import SEAL, checked, load
from scripts.joint_fit import inventory, tensors
from scripts.joint_panels import recipe
from scripts.joint_quota import masks, trade_rows
from scripts.joint_reply_audit import classes, summary

from tools.openhex.arena import source_revision

CFG = dict(seed=172239, epochs=4, batch=512, lr=.001, bootstrap=5000, parent=SEAL,
           panel='931cb2f45dbc44c5d2b6724c16f64cf39e74cd2d8f660f3efcbe5e4533303916',
           gate='All supervised public training replies with counter options, natural frequencies. '
                'Require game-bootstrap 95% lower bound on three-class NLL gain >0, no worse '
                'accept and counter Brier, and higher acceptance F1 on reused #237 DEV. '
                'Class argmax, no threshold tuning. Exploratory only.')


def features(graph, tokens, logits, counts):
    """Proposer gives receive; actor pays requested resources. Never read opponent hands."""
    root = graph[:, GLOBAL]
    own = graph[:, PLAYER_START]
    hand = (own[:, 8:13]*10).round()
    receive = (root[:, 23:28]*5).round()
    pay = (root[:, 28:33]*5).round()
    if not torch.equal((hand>=pay).all(1), counts[:, 1]>0):
        raise ValueError('accept mask disagrees with hand')
    after = hand-pay+receive
    costs = hand.new_tensor([[COSTS[k].get(r, 0) for r in RESOURCES]
                             for k in ('road','settlement','city','development')])

    def deficit(cards):
        return (costs[None]-cards[:, None, :]).clamp_min(0).sum(2)

    owner = (root[:, 33]*3).round().long()
    if not ((owner>=1)&(owner<=3)).all():
        raise ValueError('invalid proposer')
    seat = PLAYER_START+owner
    batch = torch.arange(len(owner), device=graph.device)
    old, new = deficit(hand), deficit(after)
    relative = (logits-logits[:, :1]).masked_fill(counts==0, 0.)
    return torch.cat([tokens[:, GLOBAL], tokens[:, PLAYER_START], tokens[batch, seat],
                      own[:, 4:18], graph[batch, seat, 4:8], root[:, 16:23],
                      hand, receive, pay, hand-pay, after, old, new, old-new,
                      (new==0).float(), relative, counts.float().log1p()], 1)


class ResponseHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.Linear(64, 3))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, logits):
        return logits+self.net(x)


@torch.no_grad()
def extract(base, data):
    indices = np.flatnonzero(masks(data)[0])
    rows = [r for r, _, _ in trade_rows(data, indices)]
    blocks = []
    for i in range(0, len(rows), 64):
        x, y = tensors(rows[i:i+64], 'cpu')
        tokens = base.encode(*x[:2])
        logits, mask = classes(base.policy_logits(tokens, *x[2:]), *x[2:])
        target = mask.gather(2, y['policy'][:, None, None].expand(-1,3,1)).squeeze(2)
        if not (target.sum(1)==1).all():
            raise ValueError('invalid label')
        blocks.append((features(x[0], tokens, logits, mask.sum(2)), logits, target.long().argmax(1)))
    return indices.tolist(), blocks


def train(x, logits, labels):
    model = ResponseHead(x.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG['lr'])
    losses = []
    for _ in range(CFG['epochs']):
        total = 0.
        for idx in torch.randperm(len(x)).split(CFG['batch']):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[idx], logits[idx]), labels[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += loss.item()*len(idx)
        losses.append(total/len(x))
    return model.eval(), losses


def metrics(games):
    counts = []
    for rows in games.values():
        loss = [sum(-np.log(row[j][row[2]]) for row in rows) for j in (0,1)]
        counts.append(loss)
    values = np.asarray(counts)
    draw = np.random.default_rng(CFG['seed']).integers(len(values),size=(CFG['bootstrap'],len(values)))
    sample = values[draw].sum(1)
    if not np.isfinite(values).all() or (sample[:, 0]<=0).any():
        raise ValueError('invalid losses')
    ci = np.quantile(1-sample[:, 1]/sample[:, 0], [.025,.975])
    rows = [r for group in games.values() for r in group]
    stats = [summary([r[j] for r in rows], [r[3] for r in rows], [r[2] for r in rows]) for j in (0,1)]
    f1 = [2*s['accept_trade']['true_positive']/(s['accept_trade']['picked']+s['accept_trade']['actual'])
          for s in stats]
    passed = ci[0]>0 and f1[1]>f1[0] and all(stats[1][k]['brier_sum']<=stats[0][k]['brier_sum']
                                             for k in ('accept_trade','offer_trade'))
    return dict(n=len(rows), nll=(values.sum(0)/len(rows)).tolist(), gain_ci95=ci.tolist(),
                accept_f1=f1, stats=stats, passed=bool(passed))


def inputs(stack):
    cfg = recipe('continue')
    cfg['inputs'] = [n for n in cfg['inputs'] if n.startswith('public-')]
    for k in ('shard_revisions','seal_sha256','seed_sha256','source_sha256'):
        cfg[k] = {n:cfg[k][n] for n in cfg['inputs']}
    archives, hashes, roles = inventory(Path('runs/input'), cfg, stack)
    parent = json.loads(checked(Path('runs/models/rank/DONE.json'), SEAL))
    if any(h!=parent['inputs'][n] for n,h in hashes.items()):
        raise ValueError('changed public input')
    for role in ('train','dev'):
        if {str(s) for _,s in roles[role]}!=set(parent[role]):
            raise ValueError('changed split')
    return archives, hashes, roles


def run(out):
    start = time.monotonic()
    revision = source_revision()
    if revision['dirty'] or BACKEND!='cython':
        raise ValueError('requires clean Cython')
    out.mkdir(exist_ok=False)
    torch.manual_seed(CFG['seed'])
    base, _ = load('runs/models')
    panel = json.loads(checked(Path('runs/panel-1.json'), CFG['panel']))
    with ExitStack() as stack:
        archives, hashes, roles = inputs(stack)
        if hashes!=panel['inputs']:
            raise ValueError('panel mismatch')
        train_rows, blocks = {}, []
        for n,s in roles['train']:
            idx, batch = extract(base, unpack(archives[n].read(str(s))))
            train_rows[s] = idx
            blocks.extend(batch)
            if len(train_rows)%100==0:
                print(len(train_rows),len(blocks),flush=True)
        x, z, y = [torch.cat(items) for items in zip(*blocks,strict=True)]
        del blocks
        if int((y==2).sum())!=19367:
            raise ValueError('missing counters')
        model, losses = train(x, z, y)
        path = out/'response.pt'
        publish(path, lambda p: torch.save(dict(width=x.shape[1], state=model.state_dict()),p))
        results = {}
        with torch.no_grad():
            for n,s in roles['dev']:
                idx, batch = extract(base, unpack(archives[n].read(str(s))))
                ref = panel['games'][str(s)]
                if idx!=ref['indices']:
                    raise ValueError('different DEV menu')
                rows = []
                for a,b,c in batch:
                    pred = model(a,b).softmax(1)
                    rows.extend(zip(b.softmax(1).tolist(),pred.tolist(),c.tolist(),b.isfinite().tolist(),strict=True))
                for (old,_,label,legal),(prob,opts,target) in zip(rows,ref['records'],strict=True):
                    if label!=target or old!=prob or legal!=list(map(bool,opts)):
                        raise ValueError('baseline replay changed')
                results[s] = rows
    with ExitStack() as stack:
        if inputs(stack)[1]!=hashes or revision!=source_revision():
            raise ValueError('inputs changed')
    report = dict(config=CFG,revision=revision,backend=BACKEND,inputs=hashes,train=train_rows,
                  train_counts=torch.bincount(y).tolist(),dev=results,losses=losses,checkpoint=sha256(path),
                  metrics=metrics(results),truncated_seeds=[],elapsed_s=time.monotonic()-start)
    publish(out/'DONE.json',lambda p:p.write_text(json.dumps(report,allow_nan=False)))
    print(report['metrics'])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    run(parser.parse_args().out)
