"""Matched policy-only ablation of recovered T13 decisions on non-T13 DEV games."""
import argparse
from contextlib import ExitStack
import copy
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from catan_ai.engine import BACKEND
from scripts.artifact_guard import publish, refuse_existing, sha256
from scripts.joint_cache import unpack
from scripts.joint_continue import check_lineage
from scripts.joint_fit import inventory, tensors
from scripts.joint_inputs import KINDS
from scripts.joint_model import JointModel
from scripts.joint_panels import recipe, verify
from scripts.joint_recover_bulk import BULK, PLAN, RECIPE, validation
from scripts.t13_policy_data import board_layout
from tools.openhex.arena import source_revision

SOURCES = ('greedy','milestone','t14')
CFG = dict(seed=172246, train=2048, dev=192, per_game=16, replace=4, batch=128, lr=.0001,
           bootstrap=4000, bulk='e72b3be2e8de0def1671a1125aed93b7aa4e40e9',
           validation='68223a817ec7331a52f65ce736d91fbc1115e295332b78d2b1b3c27248a96364',
           gate='Frozen six-source encoder, one pass, matched games and row count. On both Greedy '
                'sources combined require >=1% build-window NLL gain with positive game bootstrap '
                '95% lower bound versus both untouched and matched control. Require <=1% NLL '
                'regression on other decisions for each source and on T14 build windows versus both. '
                'Reused DEV, routing diagnostic only.')


def targets(pin, wanted, cfg):
    path = Path('runs/bulk/DONE.json')
    if sha256(path)!=pin or sha256(RECIPE)!=PLAN['recipe']:
        raise ValueError('wrong recovery inputs')
    r = json.loads(path.read_bytes())
    if (r['plan']!=BULK or r['revision']!=dict(head=CFG['bulk'],dirty=False)
            or r['backend']!='cython' or r['source']!=PLAN['seal'] or r['recipe']!=PLAN['recipe']
            or r['validation']!=CFG['validation'] or r['truncated_seeds'] or r['games']!=80750
            or len(r['parts'])!=17):
        raise ValueError('unverified recovery')
    validation(Path('runs/check.json'),CFG['validation'])
    result = {}
    for i,part in enumerate(r['parts']):
        name = f't13-{i}'
        p = path.parent/(name+'.json')
        if part['name']!=name or part['cache']!=cfg['seal_sha256'][name] or sha256(p)!=part['sha256']:
            raise ValueError('different shard')
        rows = json.loads(p.read_bytes())
        start = 4500000+5000*i
        if [g['seed'] for g in rows]!=[s for s in range(start,start+5000) if s%20!=19]:
            raise ValueError('unexpected split')
        for g in rows:
            if g['seed'] in wanted:
                result[g['seed']] = g['targets']
    if set(result)!=wanted or sha256(path)!=pin:
        raise ValueError('incomplete recovery')
    return result


def windows(data):
    kinds = data['actions'][:,1]
    def has(k):
        return np.diff(np.r_[0,(kinds==KINDS.index(k)).cumsum()][data['offsets']])>0
    return has('end_turn') & (has('build_city') | has('build_settlement'))


def arms(data, labels, seed):
    if seed%20==19:
        raise ValueError('DEV in training')
    ids = data['labels'][:,0]
    sizes = np.diff(data['offsets'])
    build = windows(data)
    if (len(dict(labels))!=len(labels) or any(
            not 0<=i<len(ids) or ids[i]!=-100 or not build[i] or not 0<=t<sizes[i] for i,t in labels)):
        raise ValueError('invalid recovered target')
    rng = random.Random(f"{CFG['seed']}/{seed}")
    pool = np.flatnonzero((ids>=0)&(sizes>1)).tolist()
    base = rng.sample(pool,min(len(pool),CFG['per_game']))
    n = min(CFG['replace'],len(labels),len(base))
    common = [(i,int(ids[i])) for i in base]
    return common,common[:len(base)-n]+rng.sample(labels,n)


def row(data, i, t):
    lo,hi = data['offsets'][i:i+2]
    labels = data['labels'][i].copy()
    labels[0] = t
    return data['graph'][i].copy(), data['history'][i], data['actions'][lo:hi], labels, data['belief'][i]


def train(models, entries, archives, extra):
    optimizers = [torch.optim.AdamW(m.policy.parameters(),lr=CFG['lr']) for m in models]
    pending = [[],[]]
    selections = {}
    def step():
        for m,opt,rows in zip(models,optimizers,pending,strict=True):
            x,y = tensors(rows,'cpu')
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                tokens = m.encode(*x[:2])
            loss = F.cross_entropy(m.policy_logits(tokens,*x[2:]),y['policy'])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.policy.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            rows.clear()
    for name,seed in entries:
        d = unpack(archives[name].read(str(seed)))
        choices = arms(d,extra[seed],seed)
        selections[seed] = choices
        for pair in zip(*choices,strict=True):
            for batch,(i,t) in zip(pending,pair,strict=True):
                batch.append(row(d,i,t))
            if len(pending[0])==CFG['batch']:
                step()
    if pending[0]:
        step()
    return selections


@torch.inference_mode()
def score(models, data):
    ids = data['labels'][:,0]
    build = windows(data)
    indices = np.flatnonzero((ids>=0)&(np.diff(data['offsets'])>1))
    result = []
    for start in range(0,len(indices),CFG['batch']):
        idx = indices[start:start+CFG['batch']]
        x,y = tensors([row(data,i,ids[i]) for i in idx],'cpu')
        tokens = models[0].encode(*x[:2])
        target = y['policy']
        stats = []
        for m in models:
            logits = m.policy_logits(tokens,*x[2:])
            loss = F.cross_entropy(logits,target,reduction='none')
            top = logits.topk(min(4,logits.size(1)),dim=1).indices.eq(target[:,None]).any(1)
            stats.append(list(zip(loss.tolist(),top.tolist(),logits.argmax(1).tolist(),strict=True)))
        result.extend([int(i),bool(build[i]),int(ids[i]),*values]
                      for i,*values in zip(idx,*stats,strict=True))
    return result


def metrics(results):
    if set(results)!=set(SOURCES):
        raise ValueError('missing evaluation source')
    stats = {}
    passed = True
    rng = np.random.default_rng(CFG['seed'])
    for group in (*SOURCES,'combined'):
        games = [g for k in (SOURCES[:2] if group=='combined' else [group]) for g in results[k].values()]
        draw = rng.integers(len(games),size=(CFG['bootstrap'],len(games)))
        for build in (False,True):
            rows = [[r for r in g if r[1]==build] for g in games]
            total = sum(map(len,rows))
            losses = np.array([[sum(r[j][0] for r in game) for j in (3,4,5)] for game in rows])
            if not total or not np.isfinite(losses).all() or (losses<0).any():
                raise ValueError('invalid panel')
            sampled = losses[draw].sum(1)
            if (sampled[:,:2]<=0).any():
                raise ValueError('empty sample')
            gain = 1-losses[:,2].sum()/losses[:,:2].sum(0)
            bounds = np.quantile(1-sampled[:,2:]/sampled[:,:2],[.025,.975],axis=0)
            key = group+('/build' if build else '/other')
            stats[key] = dict(n=total,nll=(losses.sum(0)/total).tolist(),gain=gain.tolist(),
                              ci95=bounds.tolist(),top4=[sum(r[j][1] for g in rows for r in g)/total
                                                        for j in (3,4,5)])
            if key=='combined/build':
                passed &= min(gain)>=.01 and min(bounds[0])>0
            elif not build or group=='t14':
                passed &= min(gain)>=-.01
    return dict(stats=stats,passed=bool(passed))


def run(pin,out):
    refuse_existing(out)
    rev = source_revision()
    if rev['dirty'] or BACKEND!='cython':
        raise ValueError('requires clean Cython')
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(CFG['seed'])
    cfg = recipe('continue')
    def inputs(stack):
        _,_,identity = verify(Path('runs/mixed'),Path('runs/scale'),Path('runs/expand'),Path('runs/six'),stack)
        check_lineage(Path('runs/mixed'),Path('runs/input'),recipe('six'),cfg)
        return identity,inventory(Path('runs/input'),cfg,stack)
    with ExitStack() as stack:
        identity,(archives,hashes,roles) = inputs(stack)
        rng = random.Random(CFG['seed'])
        entries = rng.sample([e for e in roles['train'] if e[0].startswith('t13-')],CFG['train'])
        extra = targets(pin,{s for _,s in entries},cfg)
        model = JointModel(board_layout(),width=64)
        checkpoint = Path('runs/six/epoch-2.pt')
        if sha256(checkpoint)!=identity['checkpoint']:
            raise ValueError('changed model')
        model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)['state_dict'])
        model.requires_grad_(False).eval()
        models = [model,copy.deepcopy(model),copy.deepcopy(model)]
        for m in models[1:]:
            m.policy.requires_grad_(True)
        selections = train(models[1:],entries,archives,extra)
        out.mkdir()
        weights = []
        for i,m in enumerate(models[1:]):
            path = out/f'policy-{i}.pt'
            publish(path,lambda p,m=m:torch.save(m.policy.state_dict(),p))
            weights.append(sha256(path))
        results = {}
        for source in SOURCES:
            dev = rng.sample([e for e in roles['dev'] if e[0].startswith(source+'-')],CFG['dev'])
            results[source] = {s:score(models,unpack(archives[n].read(str(s)))) for n,s in dev}
            print(source,len(dev),flush=True)
    with ExitStack() as stack:
        parent,(_,current,_) = inputs(stack)
        if (identity!=parent or hashes!=current or source_revision()!=rev
                or targets(pin,set(extra),cfg)!=extra):
            raise ValueError('inputs changed')
    summary = metrics(results)
    report = dict(config=CFG,revision=rev,parent=identity,inputs=hashes,bulk=pin,weights=weights,backend=BACKEND,
                  selections=selections,results=results,truncated_seeds=[],elapsed_s=time.monotonic()-start,**summary)
    publish(out/'DONE.json',lambda p:p.write_text(json.dumps(report,allow_nan=False)))
    print(summary['passed'],summary['stats']['combined/build'])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('pin')
    parser.add_argument('out',type=Path)
    run(**vars(parser.parse_args()))
