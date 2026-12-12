"""Correct settlement frequency in the exact #246 recovered training sample."""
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
from torch.nn import functional as F

from scripts.joint_build_transfer import (
    BACKEND, CFG, KINDS, SOURCES, JointModel, arms, board_layout, check_lineage, inventory,
    metrics, publish, recipe, refuse_existing, row, score, sha256, source_revision,
    targets, tensors, unpack, verify,
)

PLAN = dict(seed=172258, calibration=1024, transfer='83231672690032049e14a2106300ba0b8c3b980dbfb0a69f635ed1e0a63863e0',
            revision='409c2813e9478a6eb0b75e6d16ac883c2262baeb',
            gate='Use #246 gates vs frozen, matched control and unweighted recovered on '
                 'DEV games disjoint from #246. Only settlement-without-city rows reweighted. '
                 'Greedy TRAIN frequency includes offers as nonsettlements. No promotion.')


def category(options, target):
    kinds = options[:, 1]
    if not 0 <= target < len(kinds):
        raise ValueError('invalid target')
    if (KINDS.index('end_turn') not in kinds or KINDS.index('build_city') in kinds
            or KINDS.index('build_settlement') not in kinds):
        return None
    return int(kinds[target] == KINDS.index('build_settlement'))


def counts(entries, archives, selected=None):
    result = [0, 0]
    for name, seed in entries:
        if seed % 20 == 19:
            raise ValueError('DEV in calibration')
        with np.load(io.BytesIO(archives[name].read(str(seed))), allow_pickle=False) as d:
            actions, offsets, labels = d['actions'], d['offsets'], d['labels'][:, 0]
            pairs = selected[seed] if selected is not None else enumerate(labels)
            for i, t in pairs:
                if t < 0:
                    continue
                key = category(actions[offsets[i]:offsets[i+1]], t)
                if key is not None:
                    result[key] += 1
    return result


def ratios(source, target):
    if min(*source, *target) <= 0:
        raise ValueError('empty stratum')
    return [(b/sum(target))/(a/sum(source)) for a,b in zip(source,target,strict=True)]


def fit(model, entries, archives, selections, weights):
    model.policy.requires_grad_(True)
    opt = torch.optim.AdamW(model.policy.parameters(), lr=CFG['lr'])
    batch, scale = [], []

    def step():
        x,y = tensors(batch, 'cpu')
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            tokens = model.encode(*x[:2])
        losses = F.cross_entropy(model.policy_logits(tokens,*x[2:]), y['policy'], reduction='none')
        (losses*torch.tensor(scale)).mean().backward()
        torch.nn.utils.clip_grad_norm_(model.policy.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        batch.clear()
        scale.clear()

    for name,seed in entries:
        d = unpack(archives[name].read(str(seed)))
        for i,t in selections[seed]:
            item = row(d,i,t)
            key = category(item[2],t) if d['labels'][i,0] == -100 else None
            scale.append(1. if key is None else weights[key])
            batch.append(item)
            if len(batch)==CFG['batch']:
                step()
    if batch:
        step()


def compare(results):
    def paired(control):
        return {src:{seed:[[*r[:4],r[control],r[6]] for r in rows] for seed,rows in games.items()}
                for src,games in results.items()}
    a,b = metrics(paired(4)),metrics(paired(5))
    return dict(matched=a,unweighted=b,passed=a['passed'] and b['passed'])


def run(out):
    refuse_existing(out)
    start = time.monotonic()
    rev = source_revision()
    if rev['dirty'] or BACKEND!='cython':
        raise ValueError('clean Cython required')
    torch.set_num_threads(1)
    torch.manual_seed(CFG['seed'])
    folder=Path('runs/transfer1')
    path=folder/'DONE.json'
    if sha256(path)!=PLAN['transfer']:
        raise ValueError('unverified reference')
    ref=json.loads(path.read_bytes())
    cfg=recipe('continue')
    if ref['config']!=CFG or ref['revision']!=dict(head=PLAN['revision'],dirty=False):
        raise ValueError('changed reference config')

    def inputs(stack):
        _,_,identity=verify(Path('runs/mixed'),Path('runs/scale'),Path('runs/expand'),Path('runs/six'),stack)
        check_lineage(Path('runs/mixed'),Path('runs/input'),recipe('six'),cfg)
        archives,hashes,roles=inventory(Path('runs/input'),cfg,stack)
        if identity!=ref['parent'] or hashes!=ref['inputs'] or sha256(path)!=PLAN['transfer']:
            raise ValueError('changed inputs')
        return archives,roles

    with ExitStack() as stack:
        archives,roles=inputs(stack)
        entries=random.Random(CFG['seed']).sample([e for e in roles['train'] if e[0].startswith('t13-')],CFG['train'])
        rng=random.Random(PLAN['seed'])
        calibration=[e for src in SOURCES[:2] for e in rng.sample(
            [e for e in roles['train'] if e[0].startswith(src+'-')],PLAN['calibration'])]
        extra=targets(ref['bulk'],{s for _,s in entries},cfg)
        selections,substitutions={},{}
        for name,s in entries:
            with np.load(io.BytesIO(archives[name].read(str(s))),allow_pickle=False) as z:
                a,b=arms(z,extra[s],s)
            if json.loads(json.dumps([a,b]))!=ref['selections'][str(s)]:
                raise ValueError('changed arm')
            selections[s]=b
            substitutions[s]=[pair for pair in b if pair not in a]
        source=counts(entries,archives,substitutions)
        target=counts(calibration,archives)
        weights=ratios(source,target)
        print(source,target,weights,flush=True)
        base=JointModel(board_layout(),width=64)
        base.load_state_dict(torch.load('runs/six/epoch-2.pt',map_location='cpu',weights_only=True)['state_dict'])
        base.requires_grad_(False).eval()
        models=[base]
        for i,pin in enumerate(ref['weights']):
            p=folder/f'policy-{i}.pt'
            if sha256(p)!=pin:
                raise ValueError('changed control')
            m=copy.deepcopy(base)
            m.policy.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
            models.append(m)
        candidate=copy.deepcopy(base)
        fit(candidate,entries,archives,selections,weights)
        models.append(candidate)
        out.mkdir()
        p=out/'policy.pt'
        publish(p,lambda f:torch.save(candidate.policy.state_dict(),f))
        digest=sha256(p)
        results={}
        for src in SOURCES:
            pool=[e for e in roles['dev'] if e[0].startswith(src+'-') and str(e[1]) not in ref['results'][src]]
            dev=rng.sample(pool,CFG['dev'])
            results[src]={s:score(models,unpack(archives[n].read(str(s)))) for n,s in dev}
            print(src,len(dev),flush=True)
    with ExitStack() as stack:
        inputs(stack)
    if source_revision()!=rev or sha256(p)!=digest:
        raise ValueError('changed fit')
    summary=compare(results)
    report=dict(plan=PLAN,config=CFG,revision=rev,backend=BACKEND,checkpoint=digest,
                calibration=calibration,source=source,target=target,weights=weights,results=results,
                elapsed_s=time.monotonic()-start,truncated_seeds=[],**summary)
    publish(out/'DONE.json',lambda f:f.write_text(json.dumps(report,allow_nan=False)))
    print(summary['passed'],summary['matched']['stats']['combined/build'])


if __name__=='__main__':
    run(Path(sys.argv[1]))
