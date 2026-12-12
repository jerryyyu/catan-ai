"""Audit #229 training exposure, replacing only forced ordinary policy draws."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import io
import json
from pathlib import Path
import random
import time

import numpy as np

from catan_ai.engine import BACKEND
from scripts.artifact_guard import publish, refuse_existing, sha256
from scripts.joint_fit import HEADS, KINDS, inventory, select
from tools.openhex.arena import source_revision

RECIPE = Path('experiments/joint-172-continue.json')
PLAN = dict(seed=172242, games_per_source=256, bootstrap=4000,
            recipe='c41d2470de7c2be6025961cf84128940d2319496eba08eb4f2ed03050f7336e0',
            gate='Fixed total rows and protected uniform and placement rows. For both Greedy sources '
                 'require paired 95% lower gain above 10% on city or development opportunity rows '
                 'and no loss of any multi-option policy targets. Sampling feasibility only.')
KINDS_OF_INTEREST = ('build_city','buy_development','play_development')


def menus(data):
    offsets = data['offsets']
    labels = data['labels'][:,0]
    actions = data['actions']
    size = np.diff(offsets)
    if (len(size)!=len(labels) or offsets[0] or offsets[-1]!=len(actions) or (size<0).any()
            or not ((labels==-100) | ((labels>=0)&(labels<size))).all()):
        raise ValueError('invalid menu')
    supervised = labels>=0
    ordinary = np.zeros(len(size),bool)
    target = np.full(len(size),-1)
    chosen = actions[offsets[:-1][supervised]+labels[supervised]]
    ordinary[supervised] = chosen[:,5]==HEADS.index('policy')
    target[supervised] = chosen[:,1]
    options = {}
    for name in KINDS_OF_INTEREST:
        count = np.r_[0,(actions[:,1]==KINDS.index(name)).cumsum()]
        options[name] = np.diff(count[offsets])>0
    return size, ordinary, target, options


def swap(data, selected, uniform, rng):
    size, ordinary, _, options = menus(data)
    protected = set(uniform) | set(np.flatnonzero(data['labels'][:,2]>=0))
    old = set(selected)
    forced = sorted((old-protected) & set(np.flatnonzero(ordinary & (size==1))))
    # Select menus with the option regardless of whether the teacher took it.
    interesting = np.logical_or.reduce(list(options.values()))
    candidates = sorted(set(np.flatnonzero(ordinary & (size>1) & interesting))-old)
    n = min(len(forced),len(candidates))
    new = (old-set(rng.sample(forced,n))) | set(rng.sample(candidates,n))
    if len(old)!=len(new) or (old & protected)-new or any(size[i]!=1 for i in old-new):
        raise ValueError('changed protected draw')
    return sorted(map(int,new))


def measure(data, indices):
    size, _, target, options = menus(data)
    keep = np.zeros(len(size),bool)
    keep[indices] = True
    valid = keep & (size>1) & (target>=0)
    result = dict(rows=len(indices), choices=int(valid.sum()),
                  forced=int((keep & (size==1) & (target>=0)).sum()),
                  opportunities=int((valid & np.logical_or.reduce(list(options.values()))).sum()))
    for name, present in options.items():
        result[name] = dict(available=int((present & valid).sum()),
                            taken=int((valid & (target==KINDS.index(name))).sum()),
                            masked=int((present & keep & (target<0)).sum()))
    return result


def summarize(rows):
    counts = np.array([[r[k]['opportunities'] for k in ('all','base','swap')] for r in rows])
    rng = np.random.default_rng(PLAN['seed'])
    sample = counts[rng.integers(len(rows), size=(PLAN['bootstrap'],len(rows)))].sum(1)
    if (sample[:,1]==0).any():
        raise ValueError('empty opportunity baseline')
    ci = np.quantile(sample[:,2]/sample[:,1]-1,[.025,.975])
    return dict(opportunities=counts.sum(0).tolist(), gain_ci95=ci.tolist())


def run(root, out):
    refuse_existing(out)
    start = time.monotonic()
    revision = source_revision()
    if BACKEND!='cython' or revision['dirty'] or sha256(RECIPE)!=PLAN['recipe']:
        raise ValueError('requires pinned recipe and clean Cython')
    cfg = json.loads(RECIPE.read_bytes())
    results = defaultdict(list)
    with ExitStack() as stack:
        archives, hashes, roles = inventory(root,cfg,stack)
        groups = defaultdict(list)
        sizes = {}
        for name in archives:
            seal = root/name/'DONE.json'
            outcome = json.loads(seal.read_bytes())['outcomes']
            if sha256(seal)!=hashes[name]:
                raise ValueError('seal changed')
            sizes.update({g['seed']:g['rows'] for g in outcome})
        entries = list(roles['train'])
        for name,seed in entries:
            groups[name.split('-')[0]].append(seed)
        sample = random.Random(PLAN['seed'])
        chosen = {s for key in sorted(groups) for s in sample.sample(groups[key],PLAN['games_per_source'])}
        # Reproduce the exact global shuffle and uniform draws. Each route
        # uses its own per-game permutation stream in the pinned recipe.
        rng = random.Random(cfg['seed']+1)
        rng.shuffle(entries)
        for name,seed in entries:
            n = sizes[seed]
            if seed in chosen:
                copy = random.Random(0)
                copy.setstate(rng.getstate())
            uniform = rng.sample(range(n),min(n,cfg['uniform_value_rows']))
            if seed not in chosen:
                continue
            with np.load(io.BytesIO(archives[name].read(str(seed))),allow_pickle=False) as raw:
                data = {k:raw[k] for k in ('offsets','labels','actions')}
            cycle = (random.Random(f"{cfg['seed']}/{seed}"),1)
            base = select(data,cfg,copy,cycle)
            if n!=len(data['labels']) or copy.getstate()!=rng.getstate() or not set(uniform)<=set(base):
                raise ValueError('sampler drift')
            new = swap(data,base,uniform,random.Random(f"opportunity/{seed}"))
            results[name.split('-')[0]].append(dict(seed=seed,all=measure(data,range(n)),
                                                  base=measure(data,base),swap=measure(data,new)))
    with ExitStack() as stack:
        if inventory(root,cfg,stack)[1]!=hashes or source_revision()!=revision or sha256(RECIPE)!=PLAN['recipe']:
            raise ValueError('changed inputs')
    summary = {k:summarize(v) for k,v in results.items()}
    passed = all(summary[k]['gain_ci95'][0]>.10 for k in ('greedy','milestone'))
    report = dict(plan=PLAN,revision=revision,backend=BACKEND,inputs=hashes,results=results,
                  summary=summary,passed=passed,truncated_seeds=[],elapsed_s=time.monotonic()-start)
    publish(out,lambda p:p.write_text(json.dumps(report,allow_nan=False)))
    print(summary,passed)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    run(args.root,args.out)
