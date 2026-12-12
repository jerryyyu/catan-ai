"""Can a learned hand estimate identify a better steal on fixed Greedy robber tiles?"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import numpy as np
import torch

from catan_ai.engine import COSTS, RESOURCES
from scripts import joint_belief as b

PLAN = dict(seed=172275, bootstrap=4000, games=401, costs=['settlement', 'city', 'development'],
            gate='All multi-victim steals at fixed teacher tiles. Require game-bootstrap 95% lower '
                 'bound above +1pp vs same-model policy in probability of newly affordable costs '
                 'and at least 50 changes across 20 games. Does not test legality of subsequent '
                 'builds, opponent denial, production comparison or playing strength.')


def useful(hand):
    """A resource is useful once even if it completes multiple costs."""
    return np.array([any(all(hand[j]+int(j==i) >= cost.get(r, 0) for j,r in enumerate(RESOURCES))
                         and hand[i] < cost.get(card, 0) for cost in (COSTS[k] for k in PLAN['costs']))
                     for i,card in enumerate(RESOURCES)])


def choose(policy, belief, victims, wanted):
    if (len(victims) < 2 or len(set(victims)) != len(victims) or any(v not in range(3) for v in victims)
            or not np.isfinite(policy).all() or not np.isfinite(belief).all()):
        raise ValueError('invalid victim menu')
    old = int(np.argmax(policy))
    gains = belief[victims] @ wanted
    new = max(range(len(victims)), key=lambda i: (gains[i], policy[i]))
    return old, new


@torch.inference_mode()
def game(model, data):
    graph = data['graph']
    idx = np.flatnonzero((graph[:, b.GLOBAL, b.PHASES.index('steal')] == 1) &
                         (np.diff(data['offsets']) > 1))
    result = dict(n=len(idx), useful=0, changed=0, policy=0., belief=0., teacher=0., ceiling=0.)
    if not len(idx):
        return result
    g = graph[idx]
    if g[:, b.PLAYER_START+1:b.GLOBAL, 8:18].any():
        raise ValueError('opponent private input')
    tokens = model.encode(torch.from_numpy(g), torch.as_tensor(data['history'][idx], dtype=torch.long))
    others = tokens[:, b.PLAYER_START+1:b.GLOBAL]
    pairs = torch.cat((others, tokens[:, b.GLOBAL:b.GLOBAL+1].expand_as(others)), -1)
    prob = model.belief(pairs).double().softmax(-1).numpy()
    for j,i in enumerate(idx):
        lo,hi = data['offsets'][i:i+2]
        options = data['actions'][lo:hi].astype(np.int64)
        if not np.all(options[:, 1] == b.KINDS.index('steal')):
            raise ValueError('wrong phase')
        victims = (options[:, 0]-b.PLAYER_START-1).tolist()
        policy = model.policy_logits(tokens[j:j+1], torch.from_numpy(options)[None],
                                     torch.ones((1,len(options)),dtype=torch.bool))[0].numpy()
        wanted = useful(np.rint(g[j,b.PLAYER_START,8:13]*10).astype(int))
        old,new = choose(policy, prob[j], victims, wanted)
        # Access targets only after both decisions. Store game aggregates only.
        teacher = int(data['labels'][i,0])
        actual = data['belief'][i,victims].astype(float)
        sizes = np.rint(g[j,np.array(victims)+b.PLAYER_START+1,4]*20)
        if teacher not in range(len(victims)) or min(sizes)<=0 or not np.array_equal(actual.sum(1), sizes):
            raise ValueError('invalid victim or hand count')
        gain = (actual @ wanted)/sizes
        result['useful'] += int(wanted.any())
        result['changed'] += int(old!=new)
        for k,v in [('policy',gain[old]),('belief',gain[new]),('teacher',gain[teacher]),('ceiling',gain.max())]:
            result[k] += float(v)
    return result


def summarize(games):
    rng = np.random.default_rng(PLAN['seed'])
    draw = rng.integers(len(games), size=(PLAN['bootstrap'], len(games)))
    n = np.array([g['n'] for g in games.values()])
    changed = np.array([g['changed'] for g in games.values()])
    delta = np.array([g['belief']-g['policy'] for g in games.values()])
    if not np.isfinite(delta).all() or min(n[draw].sum(1))<=0:
        raise ValueError('invalid panel')
    ci = np.quantile(delta[draw].sum(1)/n[draw].sum(1), [.025,.975])
    means = {k:sum(g[k] for g in games.values())/int(n.sum()) for k in ('policy','belief','teacher','ceiling')}
    return dict(n=int(n.sum()), useful=sum(g['useful'] for g in games.values()), changed=int(changed.sum()),
                games_changed=int((changed>0).sum()), rates=means, ci95=ci.tolist(),
                passed=bool(ci[0]>.01 and changed.sum()>=50 and (changed>0).sum()>=20))


def run(projects, out, receipt=None, grown=None):
    start = time.monotonic()
    rev = b.source_revision()
    if rev['dirty'] or b.BACKEND != 'cython' or (grown and not receipt):
        raise ValueError('wrong environment or lineage')
    b.refuse_existing(out)
    torch.set_num_threads(1)
    torch.manual_seed(PLAN['seed'])
    with ExitStack() as stack:
        arch, entries, path, fit = b.checked_inputs(projects, receipt, grown, stack)
        if b.sha256(path) != fit['checkpoint']:
            raise ValueError('checkpoint mismatch')
        model = b.JointModel(b.board_layout(), width=b.recipe('six')['width']).eval()
        model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu')['state_dict'])
        games = {str(s):game(model,b.unpack(arch[name].read(str(s)))) for name,s in entries}
    with ExitStack() as stack:
        if (len(games)!=PLAN['games'] or b.checked_inputs(projects, receipt, grown, stack)[-1]!=fit
                or b.source_revision()!=rev):
            raise ValueError('changed fit or incomplete games')
    report = dict(config=PLAN, backend=b.BACKEND, revision=rev, fit=fit, games=games,
                  truncated_seeds=[], metrics=summarize(games), elapsed_s=time.monotonic()-start)
    b.publish(out, lambda p: p.write_text(json.dumps(report, allow_nan=False)))
    print(report['metrics'], b.sha256(out))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('projects', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--receipt')
    parser.add_argument('--grown')
    run(**vars(parser.parse_args()))
