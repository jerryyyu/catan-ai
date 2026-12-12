"""Matched trade ranking ablation using publicly estimated opponent resources."""
from contextlib import ExitStack
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import nn

from scripts.joint_bundle import (
    BACKEND, Bundle, GLOBAL, JointModel, PLAYER_START, board_layout, extract, inventory,
    measure, publish, scale_identity, sha256, source_revision, train,
)
from scripts.joint_offer_picker import CFG

PLAN = dict(seed=172259, bootstrap=4000, parent=CFG['receipt'],
            gate='On each #214 DEV cohort require game-bootstrap 95% lower bounds above +1pp '
                 'conditional top-one and above zero mixed top-four against both #214 and '
                 'uniform composition with identical public hand sizes. No gameplay claim.')


def supply(prob, sizes, terms):
    """Approximate supply for a single requested card, plus expected bundle shortfall.

    Independent draws are a proxy. The probability of having at least one card
    of a kind is not the probability of being able to fulfill a multi-card ask.
    """
    expected = sizes * prob
    have = 1 - (1 - prob).pow(sizes)
    give, ask = terms.float().split(5, dim=-1)
    missing = (ask[:, :, None] - expected[:, None]).relu().sum(-1)
    return torch.cat((ask @ have.transpose(1, 2), give @ have.transpose(1, 2), missing), -1)


def augment(model, graph, tokens, actions, x):
    others = tokens[:, PLAYER_START+1:GLOBAL]
    pairs = torch.cat((others, tokens[:, GLOBAL:GLOBAL+1].expand_as(others)), -1)
    prob = model.belief(pairs).softmax(-1)
    sizes = (graph[:, PLAYER_START+1:GLOBAL, 4:5] * 20).round()
    terms = actions[..., 6:]
    return (*x[:2], supply(torch.full_like(prob, .2), sizes, terms),
            supply(prob, sizes, terms), *x[2:])


class Payable(Bundle):
    def __init__(self, width, learned):
        super().__init__(width)
        self.learned = learned
        self.extra = nn.Linear(9, 48, bias=False)
        nn.init.zeros_(self.extra.weight)

    def forward(self, context, terms, uniform, estimated, baseline, offers):
        hidden = self.context(context)[:, None] + self.terms(terms)
        delta = self.score(hidden + self.extra(estimated if self.learned else uniform))
        return (baseline + delta.squeeze(-1)).masked_fill(~offers, -torch.inf)


def compare(base, new):
    if not base or set(base) != set(new):
        raise ValueError('different games')
    a, b = (np.array([m[k] for k in sorted(base)]) for m in (base, new))
    if not np.array_equal(a[:, :4], b[:, :4]) or (a[:, 0] <= 0).any():
        raise ValueError('changed teacher counts, slot allocation or original predictions')
    draws = np.random.default_rng(PLAN['seed']).integers(len(a), size=(PLAN['bootstrap'], len(a)))
    result = dict(passed=True)
    for key, i, bar in [('top4', 4, 0.), ('top1', 5, .01)]:
        delta = b[:, i]-a[:, i]
        ci = np.quantile(delta[draws].sum(1)/a[:, 0][draws].sum(1), [.025, .975]).tolist()
        result[key] = dict(gain=delta.sum()/a[:, 0].sum(), ci95=ci)
        result['passed'] &= ci[0] > bar
    return result


def run(projects, out):
    start = time.monotonic()
    rev = source_revision()
    if rev['dirty'] or BACKEND != 'cython':
        raise ValueError('requires clean Cython')
    root = projects/'catan-ai-joint-mixed-172/runs/input'
    fit = projects/'catan-ai-joint-scale-172/runs/scale1'
    path = projects/'catan-ai-joint-bundle-172/runs/bundle1/DONE.json'
    cfg = json.loads(Path('experiments/joint-172-bundle.json').read_bytes())
    base = json.loads(Path('experiments/joint-172-scale.json').read_bytes())
    identity = scale_identity(fit, root, cfg)
    parent = json.loads(path.read_bytes())
    if (sha256(path) != PLAN['parent'] or parent['config'] != cfg or not parent['passed']
            or identity != parent['identity'] or parent['truncated_seeds']):
        raise ValueError('changed bundle parent')
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(cfg['seed'])
    model = JointModel(board_layout(), width=base['width'])
    checkpoint = fit / f"epoch-{base['epochs']}.pt"
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['state_dict'])
    model.eval()
    outcomes, weights, metrics = {}, {}, {}
    rng = random.Random(cfg['seed'])
    with ExitStack() as stack:
        archives, hashes, roles = inventory(root, cfg, stack)
        sources = ('greedy', 'milestone')
        selected = []
        for src in sources:
            pool = [e for e in roles['train'] if e[0].startswith(src+'-')]
            selected.extend(rng.sample(pool, cfg['train_per_source']))
        rng.shuffle(selected)
        if hashes != cfg['seal_sha256'] or list(map(list, selected)) != parent['train']:
            raise ValueError('different training inputs')
        data = list(extract(selected, archives, model, augment=augment))
        if sum(len(batch[0]) for batch in data) != parent['train_positions']:
            raise ValueError('different proposal count')
        state = torch.get_rng_state()
        heads = {}
        for key in ('uniform', 'belief'):
            torch.set_rng_state(state)
            order = random.Random()
            order.setstate(rng.getstate())
            heads[key] = train(data.copy(), base['width'], cfg, order,
                               factory=lambda width, k=key: Payable(width, k == 'belief'))
            file = out/f'{key}.pt'
            publish(file, lambda p, k=key: torch.save(heads[k].state_dict(), p))
            weights[key] = sha256(file)
        del data
        for src in sources:
            dev = [e for e in roles['dev'] if e[0].startswith(src+'-')]
            arms = outcomes[src] = {}
            for key, head in heads.items():
                rows = measure(dev, archives, model, head, augment=augment)
                arms[key] = {str(k): v for k, v in rows.items()}
            metrics[src] = {k: compare(ref, arms['belief']) for k, ref in
                            [('parent', parent['outcomes'][src]), ('uniform', arms['uniform'])]}
            print(src, metrics[src], flush=True)
    with ExitStack() as stack:
        if (source_revision() != rev or sha256(path) != PLAN['parent']
                or inventory(root, cfg, stack)[1] != hashes or scale_identity(fit, root, cfg) != identity
                or any(sha256(out/f'{k}.pt') != v for k, v in weights.items())):
            raise ValueError('changed inputs or outputs')
    result = dict(revision=rev, backend=BACKEND, plan=PLAN, config=cfg, inputs=hashes, fit=identity,
                  weights=weights, train=selected, outcomes=outcomes, metrics=metrics, truncated_seeds=[],
                  elapsed_s=time.monotonic()-start, passed=all(v['passed'] for a in metrics.values() for v in a.values()))
    publish(out/'DONE.json', lambda p: p.write_text(json.dumps(result, allow_nan=False)))


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]))
