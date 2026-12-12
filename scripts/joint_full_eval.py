"""Measure full-game CPU evaluation with selected attention, including cache reads."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import random
import resource
import time

import numpy as np
import torch

from catan_ai.engine import BACKEND
from scripts.artifact_guard import publish
from scripts.joint_fit import batches, evaluate, inventory, tensors
from scripts.joint_model import JointModel
from scripts.joint_query import forward, query_indices
from scripts.joint_routing import scale_identity
from scripts.t13_policy_data import board_layout
from tools.openhex.arena import source_revision

CFG = dict(seed=172219, games_per_source=6, min_speedup=1.20, bootstrap=2000,
           fit_revision='9eb1aa0181f7e48bd962e9156286aa159dcd2ed4',
           gate='Full-game CPU time ratio paired 95% lower bound >=1.20, exact supervised '
                'top1/top4 hits, all outputs and NLL within 3e-5 absolute and relative tolerance.')


class Selected(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, graph, history, actions, legal):
        if self.training or graph.device.type != 'cpu' or torch.is_grad_enabled():
            raise ValueError('CPU inference only')
        return forward(self.model, graph, history, actions, legal, query_indices(actions, legal))


def hits(logits, targets):
    valid = targets >= 0
    best = logits[valid].topk(min(4, logits.size(1)), dim=1).indices
    found = best.eq(targets[valid, None])
    return torch.stack((found[:, 0], found.any(1)), 1)


@torch.no_grad()
def audit(models, entry, archives, cfg):
    rows = scored = flips = 0
    for batch in batches([entry], archives, cfg, 0):
        x, y = tensors(batch, 'cpu')
        a, b = [m(*x) for m in models]
        for k in a:
            torch.testing.assert_close(a[k], b[k], atol=3e-5, rtol=3e-5)
        old, new = [hits(out['policy'], y['policy']) for out in (a, b)]
        rows += len(batch)
        scored += len(old)
        flips += int((old != new).any(1).sum())
    return dict(rows=rows, scored=scored, flips=flips)


def summary(games):
    if len(games) != 3*CFG['games_per_source']:
        raise ValueError('incomplete sample')
    costs = np.array([[g[k] for k in ('dense', 'selected')] for g in games])
    if not np.isfinite(costs).all() or costs.min() <= 0:
        raise ValueError('invalid timings')
    ids = np.random.default_rng(CFG['seed']).integers(len(games), size=(CFG['bootstrap'], len(games)))
    draws = costs[ids].sum(1)
    ci = np.quantile(draws[:, 0]/draws[:, 1], [.025, .975], axis=0)
    flips = sum(g['flips'] for g in games)
    return dict(rows=sum(g['rows'] for g in games), scored=sum(g['scored'] for g in games),
                flips=flips, cpu_wall_ratio=(costs[:, 0].sum(0)/costs[:, 1].sum(0)).tolist(),
                ci95=ci.tolist(), passed=bool(not flips and ci[0, 0] >= CFG['min_speedup']))


def run(root, fit, out):
    start = time.monotonic()
    revision = source_revision()
    if BACKEND != 'cython' or revision['dirty']:
        raise ValueError('requires clean Cython')
    identity = scale_identity(fit, root, CFG)
    cfg = json.loads(Path('experiments/joint-172-scale.json').read_bytes())
    torch.set_num_threads(1)
    torch.manual_seed(CFG['seed'])
    rng = random.Random(CFG['seed'])
    model = JointModel(board_layout(), width=cfg['width']).eval()
    model.load_state_dict(torch.load(fit/f"epoch-{cfg['epochs']}.pt",
                                     map_location='cpu', weights_only=True)['state_dict'])
    models = dict(dense=model, selected=Selected(model).eval())
    out.mkdir(exist_ok=False, parents=True)
    games = []
    with ExitStack() as stack:
        archives, _, roles = inventory(root, cfg, stack)
        for src in ('greedy', 'milestone', 't13'):
            sample = rng.sample([e for e in roles['train'] if e[0].startswith(src+'-')], CFG['games_per_source'])
            for entry in sample:
                record = dict(entry=entry, **audit(models.values(), entry, archives, cfg))
                reports = {}
                for name in (list(models) if len(games) % 2 == 0 else reversed(models)):
                    wall, cpu = time.perf_counter_ns(), time.thread_time_ns()
                    reports[name] = evaluate(models[name], [entry], archives, cfg, 'cpu')
                    record[name] = [time.thread_time_ns()-cpu, time.perf_counter_ns()-wall]
                for m in reports.values():
                    if m['n'] != record['scored'] or m['n']+m['masked'] != record['rows']:
                        raise ValueError('lost rows')
                for k in ('value_nll', 'placement_value_nll', 'nll'):
                    np.testing.assert_allclose(reports['dense'][k], reports['selected'][k], atol=3e-5, rtol=3e-5)
                games.append(dict(record, reports=reports))
                print(entry, record['rows'], record['flips'], flush=True)
    if revision != source_revision() or identity != scale_identity(fit, root, CFG):
        raise ValueError('changed inputs')
    result = dict(config=CFG, identity=identity, revision=revision, metrics=summary(games), games=games,
                  elapsed_s=time.monotonic()-start, backend=BACKEND, truncated_seeds=[],
                  max_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, torch=torch.__version__)
    publish(out/'DONE.json', lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print(result['metrics'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('root', 'fit', 'out'):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
