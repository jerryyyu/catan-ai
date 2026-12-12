"""Paired CPU model-only timing on sampled games from each scale training source."""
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
from scripts.joint_fit import batches, inventory, tensors
from scripts.joint_model import JointModel, joint_losses
from scripts.joint_query import forward, query_indices
from scripts.joint_routing import scale_identity
from scripts.t13_policy_data import board_layout
from tools.openhex.arena import source_revision


CFG = dict(seed=172212, games_per_source=8, repeats=6, min_speedup=1.20,
           fit_revision='9eb1aa0181f7e48bd962e9156286aa159dcd2ed4')


def compare(model, inputs, targets, train):
    model.train(train)
    timings = {key: [] for key in ('dense', 'selected')}
    with torch.set_grad_enabled(train):
        for i in range(CFG['repeats']+1):
            for name in (('dense', 'selected') if i % 2 == 0 else ('selected', 'dense')):
                model.zero_grad(set_to_none=True)
                wall, cpu = time.perf_counter_ns(), time.thread_time_ns()
                if name == 'dense':
                    out = model(*inputs)
                else:
                    out = forward(model, *inputs, query_indices(*inputs[2:]))
                if train:
                    sum(joint_losses(out, targets).values()).backward()
                elapsed = time.thread_time_ns()-cpu, time.perf_counter_ns()-wall
                if i:
                    timings[name].append(elapsed)
                elif name == 'dense':
                    baseline = {k: v.detach() for k, v in out.items()}
                    gradients = [p.grad for p in model.parameters()]
                else:
                    for k in baseline:
                        torch.testing.assert_close(out[k], baseline[k], atol=3e-5, rtol=3e-5)
                    for p, g in zip(model.parameters(), gradients, strict=True):
                        torch.testing.assert_close(p.grad, g, atol=1e-4, rtol=1e-4)
                del out
    return timings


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
    model = JointModel(board_layout(), width=cfg['width'])
    model.load_state_dict(torch.load(fit/f"epoch-{cfg['epochs']}.pt",
                                     map_location='cpu', weights_only=True)['state_dict'])
    out.mkdir(exist_ok=False, parents=True)
    games = {}
    with ExitStack() as stack:
        archives, _, roles = inventory(root, cfg, stack)
        for src in ('greedy', 'milestone', 't13'):
            sample = rng.sample([e for e in roles['train'] if e[0].startswith(src+'-')], CFG['games_per_source'])
            for entry in sample:
                rows = next(batches([entry], archives, cfg, 1))
                inputs, targets = tensors(rows, 'cpu')
                record = dict(entry=entry, rows=len(rows), queries=query_indices(*inputs[2:]).size(1))
                games[entry[1]] = record
                for key, train in [('eval', False), ('backward', True)]:
                    record[key] = compare(model, inputs, targets, train)
            print(src, 'passed parity', flush=True)
    metrics = {}
    for key in ('eval', 'backward'):
        costs = {name: np.array([np.median(r[key][name], axis=0) for r in games.values()])
                 for name in ('dense', 'selected')}
        draws = np.random.default_rng(CFG['seed']).integers(len(games), size=(2000, len(games)))
        ratio = costs['dense'][draws].sum(1) / costs['selected'][draws].sum(1)
        bounds = np.quantile(ratio, [.025, .975], axis=0)
        metrics[key] = dict(cpu_wall_speedup=(costs['dense'].sum(0)/costs['selected'].sum(0)).tolist(),
                            ci95=bounds.tolist(), passed=bool(bounds[0, 0] >= CFG['min_speedup']))
    if revision != source_revision() or identity != scale_identity(fit, root, CFG):
        raise ValueError('changed inputs')
    result = dict(config=CFG, identity=identity, revision=revision, metrics=metrics, games=games,
                  elapsed_s=time.monotonic()-start, backend=BACKEND, truncated_seeds=[],
                  max_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, torch=torch.__version__)
    publish(out/'DONE.json', lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print(metrics)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('root', 'fit', 'out'):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
