"""Check opponent-specific resource predictions on the frozen #215 Greedy DEV games."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import numpy as np
import torch

from catan_ai.unified_graph_features import GLOBAL, PHASES, PLAYER_START
from scripts import joint_rescore as rescore
from scripts.joint_inputs import KINDS
from scripts.joint_panels import (BACKEND, JointModel, board_layout, publish, recipe, refuse_existing,
                                  sha256, source_revision, unpack, verify)

PLAN = dict(seed=172274, bootstrap=4000, games=401,
            gate='For each endpoint require game-bootstrap 95% lower bounds above zero versus '
                 'both uniform composition and size-weighted pooled model predictions. '
                 'Robber scores card NLL on all opponents before movement. Offers score per-hand '
                 'presence Brier for the single requested card, conditional on the chosen proposal. '
                 'Presence uses an independent-draw approximation. No strength claim.')


def positions(data):
    graph = data['graph']
    robber = graph[:, GLOBAL, PHASES.index('robber')] == 1
    chosen = data['labels'][:, 0]
    valid = np.flatnonzero(chosen >= 0)
    if (chosen[valid] >= np.diff(data['offsets'])[valid]).any():
        raise ValueError('invalid target')
    actions = data['actions'][data['offsets'][valid]+chosen[valid]]
    single = ((actions[:, 1] == KINDS.index('offer_trade')) &
              (graph[valid, GLOBAL, PHASES.index('actions')] == 1) & (actions[:, 11:].sum(1) == 1))
    ask = np.full(len(graph), -1)
    ask[valid[single]] = actions[single, 11:].argmax(1)
    return np.flatnonzero(robber | (ask >= 0)), ask


@torch.inference_mode()
def predict(model, graph, history):
    others = graph[:, PLAYER_START+1:GLOBAL]
    if others[:, :, 8:18].any():
        raise ValueError('private opponent inputs')
    tokens = model.encode(torch.from_numpy(graph), torch.as_tensor(history, dtype=torch.long))
    players = tokens[:, PLAYER_START+1:GLOBAL]
    features = torch.cat((players, tokens[:, GLOBAL:GLOBAL+1].expand_as(players)), -1)
    return model.belief(features).double().softmax(-1).numpy()


def losses(prob, sizes, truth, ask):
    if (not np.array_equal(truth.sum(-1), sizes) or not np.isfinite(prob).all()
            or (prob <= 0).any() or not np.allclose(prob.sum(-1), 1)):
        raise ValueError('invalid sizes or predictions')
    pool = (prob*sizes[..., None]).sum(1, keepdims=True) / sizes.sum(1).clip(min=1)[:, None, None]
    pool = np.where((sizes.sum(1)==0)[:, None, None], .2, pool)
    options = np.stack((np.full_like(prob, .2), np.broadcast_to(pool, prob.shape), prob))
    rob = ask < 0
    nll = -(truth[rob]*np.log(options[:, rob])).sum((1, 2, 3))
    idx = np.flatnonzero(~rob)
    onehot = np.eye(5)[ask[idx]][:, None, :]
    p = (options[:, idx]*onehot).sum(-1)
    have = (truth[idx]*onehot).sum(-1) > 0
    err = (1-(1-p)**sizes[idx]-have)**2
    return dict(robber=[int(truth[rob].sum()), *nll.tolist()],
                offer=[int((sizes[idx]>0).sum()), *err.sum((1, 2)).tolist()])


def summarize(games):
    rng = np.random.default_rng(PLAN['seed'])
    draw = rng.integers(len(games), size=(PLAN['bootstrap'], len(games)))
    result = {}
    for key in ('robber', 'offer'):
        rows = np.array([g[key] for g in games.values()])
        sums = rows[draw].sum(1)
        if not np.isfinite(rows).all() or min(sums[:, 0]) <= 0:
            raise ValueError('insufficient valid observations')
        ci = np.quantile((sums[:, 1:3]-sums[:, 3:])/sums[:, :1], [.025, .975], axis=0)
        total = rows.sum(0)
        result[key] = dict(n=int(total[0]), uniform=total[1]/total[0], pooled=total[2]/total[0],
                           model=total[3]/total[0], uniform_gain_ci95=ci[:, 0].tolist(),
                           pooled_gain_ci95=ci[:, 1].tolist(), passed=bool((ci[0]>0).all()))
    return result


def checked_inputs(projects, receipt, grown, stack):
    if receipt:
        arch, entries, _, _, path, fit = rescore.inputs(projects, receipt, grown, stack)
        return arch, entries, path, fit
    def runs(name):
        return projects/f'catan-ai-joint-{name}-172'/'runs'
    six = runs('six')/'six1'
    arch, entries, fit = verify(runs('mixed')/'input', runs('scale')/'scale1',
                                runs('expand')/'expand1', six, stack)
    return arch, entries, six/f"epoch-{recipe('six')['epochs']}.pt", fit


def run(projects, out, receipt=None, grown=None):
    start = time.monotonic()
    rev = source_revision()
    if rev['dirty'] or BACKEND != 'cython' or (grown and not receipt):
        raise ValueError('wrong environment or lineage')
    refuse_existing(out)
    torch.set_num_threads(1)
    torch.manual_seed(PLAN['seed'])

    games = {}
    with ExitStack() as stack:
        arch, entries, path, fit = checked_inputs(projects, receipt, grown, stack)
        if sha256(path) != fit['checkpoint']:
            raise ValueError('checkpoint mismatch')
        model = JointModel(board_layout(), width=recipe('six')['width']).eval()
        model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu')['state_dict'])
        for name, seed in entries:
            data = unpack(arch[name].read(str(seed)))
            idx, ask = positions(data)
            graph = data['graph'][idx]
            sizes = np.rint(graph[:, PLAYER_START+1:GLOBAL, 4]*20).astype(int)
            prob = predict(model, graph, data['history'][idx])
            games[str(seed)] = losses(prob, sizes, data['belief'][idx], ask[idx])
    with ExitStack() as stack:
        if len(games)!=PLAN['games'] or checked_inputs(projects, receipt, grown, stack)[-1]!=fit or source_revision()!=rev:
            raise ValueError('changed fit or incomplete games')
    report = dict(config=PLAN, backend=BACKEND, revision=rev, fit=fit, games=games,
                  truncated_seeds=[], metrics=summarize(games), elapsed_s=time.monotonic()-start)
    publish(out, lambda p: p.write_text(json.dumps(report, allow_nan=False)))
    print(report['metrics'], sha256(out))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('projects', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--receipt')
    parser.add_argument('--grown')
    run(**vars(parser.parse_args()))
