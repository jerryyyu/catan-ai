"""DEV confirmation audit. Isolate choosing a partner from deciding to cancel."""
import argparse
from contextlib import ExitStack
import io
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from catan_ai.engine import BACKEND
from catan_ai.unified_graph_features import GLOBAL, PLAYER_START
from scripts.artifact_guard import publish, refuse_existing
from scripts.joint_cache import unpack
from scripts.joint_fit import tensors
from scripts.joint_inputs import HEADS, KINDS
from scripts.joint_model import JointModel
from scripts.joint_panels import recipe, verify
from scripts.t13_policy_data import board_layout
from tools.openhex.arena import source_revision

CFG = dict(seed=172, bootstrap=2000, minimum_multi=200, panel='401 original Greedy DEV games',
           gate='On multi-acceptor decisions require paired game bootstrap 95% lower bound > 0 '
                'for exact choice gain over always confirming with lowest public points '
                '(uniform ties). Evaluate raw and partner-only separately. Offline only.')


def decision(options, label, graph, logits):
    nodes = options[:, 0]
    if (not 2 <= len(nodes) <= 4 or nodes[0] != GLOBAL or len(set(nodes)) != len(nodes)
            or not all(PLAYER_START < n < GLOBAL for n in nodes[1:])
            or not np.all(options[:, 1] == KINDS.index('settle'))
            or not np.all(options[:, 5] == HEADS.index('confirmation'))
            or not np.all(options[:, 6:] == options[0, 6:])
            or label not in range(len(nodes)) or len(logits) != len(nodes) or not np.isfinite(logits).all()):
        raise ValueError('invalid confirmation')
    points = np.rint(graph[nodes[1:], 6] * 10).astype(int)
    return dict(points=points.tolist(), target=int(label), logits=logits.tolist())


@torch.inference_mode()
def score(model, data):
    rows = []
    for i in np.flatnonzero(data['labels'][:, 0] >= 0):
        lo, hi = data['offsets'][i:i+2]
        options = data['actions'][lo:hi]
        if options[data['labels'][i, 0], 5] == HEADS.index('confirmation'):
            rows.append((data['graph'][i], data['history'][i], options, data['labels'][i], data['belief'][i]))
    if not rows:
        return []
    inputs, _ = tensors(rows, 'cpu')
    logits = model(*inputs)['policy'].numpy()
    return [decision(actions, labels[0], graph, pred[:len(actions)])
            for (graph, _, actions, labels, _), pred in zip(rows, logits, strict=True)]


def counts(row):
    points, target, logits = row['points'], row['target'], row['logits']
    low = min(points)
    baseline = float(target > 0 and points[target-1] == low) / points.count(low)
    raw = int(np.argmax(logits))
    partner = 1 + int(np.argmax(logits[1:]))
    return np.array([1, baseline, raw == target, partner == target, target == 0, raw == 0,
                     target == raw == 0, float(target > 0)/len(points)])


def summarize(games):
    rng = np.random.default_rng(CFG['seed'])
    totals = np.zeros((len(games), 2, 8))
    for i, rows in enumerate(games.values()):
        for row in rows:
            totals[i, int(len(row['points']) > 1)] += counts(row)
    out = {}
    for j, name in enumerate(('single', 'multi')):
        per_game = totals[:, j]
        total = per_game.sum(0)
        if total[0] == 0:
            raise ValueError('empty group')
        out[name] = dict(n=int(total[0]), games=int(np.count_nonzero(per_game[:, 0])),
                         **dict(zip(('lowest', 'raw', 'partner', 'cancel_rate', 'predicted_cancel',
                                     'correct_cancel_rate', 'random_partner'), (total[1:]/total[0]).tolist())))
    weights = rng.multinomial(len(games), np.full(len(games), 1/len(games)), CFG['bootstrap'])
    draws = weights @ totals[:, 1]
    if not draws[:, 0].all():
        raise ValueError('insufficient multi-acceptor games')
    for col, arm in enumerate(('raw', 'partner'), 2):
        ci = np.quantile((draws[:, col]-draws[:, 1])/draws[:, 0], [.025, .975]).tolist()
        out[arm] = dict(gain_ci95=ci, passed=out['multi']['n'] >= CFG['minimum_multi'] and ci[0] > 0)
    return out


def run(root, scale, expand, out, six=None):
    refuse_existing(out)
    start = time.monotonic()
    rev = source_revision()
    if rev['dirty'] or BACKEND != 'cython':
        raise ValueError('clean Cython required')
    torch.set_num_threads(1)
    torch.manual_seed(CFG['seed'])
    with ExitStack() as stack:
        archives, entries, identity = verify(root, scale, expand, six, stack)
        cfg = recipe('six' if six else 'expand')
        model = JointModel(board_layout(), width=cfg['width']).eval()
        raw = ((six or expand)/f"epoch-{cfg['epochs']}.pt").read_bytes()
        if hashlib.sha256(raw).hexdigest() != identity['checkpoint']:
            raise ValueError('checkpoint changed')
        model.load_state_dict(torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)['state_dict'])
        games = {str(seed): score(model, unpack(archives[name].read(str(seed)))) for name, seed in entries}
    metrics = summarize(games)
    if (source_revision() != rev or len(games) != 401
            or metrics['single']['n'] + metrics['multi']['n'] != 6704):
        raise ValueError('changed source or panel')
    result = dict(config=CFG, revision=rev, backend=BACKEND, fit=identity, games=games,
                  metrics=metrics, elapsed_s=time.monotonic()-start, truncated_seeds=[])
    publish(out, lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print(metrics)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('root', 'scale', 'expand', 'out'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--six', type=Path)
    run(**vars(parser.parse_args()))
