"""Fit a small actor-value correction on independent Greedy end turns."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from catan_ai.bots import make_policy
from catan_ai.engine import BACKEND
from catan_ai.unified_graph_features import GLOBAL, PLAYER_START
from scripts.artifact_guard import publish, refuse_existing, sha256
from scripts.joint_cache import unpack
from scripts.joint_endturn import baseline
from scripts.joint_fit import inventory
from scripts.joint_inputs import KINDS
from scripts.joint_model import JointModel
from scripts.joint_openhex import continuation_games
from scripts.joint_panels import verify, recipe
from scripts.joint_routing import PRODUCTION
from scripts.t13_policy_data import board_layout
from tools.openhex.arena import source_revision


def turns(data):
    labels = data['labels'][:, 0]
    offsets = data['offsets']
    valid = np.flatnonzero((labels >= 0) | (np.diff(offsets) == 1))
    chosen = offsets[valid] + np.maximum(labels[valid], 0)
    return valid[data['actions'][chosen, 1] == KINDS.index('end_turn')]


def features(graph, logit):
    players = graph[:, PLAYER_START:GLOBAL]
    public = np.rint(players[:, :, 6]*10)
    own = public[:, 0]
    private = np.rint(players[:, 0, 17]*5)
    total = own + private
    rivals = public[:, 1:]
    leader = rivals.max(1)
    # The player knows only their own VP cards. No other private cards enter.
    return np.column_stack((np.ones(len(own)), logit, total-5, private, total-leader,
                            total-rivals.mean(1), (total-6).clip(min=0), (leader-6).clip(min=0),
                            total >= 9, leader >= 9, graph[:, GLOBAL, 16:18])).astype(float)


def probability(x):
    return np.exp(-np.logaddexp(0., -x))


def fit(x, y, ridge):
    """Penalize deviations from the frozen log odds, including the intercept."""
    prior = np.zeros(x.shape[1])
    prior[1] = 1.
    w = prior.copy()
    for _ in range(40):
        p = probability(x@w)
        h = (x.T*(p*(1-p)))@x + ridge*np.eye(len(w))
        step = np.linalg.solve(h, x.T@(p-y) + ridge*(w-prior))
        w -= step
        if np.linalg.norm(step) < 1e-8:
            return w
    raise ValueError('correction did not converge')


@torch.inference_mode()
def design(model, data, idx):
    graph = data['graph'][idx]
    tokens = model.encode(torch.from_numpy(graph), torch.as_tensor(data['history'][idx], dtype=torch.long))
    logits = model.value(tokens[:, GLOBAL])
    logit = (logits[:, 0] - torch.logsumexp(logits[:, 1:], 1)).numpy()
    winner = data['labels'][idx, 1]
    if not len(idx) or not np.isfinite(logit).all() or not np.isin(winner, range(4)).all():
        raise ValueError('bad end-turn data')
    return features(graph, logit), (winner == 0).astype(float)


def summarize(games, cfg, *, blend_check=False):
    keys = ['t12s', 'joint', 'calibrated', 'corrected', 'blend']
    if blend_check:
        keys.append('raw_blend')
    ids = np.random.default_rng(cfg['seed']).integers(len(games), size=(cfg['bootstrap'], len(games)))
    metrics = {}
    for name in ('all', 'late'):
        a = []
        for rows in games.values():
            group = [r for r in rows if name == 'all' or 7 <= r['points'] <= 9]
            a.append([len(group), *[sum((r[k]-int(r['winner']==0))**2 for r in group) for k in keys]])
        data = np.asarray(a)
        n, *sums = data.sum(0)
        draws = data[ids].sum(1)
        if min(draws[:, 0]) <= 0 or not np.isfinite(data).all():
            raise ValueError('invalid comparison')
        candidate = keys.index('blend' if blend_check else 'corrected') + 1
        reference = keys.index('raw_blend' if blend_check else 'calibrated') + 1
        gain = (draws[:, 1]-draws[:, candidate])/draws[:, 0]
        extra = (draws[:, reference]-draws[:, candidate])/draws[:, 0]
        metrics[name] = dict(n=int(n), brier=dict(zip(keys, np.asarray(sums)/n, strict=True)),
                             gain_ci=np.quantile(gain, [.025, .975]).tolist(),
                             feature_ci=np.quantile(extra, [.025, .975]).tolist())
    metrics['passed'] = all(metrics[k]['gain_ci'][0] > 0 for k in ('all', 'late'))
    return metrics


def frozen_weights(path, cfg, identity, roles, production):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != cfg['residual']:
        raise ValueError('unrecognized residual receipt')
    previous = json.loads(raw)
    if (previous['fit'] != identity or previous['config'] != recipe('residual')
            or previous['production'] != json.loads(json.dumps(production))):
        raise ValueError('residual producer mismatch')
    used = {s for _, s in previous['train']} | set(map(int, previous['games']))
    if any(s in used for group in roles.values() for _, s in group):
        raise ValueError('residual data overlap')
    return np.array(previous['weights']), np.array(previous['calibration'])


def run(root, scale, expand, cache, greedy, out, frozen=None):
    start = time.monotonic()
    refuse_existing(out)
    rev = source_revision()
    if rev['dirty'] or BACKEND != 'cython':
        raise ValueError('requires clean Cython')
    cfg = recipe('blend-check' if frozen else 'residual')
    torch.set_num_threads(1)
    torch.manual_seed(cfg['seed'])
    bot = make_policy(PRODUCTION, cfg['seed'])
    games = {}
    with ExitStack() as stack:
        _, _, identity = verify(root, scale, expand, None, stack)
        archives, hashes, roles = inventory(cache, cfg, stack)
        parent = json.loads((expand/'DONE.json').read_bytes())
        seen = {s for group in parent['roles'].values() for _, s in group}
        if (identity['receipt'] != cfg['fit'] or sha256(expand/'DONE.json') != cfg['fit']
                or any(s in seen for group in roles.values() for _, s in group)):
            raise ValueError('overlap or unverified parent')
        model = JointModel(board_layout(), width=parent['config']['width']).eval()
        model.load_state_dict(torch.load(expand/'epoch-2.pt', map_location='cpu', weights_only=True)['state_dict'])
        if frozen:
            weights, calibration = frozen_weights(frozen, cfg, identity, roles, bot.admission_identity())
            selected = []
            train_rows = 0
        else:
            selected = random.Random(cfg['seed']).sample(roles['train'], cfg['train_games'])
            samples = []
            for name, seed in selected:
                d = unpack(archives[name].read(str(seed)))
                samples.append(design(model, d, turns(d)))
                if len(samples) % 100 == 0:
                    print('train', len(samples), flush=True)
            x, y = (np.concatenate(v) for v in zip(*samples, strict=True))
            weights = fit(x, y, cfg['ridge'])
            calibration = fit(x[:, :2], y, cfg['ridge'])
            train_rows = len(y)
        expected = set(roles['dev'])
        for name in cfg['inputs']:
            shard = int(name.split('-')[1])
            if sha256(greedy/f'shard-{shard:05d}.receipt.json') != cfg['source_sha256'][name]:
                raise ValueError('wrong raw shard')
            for replay in continuation_games(greedy, shard):
                seed = replay['seed']
                if (name, seed) not in expected:
                    continue
                data = unpack(archives[name].read(str(seed)))
                rows = baseline(bot, replay, data)
                idx = turns(data)
                if seed in games or idx.tolist() != [r['index'] for r in rows]:
                    raise ValueError('inconsistent end turns')
                inputs, _ = design(model, data, idx)
                for row, v in zip(rows, inputs, strict=True):
                    corrected = probability(v@weights)
                    row.update(joint=probability(v[1]), calibrated=probability(v[:2]@calibration),
                               corrected=corrected, blend=(row['t12s']+corrected)/2)
                    if frozen:
                        row['raw_blend'] = (row['t12s'] + row['joint']) / 2
                        # Match the JSON representation for exact bootstrap replay.
                        for key in ('joint', 'calibrated', 'corrected', 'blend', 'raw_blend'):
                            row[key] = float(row[key])
                games[seed] = rows
                if len(games) % 10 == 0:
                    print('dev', len(games), flush=True)
    with ExitStack() as stack:
        if (set(games) != {s for _, s in expected} or source_revision() != rev
                or inventory(cache, cfg, stack)[1] != hashes or verify(root, scale, expand, None, stack)[2] != identity):
            raise ValueError('changed inputs or incomplete DEV')
    result = dict(revision=rev, config=cfg, fit=identity, production=bot.admission_identity(),
                  backend=BACKEND, train=selected, train_rows=train_rows, weights=weights.tolist(),
                  calibration=calibration.tolist(), games=games, metrics=summarize(games, cfg, blend_check=bool(frozen)),
                  elapsed_s=time.monotonic()-start, truncated_seeds=[])
    publish(out, lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print(result['metrics'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('root', 'scale', 'expand', 'cache', 'greedy', 'out'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--frozen', type=Path, help='replicate the fixed equal blend on independent DEV games')
    run(**vars(parser.parse_args()))
