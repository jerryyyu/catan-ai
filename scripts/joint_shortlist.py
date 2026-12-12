"""Score only the policy's top four settlement afterstates with P1."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
import torch

from catan_ai.engine import BACKEND
from catan_ai.value_arms_serving import PlacementValuePlanner, RELEASE_NPZ, setup_afterstates
from scripts.artifact_guard import publish, refuse_existing, sha256
from scripts.joint_beam import model_scores
from scripts.joint_cache import unpack
from scripts.joint_fit import inventory
from scripts.joint_inputs import joint_inputs
from scripts.joint_model import JointModel
from scripts.joint_openhex import milestone_games
from scripts.joint_routing import scale_identity
from scripts.joint_setup import positions
from scripts.t13_policy_data import board_layout
from tools.openhex.arena import source_revision


def shortlist(scores, k):
    if k < 1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError('invalid placement scores')
    # Restore engine order for P1 ties.
    return sorted(np.argsort(-np.asarray(scores), kind='stable')[:k].tolist())


def score(bot, obs):
    legal, rows = setup_afterstates(bot, obs, obs.seat)
    values = np.asarray(bot.setup_net.logits(rows))
    if values.shape != (len(legal),) or not np.isfinite(values).all():
        raise ValueError('invalid P1 logits')
    return values


def choose(bot, model, obs, history, k):
    if obs.phase != 'setup_settlement':
        raise ValueError('expected placement')
    scores = model_scores(model, replace(obs, events=history), obs.actions)
    indices = shortlist(scores, k)
    subset = replace(obs, actions=tuple(obs.actions[i] for i in indices))
    values = score(bot, subset)
    return indices[int(values.argmax())], int(np.argmax(scores)), indices


def inspect(bot, model, replay, data, k):
    rows = []
    for i, (obs, history, move, won) in enumerate(positions(replay)):
        j = 2*i
        chosen = obs.actions.index(move)
        x = joint_inputs(replace(obs, events=history), candidates=obs.actions)
        lo, hi = data['offsets'][j:j+2]
        if (data['labels'][j, 0] != chosen or data['labels'][j+1, 2] < 0
                or (data['labels'][j+1, 2] == 0) != bool(won)
                or not np.array_equal(x['actions'], data['actions'][lo:hi])
                or not np.array_equal(x['history'], data['history'][j])
                or not np.array_equal(np.asarray(x['graph'], dtype=np.float32), data['graph'][j])):
            raise ValueError('different cached position')
        # Alternate ordering within each placement round.
        elapsed = {}
        for arm in (('full', 'hybrid') if (replay['seed']+i) % 2 else ('hybrid', 'full')):
            start = time.perf_counter()
            if arm == 'full':
                full = score(bot, obs)
            else:
                pick, policy, indices = choose(bot, model, obs, history, k)
            elapsed[arm] = 1000*(time.perf_counter()-start)
        if pick != indices[int(full[indices].argmax())] or obs.actions[pick] not in obs.legal_actions(obs.seat):
            raise ValueError('invalid restricted P1 choice')
        rows.append(dict(chosen=chosen, full=int(full.argmax()), hybrid=pick, policy=policy,
                         shortlist=indices, legal=len(obs.actions), ms=elapsed))
    return rows


def summarize(games, cfg):
    if len(games) != cfg['games'] or any(len(g) != 8 for g in games.values()):
        raise ValueError('incomplete games')
    rows = [r for g in games.values() for r in g]
    hits = {arm: np.array([r[arm] == r['chosen'] for r in rows], dtype=float)
            for arm in ('full', 'hybrid', 'policy')}
    delta = (hits['hybrid']-hits['full']).reshape(-1, 8).mean(1)
    samples = np.random.default_rng(cfg['seed']).choice(delta, size=(cfg['bootstrap'], len(delta)))
    ci = np.quantile(samples.mean(1), [.025, .975]).tolist()
    times = {arm: np.quantile([r['ms'][arm] for r in rows], [.5, .95]).tolist()
             for arm in ('full', 'hybrid')}
    if not np.isfinite(list(times.values())).all():
        raise ValueError('invalid times')
    return dict(top1={a: float(h.mean()) for a, h in hits.items()}, gain_ci95=ci,
                recall=sum(r['chosen'] in r['shortlist'] for r in rows)/len(rows),
                p50_p95_ms=times, passed=bool(ci[0] > 0 and times['hybrid'][0] < times['full'][0]
                                              and times['hybrid'][1] < cfg['max_p95_ms']))


def run(root, source, fit, out):
    refuse_existing(out)
    start = time.monotonic()
    rev = source_revision()
    if rev['dirty'] or BACKEND != 'cython':
        raise ValueError('clean Cython checkout required')
    cfg = json.loads(Path('experiments/joint-172-shortlist.json').read_bytes())
    identity = scale_identity(fit, root, cfg)
    scale = json.loads(Path('experiments/joint-172-scale.json').read_bytes())
    torch.set_num_threads(1)
    torch.manual_seed(cfg['seed'])
    model = JointModel(board_layout(), width=scale['width']).eval()
    weights = torch.load(fit/f"epoch-{scale['epochs']}.pt", weights_only=True, map_location='cpu')
    model.load_state_dict(weights['state_dict'])
    bot = PlacementValuePlanner()
    games = {}
    with ExitStack() as stack:
        archives, hashes, roles = inventory(root, scale, stack)
        expected = {(n, s) for n, s in roles['dev'] if n.startswith('milestone-')}
        for name in sorted({n for n, _ in expected}):
            index = int(name.split('-')[1])
            if sha256(source/f'shard-{index:05d}.receipt.json') != scale['source_sha256'][name]:
                raise ValueError('wrong milestone shard')
            stream, eligible = milestone_games(source, index)
            for seed, replay in zip(eligible, stream, strict=True):
                if seed != replay['seed']:
                    raise ValueError('wrong replay seed')
                if (name, seed) in expected:
                    if seed in games:
                        raise ValueError('duplicate game')
                    data = unpack(archives[name].read(str(seed)))
                    games[seed] = inspect(bot, model, replay, data, cfg['k'])
                    if len(games) % 25 == 0:
                        print(len(games), flush=True)
    if len(games) != len(expected) or source_revision() != rev or scale_identity(fit, root, cfg) != identity:
        raise ValueError('changed inputs or missing DEV games')
    report = dict(config=cfg, revision=rev, inputs=hashes, fit=identity, p1=RELEASE_NPZ['p1'],
                  backend=BACKEND, truncated_seeds=[], games=games, summary=summarize(games, cfg),
                  elapsed_s=time.monotonic()-start)
    publish(out, lambda p: p.write_text(json.dumps(report, allow_nan=False)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'source', 'fit', 'out'):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
