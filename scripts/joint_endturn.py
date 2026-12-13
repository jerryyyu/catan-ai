"""Matched t12s and unified value estimates before the actor hands over the turn."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import numpy as np
import torch

from catan_ai.bots import make_policy
from catan_ai.engine import BACKEND
from catan_ai.unified_graph_features import GLOBAL
from scripts.artifact_guard import publish, refuse_existing, sha256
from scripts.joint_cache import unpack
from scripts.joint_fit import inventory
from scripts.joint_model import JointModel
from scripts.joint_openhex import JointExtractor, continuation_games, fold_steps
from scripts.joint_routing import PRODUCTION, scale_identity
from scripts.t13_policy_data import board_layout
from tools.openhex.arena import source_revision


def compare_event(data, index, inputs, target):
    if (not np.array_equal(np.asarray(inputs['graph'], dtype=np.float32), data['graph'][index])
            or not np.array_equal(inputs['history'], data['history'][index])
            or data['labels'][index, 0] != target):
        raise ValueError('end-turn input differs from verified cache')


def baseline(bot, replay, data, *, fast=False):
    driver = fold_steps
    if fast:
        from scripts.joint_inputs import BoardEncoder
        from scripts.joint_openhex import OwnedExtractor, typed_fold
        extractor = OwnedExtractor(replay, BoardEncoder())
        driver = typed_fold()
    else:
        extractor = JointExtractor(replay)
    rows = []

    def capture(state, action):
        extractor.on_action(state, action)
        if action.type != 'endTurn':
            return
        if len(extractor.pending) != 1 or extractor.history[-1]['action']['type'] != 'end_turn':
            raise ValueError('unmapped end turn')
        obs, _, _ = extractor.pending[0]
        i = len(extractor.rows) - 1
        inputs, labels, seat, phase = extractor.rows[i]
        if phase != 'actions' or seat != obs.seat:
            raise ValueError('end turn outside actor phase')
        compare_event(data, i, inputs, labels['policy'])
        # Keep the bridge's observed hand summary for the production projection.
        # The joint network instead reads the verified public event history.
        (_, logit, _), = bot._score_sequences(obs, seat, [[]])
        if not np.isfinite(logit):
            raise ValueError('invalid t12s end-turn logit')
        rows.append(dict(index=i, seat=seat, turn=obs.turn, points=obs.players[seat].public_points,
                         t12s=float(np.exp(-np.logaddexp(0., -logit)))))

    final = driver(replay, capture)
    if not rows or len(extractor.rows) != len(data['labels']):
        raise ValueError('incomplete game')
    winner = final.winner.value
    if {p['color']: p['botId'] for p in replay['players']}[winner] != replay['winnerBotId']:
        raise ValueError('wrong replay winner')
    for row in rows:
        relative = (extractor.order.index(winner) - row['seat']) % 4
        if data['labels'][row['index'], 1] != relative:
            raise ValueError('wrong relative outcome')
        row['winner'] = relative
    return rows


@torch.inference_mode()
def predict(model, data, rows):
    indices = [r['index'] for r in rows]
    graph = torch.from_numpy(data['graph'][indices])
    history = torch.as_tensor(data['history'][indices], dtype=torch.long)
    tokens = model.encode(graph, history)
    logp = model.value(tokens[:, GLOBAL]).log_softmax(-1)
    if not torch.isfinite(logp).all():
        raise ValueError('invalid unified probabilities')
    return [dict(row, joint=p, nll4=-lp[row['winner']])
            for row, p, lp in zip(rows, logp[:, 0].exp().tolist(), logp.tolist(), strict=True)]


def summarize(games, cfg):
    # Keep every turn from a resampled game together, including long games.
    counts = []
    for rows in games.values():
        y = np.array([int(r['winner'] == 0) for r in rows])
        losses = [np.square(np.array([r[k] for r in rows]) - y).sum() for k in ('joint', 't12s')]
        counts.append([len(rows), *losses, sum(r['nll4'] for r in rows)])
    matrix = np.array(counts)
    if not len(matrix) or min(matrix[:, 0]) < 1:
        raise ValueError('missing observations')
    n, joint, prod, nll = matrix.sum(0)
    rng = np.random.default_rng(cfg['seed'])
    samples = matrix[rng.integers(len(matrix), size=(cfg['bootstrap_samples'], len(matrix)))].sum(1)
    lo, hi = np.quantile((samples[:, 2] - samples[:, 1]) / samples[:, 0], [.025, .975]).tolist()
    return dict(n=int(n), games=len(games), joint_brier=joint/n, t12s_brier=prod/n,
                joint_nll4=nll/n, gain_ci95=[lo, hi], passed=lo > 0)


def run(root, greedy, out, fit=None, control=None):
    start = time.monotonic()
    refuse_existing(out)
    rev = source_revision()
    if BACKEND != 'cython' or rev['dirty']:
        raise ValueError('clean Cython checkout required')
    cfg = json.loads(Path('experiments/joint-172-endturn.json').read_bytes())
    scale = json.loads(Path('experiments/joint-172-scale.json').read_bytes())
    torch.manual_seed(cfg['seed'])
    torch.set_num_threads(1)
    bot = make_policy(PRODUCTION, cfg['seed'])
    production = bot.admission_identity()
    games = {}
    with ExitStack() as stack:
        archives, hashes, roles = inventory(root, scale, stack)
        expected = {(name, seed) for name, seed in roles['dev'] if name.startswith('greedy-')}
        report = dict(config=cfg, revision=rev, backend=BACKEND, inputs=hashes, production=production)
        if fit is None:
            for name in sorted({name for name, _ in expected}):
                i = int(name.split('-')[1])
                if sha256(greedy / f'shard-{i:05d}.receipt.json') != scale['source_sha256'][name]:
                    raise ValueError('wrong replay shard')
                for replay in continuation_games(greedy, i):
                    seed = replay['seed']
                    if (name, seed) in expected:
                        if seed in games:
                            raise ValueError('duplicate seed')
                        games[seed] = baseline(bot, replay, unpack(archives[name].read(str(seed))))
                print(name, len(games), flush=True)
        else:
            digest = sha256(control)
            base = json.loads(control.read_bytes())
            if (any(base[k] != v for k, v in json.loads(json.dumps(report)).items())
                    or 'fit' in base or set(base['games']) != {str(s) for _, s in expected}):
                raise ValueError('incompatible t12s baseline')
            identity = scale_identity(fit, root, cfg)
            model = JointModel(board_layout(), width=scale['width']).eval()
            weights = torch.load(fit / f"epoch-{scale['epochs']}.pt", map_location='cpu', weights_only=True)
            model.load_state_dict(weights['state_dict'], strict=True)
            for name, seed in sorted(expected):
                data = unpack(archives[name].read(str(seed)))
                games[seed] = predict(model, data, base['games'][str(seed)])
            if scale_identity(fit, root, cfg) != identity or sha256(control) != digest:
                raise ValueError('changed comparison inputs')
            report.update(fit=identity, control_sha256=digest, summary=summarize(games, cfg))
        _, final, _ = inventory(root, scale, stack)
    if (len(games) != len(expected) or rev != source_revision() or final != hashes
            or make_policy(PRODUCTION, cfg['seed']).admission_identity() != production):
        raise ValueError('changed inputs or incomplete comparison')
    report.update(games=games, elapsed_s=time.monotonic()-start)
    publish(out, lambda p: p.write_text(json.dumps(report, allow_nan=False)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'greedy', 'out'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--fit', type=Path)
    parser.add_argument('--control', type=Path)
    args = parser.parse_args()
    if (args.fit is None) != (args.control is None):
        parser.error('both --fit and --control required for comparison')
    run(**vars(args))
