"""Internal DEV comparison on the same Greedy setup decisions as the scale fit."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
import torch

from catan_ai.engine import BACKEND

from catan_ai.observation import Observation
from catan_ai.value_arms_serving import PlacementValuePlanner, RELEASE_NPZ, setup_afterstates
from scripts.artifact_guard import publish, refuse_existing, sha256
from scripts.joint_cache import unpack
from scripts.joint_fit import inventory
from scripts.joint_model import JointModel, collate_joint
from scripts.joint_routing import scale_identity
from scripts.t13_policy_data import board_layout
from tools.openhex.arena import source_revision
from scripts.joint_inputs import joint_inputs
from scripts.joint_openhex import JointExtractor, continuation_games, fold_steps


def positions(replay):
    extractor = JointExtractor(replay)
    views = []

    def capture(state, action):
        if len(views) == 16:
            return
        extractor.on_action(state, action)
        if len(extractor.pending) != 1:
            raise ValueError('expected one setup action')
        obs, _, _ = extractor.pending[0]
        views.append((obs, tuple(extractor.history[:-1]), extractor.history[-1]['action']))

    final = fold_steps(replay, capture)
    if len(views) != 16 or {p['color']: p['botId'] for p in replay['players']}[final.winner.value] != replay['winnerBotId']:
        raise ValueError('incomplete setup or wrong winner')
    for i in range(0, 16, 2):
        obs, history, action = views[i]
        if obs.phase != 'setup_settlement' or views[i+1][0].phase != 'setup_road':
            raise ValueError('unexpected setup sequence')
        yield obs, history, action, int(replay['turnOrder'][obs.seat] == final.winner.value)


def candidates(bot, obs, history):
    seat = obs.seat
    legal, rows = setup_afterstates(bot, obs, seat)
    p1 = np.asarray(bot.setup_net.logits(rows))
    root = bot._world(obs)
    root.setup_index = obs.setup_index
    root.pending_setup_vertex = obs.pending_setup_vertex
    after = []
    for action in legal:
        child = root.clone()
        child.apply(seat, action)
        view = Observation.from_game(child, seat, include_events=False)
        players = tuple(p if j == seat else obs.players[j] for j, p in enumerate(view.players))
        events = (*history, dict(seat=seat, action=action))
        after.append(joint_inputs(replace(view, players=players, events=events), candidates=()))
    return legal, p1, after


def check_cache(data, index, before, after, chosen, won):
    i = index * 2
    lo, hi = data['offsets'][i:i+2]
    if (data['labels'][i, 0] != chosen or data['labels'][i+1, 2] < 0
            or (data['labels'][i+1, 2] == 0) != bool(won)
            or not np.array_equal(before['actions'], data['actions'][lo:hi])):
        raise ValueError('cached placement decision differs')
    for j, obs in enumerate((before, after), i):
        if (not np.array_equal(np.asarray(obs['graph'], dtype=np.float32), data['graph'][j])
                or not np.array_equal(obs['history'], data['history'][j])):
            raise ValueError('cached placement state differs')


def ranks(values, chosen):
    if not np.isfinite(values).all():
        raise ValueError('nonfinite placement score')
    order = np.argsort(-np.asarray(values), kind='stable').tolist()
    return dict(best=order[0], rank=1 + order.index(chosen))


@torch.inference_mode()
def game_rows(bot, model, replay, data):
    rows = []
    for i, (obs, history, action, won) in enumerate(positions(replay)):
        legal, logits, after = candidates(bot, obs, history)
        chosen = legal.index(action)
        before = joint_inputs(replace(obs, events=history), candidates=legal)
        check_cache(data, i, before, after[chosen], chosen, won)
        batch, _ = collate_joint([(before, {})] + [(a, {}) for a in after])
        tokens = model.encode(batch['graph'], batch['history'])
        policy = model.policy_logits(tokens[:1], batch['actions'][:1], batch['legal_mask'][:1])[0].numpy()
        value = model.placement_value(tokens[1:, -1]).softmax(-1)[:, 0].numpy()
        p1 = float(np.exp(-np.logaddexp(0., -logits[chosen])))
        rows.append(dict(index=i, seat=obs.seat, vertices=[a['vertex'] for a in legal], chosen=chosen,
                         won=won, p1=ranks(logits, chosen), policy=ranks(policy, chosen),
                         value=ranks(value, chosen), p1_win=p1, value_win=float(value[chosen])))
    if len(rows) != 8 or sum(r['won'] for r in rows) != 2:
        raise ValueError('incomplete placement outcomes')
    return rows


def summarize(games, cfg):
    def metrics(rows):
        result = {}
        for name in ('p1', 'policy', 'value'):
            result[name + '_top1'] = np.mean([r[name]['rank'] == 1 for r in rows])
            result[name + '_top4'] = np.mean([r[name]['rank'] <= 4 for r in rows])
            if name != 'p1':
                result[name + '_disagree'] = np.mean([r[name]['best'] != r['p1']['best'] for r in rows])
            if name != 'policy':
                result[name + '_brier'] = np.mean([(r[name + '_win'] - r['won'])**2 for r in rows])
        return result

    rng = np.random.default_rng(cfg['seed'])
    sample = rng.integers(len(games), size=(cfg['resamples'], len(games)))
    result = {}
    for name, span in [('first', slice(4)), ('second', slice(4, 8)), ('all', slice(None))]:
        by_game = [metrics(rows[span]) for rows in games.values()]
        result[name] = {k: float(np.mean([g[k] for g in by_game])) for k in by_game[0]}
        for key, left, right in [('recall', 'policy_top4', 'p1_top4'), ('brier', 'p1_brier', 'value_brier')]:
            delta = np.array([g[left] - g[right] for g in by_game])
            result[name][key + '_gain_ci95'] = np.quantile(delta[sample].mean(1), [.025, .975]).tolist()
    result['passed'] = all(result['all'][k + '_gain_ci95'][0] > 0 for k in ('recall', 'brier'))
    return result


def run(root, greedy, fit, out):
    start = time.monotonic()
    refuse_existing(out)
    rev = source_revision()
    if BACKEND != 'cython' or rev['dirty']:
        raise ValueError('requires clean Cython checkout')
    cfg = json.loads(Path('experiments/joint-172-setup.json').read_bytes())
    identity = scale_identity(fit, root, cfg)
    done = json.loads((fit / 'DONE.json').read_bytes())
    torch.set_num_threads(1)
    torch.manual_seed(cfg['seed'])
    model = JointModel(board_layout(), width=done['config']['width']).eval()
    final = fit / f"epoch-{done['config']['epochs']}.pt"
    model.load_state_dict(torch.load(final, weights_only=True, map_location='cpu')['state_dict'])
    bot = PlacementValuePlanner()
    games = {}
    with ExitStack() as stack:
        archives, hashes, roles = inventory(root, done['config'], stack)
        if hashes != done['inputs']:
            raise ValueError('changed training archives')
        expected = {(name, seed) for name, seed in roles['dev'] if name.startswith('greedy-')}
        for name in sorted({name for name, _ in expected}):
            index = int(name.split('-')[1])
            if sha256(greedy / f'shard-{index:05d}.receipt.json') != done['config']['source_sha256'][name]:
                raise ValueError('wrong source shard')
            for replay in continuation_games(greedy, index):
                seed = replay['seed']
                if (name, seed) in expected:
                    if seed in games:
                        raise ValueError('duplicate replay')
                    games[seed] = game_rows(bot, model, replay, unpack(archives[name].read(str(seed))))
            print(name, len(games), flush=True)
    if len(games) != len(expected) or rev != source_revision() or scale_identity(fit, root, cfg) != identity:
        raise ValueError('incomplete DEV or changed inputs')
    report = dict(config=cfg, revision=rev, backend=BACKEND, fit=identity, p1=RELEASE_NPZ['p1'],
                  games=games, summary=summarize(games, cfg), elapsed_s=time.monotonic()-start)
    publish(out, lambda p: p.write_text(json.dumps(report, allow_nan=False)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'greedy', 'fit', 'out'):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
