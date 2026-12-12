"""Compare expanded fits on the exact played positions of the P1 and T12s DEV audits."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import numpy as np
import torch

from catan_ai.engine import BACKEND
from catan_ai.unified_graph_features import GLOBAL, VERTEX_START
from scripts.artifact_guard import publish, refuse_existing, sha256
from scripts.joint_cache import unpack
from scripts.joint_fit import (NEW_PANELS, PANELS, expansion_gate, inventory, matched_reference,
                               panel_gain)
from scripts.joint_model import JointModel
from scripts.joint_routing import scale_identity
from scripts.t13_policy_data import board_layout
from tools.openhex.arena import source_revision


CFG = dict(seed=172, bootstrap=2000,
           setup='82bdac10ee99dc33966834d7620239e4dd026a52be6b59c0402a9e5e546fd700',
           end='91626865c54294c98bc53d4467b2c043eda07259ae56ce8d71ce134056f4cf05',
           six_revision='94341376a35d462a2401275d8b5b8101110a3820',
           gate='Require positive paired game 95% lower bounds on P1 top-four recall gain, '
                'played placement Brier reduction versus P1 and end-turn Brier reduction versus T12s. '
                'Late turns and comparisons to #185 are diagnostic. No promotion.')


def recipe(name):
    return json.loads(Path(f'experiments/joint-172-{name}.json').read_bytes())


def verify(root, scale, expand, six, stack):
    cfg = recipe('six' if six else 'expand')
    identity = scale_identity(scale, root, cfg)
    parent = json.loads((scale/'DONE.json').read_bytes())
    archives, hashes, roles = inventory(root, cfg, stack)
    ref, baseline = matched_reference(expand, recipe('expand'), recipe('six'), roles, identity)
    fit = six or expand
    digest = sha256(fit/'DONE.json')
    done = json.loads((fit/'DONE.json').read_bytes())
    if (done['inputs'] != hashes or done['config'] != cfg or done['parent'] != identity
            or done['roles'] != json.loads(json.dumps(roles)) or done['device'] != 'mps'
            or [e['epoch'] for e in done['epochs']] != list(range(1, cfg['epochs']+1))
            or any(sha256(fit/f"epoch-{e['epoch']}.pt") != e['sha256'] for e in done['epochs'])):
        raise ValueError('changed fit')
    metrics = done['epochs'][-1]['metrics']
    result = expansion_gate(parent, metrics, cfg)
    if six:
        gain = panel_gain(baseline, metrics)
        if (done['revision'] != dict(head=CFG['six_revision'], dirty=False)
                or set(metrics) != PANELS | NEW_PANELS or done['reference_sha256'] != ref
                or done['panel_gain'] != gain):
            raise ValueError('unexpected six-source fit')
        result['passed'] &= gain >= cfg['minimum_panel_gain']
    elif digest != ref:
        raise ValueError('changed five-source fit')
    entries = [e for e in parent['roles']['dev'] if e[0].startswith('greedy-')]
    if (any(done[k] != v for k, v in result.items()) or len(entries) != 401
            or entries != [e for e in done['roles']['dev'] if e[0] in parent['inputs'] and e[0].startswith('greedy-')]):
        raise ValueError('unexpected gate or evaluation split')
    return archives, entries, dict(receipt=digest, checkpoint=done['epochs'][-1]['sha256'],
                                   parent=identity, reference=ref, fit_passed=done['passed'])


def controls(setup, end, identity, entries):
    result = []
    for path, key in [(setup, 'setup'), (end, 'end')]:
        if sha256(path) != CFG[key]:
            raise ValueError('changed control')
        report = json.loads(path.read_bytes())
        if (report['fit'] != identity['parent'] or report['backend'] != 'cython'
                or set(report['games']) != {str(seed) for _, seed in entries}):
            raise ValueError('unmatched control')
        result.append(report['games'])
    return result


@torch.inference_mode()
def score(model, data, setup, end):
    if len(setup) != 8 or not end:
        raise ValueError('incomplete game')
    idx = [r['index'] for r in end]
    if idx != sorted(set(idx)) or min(idx) < 16:
        raise ValueError('wrong turn indices')
    indices = list(range(16)) + idx
    tokens = model.encode(torch.from_numpy(data['graph'][indices]),
                          torch.as_tensor(data['history'][indices], dtype=torch.long))
    placement = model.placement_value(tokens[1:16:2, GLOBAL]).softmax(-1)[:, 0].tolist()
    turns = model.value(tokens[16:, GLOBAL]).log_softmax(-1)
    rows = []
    for i, row in enumerate(setup):
        lo, hi = data['offsets'][2*i:2*i+2]
        actions = torch.as_tensor(data['actions'][lo:hi], dtype=torch.long)[None]
        chosen = row['chosen']
        target = data['labels'][2*i+1, 2]
        if (row['index'] != i or chosen != data['labels'][2*i, 0] or target not in range(4)
                or int(target == 0) != row['won'] or (actions[0, :, 0]-VERTEX_START).tolist() != row['vertices']):
            raise ValueError('unmatched placement')
        scores = model.policy_logits(tokens[2*i:2*i+1], actions, torch.ones(actions.shape[:2], dtype=torch.bool))[0]
        if not scores.isfinite().all():
            raise ValueError('nonfinite policy')
        order = scores.argsort(descending=True, stable=True).tolist()
        rows.append(dict(rank=order.index(chosen)+1, best=order[0], probability=placement[i]))
    outcomes = []
    for row, logp in zip(end, turns, strict=True):
        if row['winner'] != data['labels'][row['index'], 1] or row['winner'] not in range(4):
            raise ValueError('unmatched turn outcome')
        outcomes.append(dict(probability=float(logp[0].exp()), nll4=-float(logp[row['winner']])))
    return dict(setup=rows, end=outcomes)


def summarize(games, setup, end):
    groups = {k: [] for k in ('top4', 'placement', 'end', 'late')}
    for seed, game in games.items():
        pairs = list(zip(setup[seed], game['setup'], strict=True))
        groups['top4'].append([[a['p1']['rank'] <= 4, a['policy']['rank'] <= 4, b['rank'] <= 4] for a, b in pairs])
        groups['placement'].append([[(p-a['won'])**2 for p in (a['p1_win'], a['value_win'], b['probability'])]
                                    for a, b in pairs])
        pairs = list(zip(end[seed], game['end'], strict=True))
        for key in ('end', 'late'):
            groups[key].append([[(p-int(a['winner'] == 0))**2 for p in (a['t12s'], a['joint'], b['probability'])]
                                for a, b in pairs if key == 'end' or 7 <= a['points'] <= 9])
    draws = np.random.default_rng(CFG['seed']).integers(len(games), size=(CFG['bootstrap'], len(games)))
    result = {}
    for key, rows in groups.items():
        data = np.array([[len(r), *np.asarray(r).reshape(-1, 3).sum(0)] for r in rows])
        n, prod, parent, model = data.sum(0)
        counts = data[draws].sum(1)
        if not np.isfinite(data).all() or min(counts[:, 0]) <= 0:
            raise ValueError('invalid panel')
        gains = (counts[:, 3:4]-counts[:, 1:3]) * (1 if key == 'top4' else -1)
        ci = np.quantile(gains/counts[:, :1], [.025, .975], axis=0)
        result[key] = dict(n=int(n), production=prod/n, parent=parent/n, model=model/n,
                           gain_ci95=ci[:, 0].tolist(), parent_gain_ci95=ci[:, 1].tolist())
    result['passed'] = all(result[k]['gain_ci95'][0] > 0 for k in ('top4', 'placement', 'end'))
    return result


def run(root, scale, expand, setup, end, out, six=None):
    start = time.monotonic()
    rev = source_revision()
    if rev['dirty'] or BACKEND != 'cython':
        raise ValueError('clean Cython required')
    refuse_existing(out)
    torch.set_num_threads(1)
    torch.manual_seed(CFG['seed'])
    games = {}
    with ExitStack() as stack:
        archives, entries, identity = verify(root, scale, expand, six, stack)
        opening, turns = controls(setup, end, identity, entries)
        cfg = recipe('six' if six else 'expand')
        model = JointModel(board_layout(), width=cfg['width']).eval()
        path = (six or expand)/f"epoch-{cfg['epochs']}.pt"
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['state_dict'])
        for name, seed in entries:
            data = unpack(archives[name].read(str(seed)))
            key = str(seed)
            games[key] = score(model, data, opening[key], turns[key])
    with ExitStack() as stack:
        if (verify(root, scale, expand, six, stack)[2] != identity or source_revision() != rev
                or sha256(setup) != CFG['setup'] or sha256(end) != CFG['end']):
            raise ValueError('changed comparison inputs')
    result = dict(config=CFG, revision=rev, backend=BACKEND, fit=identity, games=games,
                  metrics=summarize(games, opening, turns), elapsed_s=time.monotonic()-start, truncated_seeds=[])
    publish(out, lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print(result['metrics'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('root', 'scale', 'expand', 'setup', 'end', 'out'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--six', type=Path)
    run(**vars(parser.parse_args()))
