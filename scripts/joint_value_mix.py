"""Diagnose late value error and test a fixed equal blend on matched DEV games."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import numpy as np

from catan_ai.engine import BACKEND
from catan_ai.unified_graph_features import PLAYER_START, GLOBAL
from scripts.artifact_guard import publish, refuse_existing, sha256
from scripts.joint_cache import unpack
from scripts.joint_panels import CFG as PANEL, controls, summarize, verify
from tools.openhex.arena import source_revision

CFG = dict(seed=172221, bootstrap=2000, weight=.5,
           panel_sha256='556a79ccf8052ba593fd1ffff085ebd4fc35b98246284e636c2e55d5c82b6fa9',
           gate='Paired game 95% lower Brier reduction above zero vs T12s both overall and '
                'at 7-9 public points. Other splits descriptive only. No fitting or promotion.')


def collect(data, turns, predictions):
    rows = []
    for turn, pred in zip(turns, predictions, strict=True):
        i = turn['index']
        players = data['graph'][i, PLAYER_START:GLOBAL]
        vp = np.rint(players[:, 6]*10).astype(int)
        private = int(round(float(players[0, 17])*5))
        if (vp[0] != turn['points'] or data['labels'][i, 1] != turn['winner']
                or turn['winner'] not in range(4) or not 0 <= pred['probability'] <= 1
                or not 0 <= turn['t12s'] <= 1):
            raise ValueError('unmatched outcome')
        rows.append(dict(points=int(vp[0]), opponent=int(max(vp[1:])), private=private,
                         army=bool(data['graph'][i, GLOBAL, 17]), road=bool(data['graph'][i, GLOBAL, 16]),
                         t12s=turn['t12s'], joint=pred['probability'], won=int(turn['winner'] == 0)))
    return rows


def report(games):
    draws = np.random.default_rng(CFG['seed']).integers(len(games), size=(CFG['bootstrap'], len(games)))
    results = {}
    def late(r):
        return 7 <= r['points'] <= 9
    for key, use in [('all', lambda r: True), ('late', late),
                     ('late_hidden_vp', lambda r: late(r) and r['private'] > 0),
                     ('late_no_hidden_vp', lambda r: late(r) and r['private'] == 0),
                     ('late_ahead', lambda r: late(r) and r['points'] > r['opponent']),
                     ('late_tied_behind', lambda r: late(r) and r['points'] <= r['opponent']),
                     ('late_bonus', lambda r: late(r) and (r['road'] or r['army'])),
                     ('late_no_bonus', lambda r: late(r) and not (r['road'] or r['army']))]:
        counts = []
        for rows in games.values():
            subset = [r for r in rows if use(r)]
            y, base, joint = np.array([[r['won'], r['t12s'], r['joint']] for r in subset]).reshape(-1, 3).T
            mix = base + CFG['weight']*(joint-base)
            counts.append([len(y), y.sum(), base.sum(), joint.sum(),
                           *[np.square(p-y).sum() for p in (base, joint, mix)]])
        counts = np.array(counts)
        n = counts[:, 0].sum()
        if not n:
            if key in ('all', 'late'):
                raise ValueError('empty gate')
            continue
        metrics = counts.sum(0)[1:]/n
        sample = counts[draws].sum(1)
        valid = sample[:, 0] > 0
        if not valid.all() and key in ('all', 'late'):
            raise ValueError('empty resample')
        delta = (sample[valid, 4:5]-sample[valid, 5:])/sample[valid, :1]
        bounds = np.quantile(delta, [.025, .975], axis=0)
        results[key] = dict(n=int(n), observed=metrics[0], t12s_mean=metrics[1], joint_mean=metrics[2],
                            t12s=metrics[3], joint=metrics[4], blend=metrics[5],
                            joint_ci=bounds[:, 0].tolist(), blend_ci=bounds[:, 1].tolist())
    results['passed'] = all(results[k]['blend_ci'][0] > 0 for k in ('all', 'late'))
    return results


def run(root, scale, expand, setup, end, panel, out):
    start = time.monotonic()
    refuse_existing(out)
    rev = source_revision()
    if rev['dirty'] or BACKEND != 'cython' or sha256(panel) != CFG['panel_sha256']:
        raise ValueError('unverified run')
    r = json.loads(panel.read_bytes())
    with ExitStack() as stack:
        archives, entries, identity = verify(root, scale, expand, None, stack)
        opening, turns = controls(setup, end, identity, entries)
        if (r['fit'] != identity or r['config'] != PANEL or r['backend'] != 'cython'
                or r['truncated_seeds'] or list(r['games']) != [str(s) for _, s in entries]
                or r['metrics'] != summarize(r['games'], opening, turns)):
            raise ValueError('changed panel')
        games = {str(s): collect(unpack(archives[name].read(str(s))), turns[str(s)],
                                 r['games'][str(s)]['end']) for name, s in entries}
    metrics = report(games)
    for k, old in [('all', 'end'), ('late', 'late')]:
        for a, b in [('t12s', 'production'), ('joint', 'model'), ('n', 'n')]:
            np.testing.assert_allclose(metrics[k][a], r['metrics'][old][b], atol=1e-12, rtol=0)
    if (source_revision() != rev or sha256(panel) != CFG['panel_sha256']
            or sha256(end) != PANEL['end'] or sha256(setup) != PANEL['setup']):
        raise ValueError('changed input')
    result = dict(config=CFG, revision=rev, backend=BACKEND, fit=identity, games=games, metrics=metrics,
                  elapsed_s=time.monotonic()-start, truncated_seeds=[])
    publish(out, lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print(metrics)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('root', 'scale', 'expand', 'setup', 'end', 'panel', 'out'):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
