"""Replay the sealed 401-game Greedy DEV audit against full-corpus checkpoints."""
from contextlib import ExitStack
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from scripts.artifact_guard import publish, refuse_existing, sha256
from scripts.joint_endturn import predict
from scripts.joint_fit import BACKEND, GLOBAL, JointModel, board_layout, inventory, source_revision, unpack
from scripts.joint_panels import CFG, recipe
from scripts.joint_scale_value import PARENT, turn_rows

PLAN = dict(seed=172308, draws=10000, alpha=.05/3, late=7, arms=['full', 'polish', 'dense'],
            gate='positive paired game-bootstrap lower bound on actor Brier reduction vs T12s on all DEV ends')


def checked_rows(data, rows):
    idx = turn_rows(data)
    if (not np.array_equal(idx, [r['index'] for r in rows])
            or not np.array_equal(data['labels'][idx, 1], [r['winner'] for r in rows])
            or np.any(data['graph'][idx, GLOBAL, 11] != 0)):
        raise ValueError('unmatched handoffs, outcomes or setup convention')
    return [dict(index=r['index'], seat=r['seat'], turn=r['turn'], points=r['points'],
                 t12s=r['t12s'], winner=r['winner'], masked=bool(data['labels'][i, 0] < 0))
            for i, r in zip(idx, rows, strict=True)]


def calibration(y, p):
    p = np.asarray(p)
    if not np.all((p >= 0) & (p <= 1)):
        raise ValueError('invalid probability')
    bins = np.minimum((p*10).astype(int), 9)
    table = {}
    ece = 0.
    for k in np.unique(bins):
        mask = bins == k
        mean, rate = p[mask].mean(), y[mask].mean()
        ece += mask.mean()*abs(mean-rate)
        table[int(k)] = [int(mask.sum()), mean, rate]
    q = np.clip(p, 1e-12, 1-1e-12)
    return dict(brier=np.square(y-p).mean(), nll=-np.where(y, np.log(q), np.log1p(-q)).mean(),
                observed=y.mean(), predicted=p.mean(), ece=ece, bins=table)


def summarize(games, keep):
    rows = []
    blocks = []
    for game in games.values():
        subset = [r for r in game if keep(r)]
        if not subset:
            continue
        rows.extend(subset)
        gain = sum((r['t12s']-(r['winner'] == 0))**2 - (r['joint']-(r['winner'] == 0))**2 for r in subset)
        blocks.append([len(subset), gain])
    if not rows:
        return None
    y = np.array([r['winner'] == 0 for r in rows])
    metrics = {k: calibration(y, [r[k] for r in rows]) for k in ('t12s', 'joint')}
    rng = np.random.default_rng(PLAN['seed'])
    matrix = np.array(blocks)
    sample = matrix[rng.integers(len(matrix), size=(PLAN['draws'], len(matrix)))].sum(1)
    lower = np.quantile(sample[:, 1]/sample[:, 0], PLAN['alpha'])
    return dict(n=len(rows), games=len(blocks), gain=matrix[:, 1].sum()/len(rows), lower=lower, **metrics)


def read(path, digest):
    if sha256(path) != digest:
        raise ValueError('receipt hash mismatch')
    return json.loads(path.read_bytes())


def load(arm, folder, pin):
    if arm not in PLAN['arms'] or (arm == 'full') != (pin == PARENT):
        raise ValueError('unknown arm or parent')
    receipt = read(folder/'DONE.json', pin)
    if arm != 'full' and receipt['parent'] != PARENT:
        raise ValueError('different parent')
    if arm == 'polish' and (receipt['source']['dirty'] or sum(v['games'] for v in receipt['coverage'].values()) != 946368):
        raise ValueError('incomplete polish')
    if arm == 'dense' and (receipt['revision']['dirty'] or sum(v['rows'] for v in receipt['coverage'].values()) != 368133318):
        raise ValueError('incomplete dense fit')
    path = folder/('value.pt' if arm == 'polish' else 'epoch-1.pt')
    digest = receipt['epochs'][0]['sha256'] if arm == 'full' else receipt['checkpoint']
    if sha256(path) != digest or receipt['backend'] != 'cython':
        raise ValueError('invalid checkpoint')
    model = JointModel(board_layout(), width=64)
    model.load_state_dict(torch.load(io.BytesIO(path.read_bytes()), map_location='cpu', weights_only=True)['state_dict'])
    return model.eval(), digest


def run(reference, full, arm, folder, pin, out):
    start = time.monotonic()
    refuse_existing(out)
    revision = source_revision()
    if revision['dirty'] or BACKEND != 'cython':
        raise ValueError('clean Cython checkout required')
    torch.set_num_threads(1)
    torch.manual_seed(PLAN['seed'])
    parent = read(full/'DONE.json', PARENT)
    base = read(reference/'eval1.json', CFG['end'])
    model, digest = load(arm, folder, pin)
    games = {}
    with ExitStack() as stack:
        archives, hashes, roles = inventory(reference/'input', recipe('scale'), stack)
        entries = sorted((name, s) for name, s in roles['dev'] if name.startswith('greedy-'))
        dev = {tuple(e) for e in parent['roles']['dev']}
        if (hashes != base['inputs'] or len(entries) != 401 or not set(entries) <= dev
                or any(parent['inputs'][name] != hashes[name] for name, _ in entries)
                or set(base['games']) != {str(s) for _, s in entries}):
            raise ValueError('mismatched baseline or DEV split')
        for name, seed in entries:
            data = unpack(archives[name].read(str(seed)))
            rows = checked_rows(data, base['games'][str(seed)])
            games[seed] = predict(model, data, rows)
            if len(games) % 50 == 0:
                print(len(games), flush=True)
    overall = summarize(games, lambda r: True)
    if (overall['n'] != 25476 or abs(overall['t12s']['brier']-base['summary']['t12s_brier']) > 1e-10
            or revision != source_revision() or sha256(folder/'DONE.json') != pin):
        raise ValueError('baseline drift or changed inputs')
    report = dict(arm=arm, plan=PLAN, fit=pin, checkpoint=digest, parent=PARENT, control=CFG['end'],
                  revision=revision, backend=BACKEND, games=games, overall=overall,
                  late=summarize(games, lambda r: r['points'] >= PLAN['late']),
                  masked=summarize(games, lambda r: r['masked']), elapsed_s=time.monotonic()-start,
                  passed=bool(overall['lower'] > 0))
    publish(out, lambda p: p.write_text(json.dumps(report, allow_nan=False)))
    print(sha256(out), overall['gain'], overall['lower'])


if __name__ == '__main__':
    ref, full, arm, folder, pin, out = sys.argv[1:]
    run(Path(ref), Path(full), arm, Path(folder), pin, Path(out))
