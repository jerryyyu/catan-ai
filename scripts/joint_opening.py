"""Offline #172 screen. Only initial settlements use the six-source policy."""
from dataclasses import replace
from functools import lru_cache
import hashlib
import io
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

from catan_ai.bots import make_policy
from catan_ai.engine import BACKEND
from scripts.artifact_guard import publish, refuse_existing, sha256
from scripts.joint_beam import model_scores
from scripts.joint_events import reader
from scripts.joint_field import candidate_game_id, healthy, timed_driver
from scripts.joint_model import JointModel
from scripts.joint_routing import PRODUCTION
from scripts.t13_policy_data import board_layout
from tools.openhex.arena import admit, percentile, play_game, seat_assignment, source_revision, verdict

SPEC = Path('experiments/joint-172-opening.json')
STEM = 'runs/opening-172'
PINS = dict(fit='883039fddb7b3bb4d9597a18299af9e34b585cbd3f1235f622feeb6d586c0a3a',
            checkpoint='3964285b63679a5c9ae09ef3fdb95a35fe6328d7801eb31561f9288235887070',
            panel='46cab3b42e9f47fe4f213197c95af20baad167033dc4eef8877b0cd6a30a9dc7')


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('changed artifact')
    return data


def export():
    path, meta = Path(STEM+'.npz'), Path(STEM+'.meta.json')
    refuse_existing(path, meta)
    fit = json.loads(checked(Path('runs/six/DONE.json'), PINS['fit']))
    panel = json.loads(checked(Path('runs/panel.json'), PINS['panel']))
    if (not fit['passed'] or fit['epochs'][-1]['sha256'] != PINS['checkpoint']
            or panel['fit']['receipt'] != PINS['fit'] or panel['metrics']['top4']['gain_ci95'][0] <= 0):
        raise ValueError('unverified placement policy')
    raw = checked(Path('runs/six/epoch-2.pt'), PINS['checkpoint'])
    model = JointModel(board_layout(), width=64)
    model.load_state_dict(torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)['state_dict'])
    buffer = io.BytesIO()
    np.savez(buffer, **{k: v.numpy() for k, v in model.state_dict().items()})
    publish(path, lambda p: p.write_bytes(buffer.getvalue()))
    publish(meta, lambda p: p.write_text(json.dumps(dict(**PINS, npz_sha256=sha256(path)), sort_keys=True)))
    print(dict(stem=STEM, npz_sha256=sha256(path), meta_sha256=sha256(meta)))


@lru_cache(maxsize=1)
def weights(stem):
    pin = json.loads(SPEC.read_bytes())['artifacts']['opening']
    if stem != STEM or pin['stem'] != STEM:
        raise ValueError('wrong model')
    meta = json.loads(checked(Path(stem+'.meta.json'), pin['meta_sha256']))
    if meta != dict(**PINS, npz_sha256=pin['npz_sha256']):
        raise ValueError('wrong fit')
    torch.set_num_threads(1)
    model = JointModel(board_layout(), width=64)
    with np.load(io.BytesIO(checked(Path(stem+'.npz'), pin['npz_sha256'])), allow_pickle=False) as z:
        model.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files})
    return model.eval()


class Opening:
    def __init__(self, base, model, history):
        self.base, self.model, self.history = base, model, history
        self.diagnostics = dict(identity=PINS['checkpoint'], setup=[])

    def choose(self, view, seat):
        if view.phase != 'setup_settlement':
            return self.base.choose(view, seat)
        events = self.history()[1]
        index = view.setup_index
        legal = view.actions
        if (seat != view.seat or index not in (seat, 7-seat) or len(events) != 2*index
                or not legal or any(a['type'] != 'build_settlement' for a in legal)):
            raise ValueError('unexpected opening')
        for j, e in enumerate(events):
            if (e['seat'] != min(j//2, 7-j//2)
                    or e['action']['type'] != ('build_road' if j%2 else 'build_settlement')):
                raise ValueError('misaligned public history')
        logits = model_scores(self.model, replace(view, events=events), legal)
        if len(logits) != len(legal) or not np.isfinite(logits).all():
            raise ValueError('invalid policy output')
        best = int(np.argmax(logits))
        self.diagnostics['setup'].append(dict(index=index, vertices=[a['vertex'] for a in legal],
                                              scores=logits, best=best, vertex=legal[best]['vertex']))
        return legal[best]


def driver(*, client, color, seed, arg):
    game = candidate_game_id(seed, color)
    history = reader(client, game, dice=True)
    model = weights(arg)
    return timed_driver(client, color, seed, game,
                        lambda s: Opening(make_policy(PRODUCTION, s), model, history))


def timings(row):
    i = row['rotation']
    diag = row['diagnostics'][i]
    logs = [d['opening'] for d in diag if 'opening' in d]
    all_ms = [d['candidate_ms'] for d in diag if 'candidate_ms' in d]
    setup = [d['candidate_ms'] for d in diag if d.get('phase') == 'setup_settlement']
    if (len(setup) != 2 or [d['index'] for d in logs] != [i, 7-i]
            or not all(math.isfinite(t) and t >= 0 for t in all_ms)):
        raise ValueError('missing opening or invalid timing')
    for d in logs:
        v, scores = d['vertices'], d['scores']
        if (d['identity'] != PINS['checkpoint'] or not v or len(set(v)) != len(v)
                or len(scores) != len(v) or not np.isfinite(scores).all()
                or d['best'] != int(np.argmax(scores)) or v[d['best']] != d['vertex']):
            raise ValueError('invalid placement')
    return all_ms, setup


def smoke():
    cfg = json.loads(SPEC.read_bytes())
    path = Path('runs/opening-smoke.json')
    refuse_existing(path)
    rev = source_revision()
    if rev['dirty'] or BACKEND != 'cython':
        raise ValueError('requires clean Cython')
    admission = admit(cfg)
    print(admission['power'], flush=True)
    rows = []
    m = cfg['matchups'][0]
    for i in range(4):
        row, _ = play_game(cfg['smoke_seed'], i, [m['candidate'], *m['opponents']], cfg['max_actions'])
        rows.append(row)
        if not healthy(row):
            raise ValueError(f"unhealthy game: {row.get('crash')} {row['diagnostics'][i][-2:]}")
        print(i, timings(row)[1], row['action_trace_sha256'], flush=True)

    report = dict(source=rev, config=cfg, admission=admission, per_game=rows,
                  truncated=0, elapsed_s=sum(g['seconds'] for g in rows),
                  interval=None, purpose='integration only')
    publish(path, lambda p: p.write_text(json.dumps(report, allow_nan=False)))


def verify():
    root = Path('runs/arena1')
    cfg = json.loads(SPEC.read_bytes())
    admission = json.loads(json.dumps(admit(cfg)))
    rev = source_revision()
    receipts, pins = {}, {}
    clocks, setup = [], []
    faults = 0
    start, count = cfg['seeds']
    for m in cfg['matchups']:
        name = m['name']
        path = root/(name+'.json')
        pins[name] = sha256(path)
        r = receipts[name] = json.loads(checked(path, pins[name]))
        if (rev['dirty'] or BACKEND != 'cython' or r['source'] != rev or r['engine_backend'] != BACKEND
                or r['config_sha256'] != sha256(SPEC) or r['config'] != cfg or r['admission'] != admission
                or r['matchup'] != m or len(r['per_game']) != 4*count
                or {(g['seed'], g['rotation']) for g in r['per_game']} !=
                {(s, i) for s in range(start, start+count) for i in range(4)}):
            raise ValueError('changed arena inputs')
        for g in r['per_game']:
            i = g['rotation']
            if g['candidate_position'] != i or g['seats'] != seat_assignment([m['candidate'], *m['opponents']], i):
                raise ValueError('wrong seat')
            faults += int(not healthy(g))
            if name == 'hybrid':
                full, opening = timings(g)
                clocks.extend(full)
                setup.extend(opening)
    result = verdict(cfg, receipts)
    result.update(receipts=pins, faults=faults, candidate_p95=percentile(clocks, .95),
                  opening_p95=percentile(setup, .95), decisions=len(setup))
    if faults or max(result['candidate_p95'], result['opening_p95']) > cfg['gates'][0]['max_p95_ms']:
        result['verdict'] = 'FAIL'
    publish(root/'verified.json', lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print(result)


if __name__ == '__main__':
    {'export': export, 'smoke': smoke, 'verify': verify}[sys.argv[1]]()
