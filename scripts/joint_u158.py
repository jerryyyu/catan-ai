"""Direct argmax on the #229 joint menus, including offers and confirmation."""
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import sys
import time

from catan_ai.engine import BACKEND
from scripts.joint_field import ROOT, candidate_game_id, healthy, publish, verify_screen
from tools.openhex.arena import admit, percentile, play_game, source_revision


def spec(field):
    if field not in ('greedy', 'production'):
        raise ValueError('unknown field')
    return ROOT / f'experiments/joint-172-u158-{field}.json'


@lru_cache(maxsize=1)
def load(stem):
    import numpy as np
    import torch
    from scripts.joint_model import JointModel
    from scripts.t13_policy_data import board_layout

    cfg = json.loads(spec('production').read_bytes())
    pin = cfg['artifacts']['joint']
    if stem != pin['stem']:
        raise ValueError('unexpected weights')
    raw = (ROOT / (stem+'.npz')).read_bytes()
    meta = (ROOT / (stem+'.meta.json')).read_bytes()
    if (hashlib.sha256(raw).hexdigest() != pin['npz_sha256']
            or hashlib.sha256(meta).hexdigest() != pin['meta_sha256']
            or json.loads(meta) != dict(fit=cfg['fit'], width=64, npz_sha256=pin['npz_sha256'])):
        raise ValueError('changed policy')
    torch.set_num_threads(1)
    torch.manual_seed(172)
    model = JointModel(board_layout(), width=64)
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        model.load_state_dict({k: torch.from_numpy(data[k]) for k in data.files}, strict=True)
    return model.eval()


def driver(*, client, color, seed, arg):
    from scripts.joint_events import reader
    from scripts.joint_beam import JointPolicy
    from tools.openhex.arena import _recording_bridge
    from tools.openhex.clone import _driver_class

    game_id = candidate_game_id(seed, color)
    history = reader(client, game_id, dice=True)
    model = load(arg)
    policy = JointPolicy(model, width=1, depth=1, read_history=history)
    bridge = _recording_bridge()('joint-w1', seed=seed, factory=lambda _: policy)
    decide, settle = bridge.decide, policy.settle

    def timed(*args, **kwargs):
        start = time.monotonic()
        reply = decide(*args, **kwargs)
        bridge.diagnostics.append(dict(phase=reply['decision'], candidate_ms=1000*(time.monotonic()-start)))
        return reply

    def confirm(*args, **kwargs):
        start = time.monotonic()
        result = settle(*args, **kwargs)
        bridge.diagnostics.append(dict(phase='settle', candidate_ms=1000*(time.monotonic()-start)))
        return result

    policy.settle = confirm
    bridge.decide = timed
    return _driver_class()(client, bridge, game_id)


def validate(row, field):
    seat = row['rotation']
    if not healthy(row) or row['candidate_won'] != (row['winner_position'] == seat):
        raise ValueError(f"unhealthy game {row['seed']} rotation {seat}: {row['crash']}")
    if field == 'greedy':
        diagnostics = row['plugin_diagnostics']
        if set(diagnostics) != {str(i) for i in range(4) if i != seat} or any(
            d[key] for d in diagnostics.values() for key in ('errors', 'native_fallbacks', 'replay_mismatches')
        ):
            raise ValueError('Greedy seat failure')


def verify(field, folder):
    cfg = json.loads(spec(field).read_bytes())
    for arm in cfg['matchups']:
        receipt = json.loads((folder / (arm['name'] + '.json')).read_bytes())
        if receipt['config'] != cfg or receipt['matchup'] != arm:
            raise ValueError('changed matchup')
        for row in receipt['per_game']:
            validate(row, field)
    verify_screen(folder, spec(field))


def smoke(field, out):
    cfg = json.loads(spec(field).read_bytes())
    base = json.loads(spec('production').read_bytes())
    rev = source_revision()
    if (rev['dirty'] or BACKEND != 'cython'
            or any(cfg[k] != base[k] for k in ('artifacts', 'fit', 'fit_revision'))):
        raise ValueError('unexpected source, backend or policy')
    admission = admit(cfg)
    rows, times = [], []
    m = cfg['matchups'][0]
    for rotation in range(4):
        row, _ = play_game(cfg['smoke_seed'], rotation, [m['candidate'], *m['opponents']], cfg['max_actions'])
        measured = [d['candidate_ms'] for d in row['diagnostics'][rotation] if 'candidate_ms' in d]
        validate(row, field)
        if not measured:
            raise ValueError(f"unhealthy rotation {rotation}: {row['crash']}")
        times.extend(measured)
        rows.append(row)
    p95 = percentile(times, .95)
    if p95 > cfg['gates'][0]['max_p95_ms'] or source_revision() != rev:
        raise ValueError('latency or revision changed')
    report = dict(source=rev, config=cfg, admission=admission, backend=BACKEND, per_game=rows,
                  elapsed_s=sum(r['seconds'] for r in rows), truncated=0, p95=p95)
    publish(out, lambda p: p.write_text(json.dumps(report, allow_nan=False)))
    print('Smoke passed', field, p95)


if __name__ == '__main__':
    mode, field, target = sys.argv[1:]
    if mode == 'smoke':
        smoke(field, Path(target))
    elif mode == 'verify':
        verify(field, Path(target))
    else:
        raise SystemExit('expected smoke or verify')
