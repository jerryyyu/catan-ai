"""DEV comparison of T12s against a frozen actor blend on the same policy beam."""
from functools import lru_cache
import hashlib
import io
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from catan_ai.bots import make_policy
from catan_ai.engine import BACKEND
from scripts.artifact_guard import publish, refuse_existing, sha256
from scripts.joint_beam import JointPolicy
from scripts.joint_blend_plan import Blend, SEAL
from scripts.joint_events import reader
from scripts.joint_model import JointModel
from scripts.joint_routing import PRODUCTION, RoutedPolicy
from scripts.t13_policy_data import board_layout
from tools.openhex.arena import (_recording_bridge, admit, percentile, play_game, row_healthy,
                                 source_revision, verdict)
from tools.openhex.client import SeatDriver

ROOT = Path(__file__).resolve().parents[1]
DECLARATION = ROOT/'experiments/joint-172-blend-arena.json'


@lru_cache(maxsize=1)
def load(stem):
    cfg = json.loads(DECLARATION.read_bytes())
    pin = cfg['artifacts']['joint']
    if stem != pin['stem']:
        raise ValueError('wrong plugin stem')
    raw = (ROOT / f'{stem}.npz').read_bytes()
    meta = (ROOT / f'{stem}.meta.json').read_bytes()
    if (hashlib.sha256(raw).hexdigest() != pin['npz_sha256']
            or hashlib.sha256(meta).hexdigest() != pin['meta_sha256']
            or json.loads(meta) != dict(fit=cfg['fit'], npz_sha256=pin['npz_sha256'], width=64)):
        raise ValueError('unverified arena model')
    torch.set_num_threads(1)
    torch.manual_seed(172)
    model = JointModel(board_layout(), width=64)
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        model.load_state_dict({k: torch.from_numpy(data[k]) for k in data.files}, strict=True)
    receipt = (ROOT/'runs/blend1.json').read_bytes()
    if cfg['blend_receipt'] != SEAL or hashlib.sha256(receipt).hexdigest() != SEAL:
        raise ValueError('wrong blend receipt')
    result = json.loads(receipt)
    if (cfg['weights'] != result['weights'] or not result['metrics']['passed']
            or cfg['fit']['checkpoint'] != result['fit']['checkpoint']
            or json.loads(json.dumps(make_policy(PRODUCTION, 172).admission_identity())) != result['production']):
        raise ValueError('wrong correction source')
    return model.eval(), np.asarray(cfg['weights'])


def candidate_game_id(seed, color):
    # Invert arena.participant_seed for slot 0 on this non-wrapping block.
    if seed % 4:
        raise ValueError('candidate slot only')
    return f'arena-{seed // 16}-r{seed // 4 % 4}-{color}'


def blend(**kwargs):
    return driver(**kwargs, arm='blend')


def control(**kwargs):
    return driver(**kwargs, arm='control')


def driver(*, client, color, seed, arg, arm):
    game_id = candidate_game_id(seed, color)
    model, weights = load(arg)
    history = reader(client, game_id, dice=True)

    def factory(derived_seed):
        prod = make_policy(PRODUCTION, derived_seed)
        scorer = Blend(prod, model, weights, history) if arm == 'blend' else prod
        learned = JointPolicy(model, width=3, depth=8, scorer=scorer, read_history=history)
        score = scorer._score_sequences

        def record(view, seat, seqs, base_world=None):
            before = scorer.changed if arm == 'blend' else 0
            rows = score(view, seat, seqs, base_world=base_world)
            bridge.diagnostics.append(dict(beam=arm, plans=len(rows),
                                           changed=scorer.changed-before if arm == 'blend' else 0))
            return rows

        # Scope instrumentation to the beam. Never patch the production trade policy.
        class Instrumented:
            _world = staticmethod(scorer._world)
            _score_sequences = staticmethod(record)

        learned.scorer = Instrumented()
        return RoutedPolicy('plans', prod, learned)

    bridge = _recording_bridge()(PRODUCTION, seed=seed, factory=factory)
    decide = bridge.decide

    def timed(*args, **kwargs):
        reply = decide(*args, **kwargs)
        bridge.diagnostics.append(dict(candidate_ms=reply['think_ms']))
        return reply

    bridge.decide = timed
    return SeatDriver(client, bridge, game_id)


def healthy(row):
    return (row_healthy(row) and not row['truncated'] and row['winner_position'] in range(4)
            and all(row[key] == [0]*4 for key in ('defaults', 'fallbacks', 'reply_fallbacks',
                                                 'bridge_errors', 'rejected')))


def diagnostics(arm, games):
    decisions = changed = 0
    times = []
    for game in games:
        seat = game['rotation']
        if seat != game['candidate_position'] or not healthy(game):
            raise ValueError('unhealthy or misplaced seat')
        rows = game['diagnostics'][seat]
        for d in rows:
            if 'beam' in d:
                if d['beam'] != arm or d['changed'] not in (0, 1) or (
                        d['changed'] and (arm == 'control' or d['plans'] < 2)):
                    raise ValueError('invalid beam record')
                decisions += int(d['plans'] >= 2)
                changed += d['changed']
        values = [d['candidate_ms'] for d in rows if 'candidate_ms' in d]
        if not values or any(not math.isfinite(t) or t < 0 for t in values):
            raise ValueError('missing or invalid timings')
        times.extend(values)
    if not decisions:
        raise ValueError('no plan comparisons')
    return dict(decisions=decisions, changed=changed, p95_ms=percentile(times, .95))


def run(folder, smoke):
    cfg = json.loads(DECLARATION.read_bytes())
    revision = source_revision()
    if revision['dirty'] or BACKEND != 'cython':
        raise ValueError('wrong source or engine')
    admission = json.loads(json.dumps(admit(cfg)))
    output = folder/('integration.json' if smoke else 'verified.json')
    refuse_existing(output)
    start = time.monotonic()
    receipts, hashes, stats = {}, {}, {}
    first, n = (cfg['smoke'], 1) if smoke else cfg['seeds']
    for m in cfg['matchups']:
        name = m['name']
        if smoke:
            games = [play_game(first, i, [m['candidate'], *m['opponents']], cfg['max_actions'])[0]
                     for i in range(4)]
            receipts[name] = games
        else:
            path = folder/f'{name}.json'
            hashes[name] = sha256(path)
            r = receipts[name] = json.loads(path.read_bytes())
            if (r['source'] != revision or r['config'] != cfg or r['config_sha256'] != sha256(DECLARATION)
                    or r['admission'] != admission or r['engine_backend'] != BACKEND
                    or r['matchup'] != m or sha256(path) != hashes[name]):
                raise ValueError('unverified receipt')
            games = r['per_game']
        if (len(games) != 4*n or not all(healthy(g) for g in games)
                or {(g['seed'], g['rotation']) for g in games} != {(s, i) for s in range(first, first+n)
                                                                   for i in range(4)}):
            raise ValueError('inconsistent game block')
        stats[name] = diagnostics(name, games)
    if revision != source_revision():
        raise ValueError('source changed')
    result = dict(revision=revision, config=cfg, admission=admission, diagnostics=stats,
                  backend=BACKEND, elapsed_s=time.monotonic()-start, truncated=0)
    if smoke:
        result.update(seed=first, games=receipts, interval=None, purpose='integration only')
    else:
        gates = verdict(cfg, receipts)
        if any(d['p95_ms'] > 2000 for d in stats.values()):
            gates['gates']['blend']['pass'] = False
            gates['verdict'] = 'FAIL'
        result.update(receipts=hashes, **gates)
    publish(output, lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print(stats)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--smoke', action='store_true')
    run(**vars(parser.parse_args()))
