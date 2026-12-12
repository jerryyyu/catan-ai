"""Pinned DEV-only arena drivers for isolated policy interventions."""

from functools import lru_cache
import io
import json
import hashlib
from pathlib import Path

from scripts.artifact_guard import publish, sha256
from scripts.joint_beam import JointPolicy
from scripts.joint_events import reader
from scripts.joint_routing import PRODUCTION, RoutedPolicy, scale_identity
from tools.openhex.arena import _recording_bridge
from tools.openhex.client import SeatDriver

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / 'experiments/joint-172-field.json'


PRIOR = ROOT / 'experiments/joint-172-prior.json'


def export(root, fit):
    """Convert only the final admitted scale model. No pickle at the arena boundary."""
    import numpy as np
    import torch
    cfg = json.loads(SPEC.read_bytes())
    identity = scale_identity(fit, root, cfg)
    if identity != cfg['fit']:
        raise ValueError('different scale fit')
    raw = (fit / 'epoch-3.pt').read_bytes()
    if hashlib.sha256(raw).hexdigest() != identity['checkpoint']:
        raise ValueError('checkpoint changed')
    weights = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    stem = ROOT / cfg['artifacts']['joint']['stem']
    path = Path(f'{stem}.npz')
    payload = io.BytesIO()
    np.savez(payload, **{k: v.numpy() for k, v in weights['state_dict'].items()})
    publish(path, lambda p: p.write_bytes(payload.getvalue()))
    meta = dict(fit=identity, npz_sha256=sha256(path), width=weights['width'])
    publish(Path(f'{stem}.meta.json'), lambda p: p.write_text(json.dumps(meta, sort_keys=True)))


@lru_cache(maxsize=1)
def load(stem):
    import torch
    import numpy as np
    from scripts.t13_policy_data import board_layout
    from scripts.joint_model import JointModel
    cfg = json.loads(SPEC.read_bytes())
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
    return model.eval()


def candidate_game_id(seed, color):
    # Invert arena.participant_seed for slot 0 on this non-wrapping block.
    if seed % 4:
        raise ValueError('candidate slot only')
    return f'arena-{seed // 16}-r{seed // 4 % 4}-{color}'


def driver(*, client, color, seed, arg):
    from catan_ai.bots import make_policy
    game_id = candidate_game_id(seed, color)
    model = load(arg)
    history = reader(client, game_id, dice=True)

    def factory(derived_seed):
        learned = JointPolicy(model, read_history=history)
        return RoutedPolicy('road_robber', make_policy(PRODUCTION, derived_seed), learned)

    return timed_driver(client, color, seed, game_id, factory)


def prior_driver(*, client, color, seed, arg):
    cfg = json.loads(PRIOR.read_bytes())
    base = json.loads(SPEC.read_bytes())
    if any(cfg[k] != base[k] for k in ('fit', 'fit_revision', 'artifacts')):
        raise ValueError('unexpected prior checkpoint')
    return ranked_driver(client, color, seed, load(arg), cfg['picker'])


def ranked_driver(client, color, seed, model, picker):
    import random
    from scripts.joint_rank import RankedPlanner
    from catan_ai.local_checkpoint import select_parameter_checkpoint

    game_id = candidate_game_id(seed, color)
    history = reader(client, game_id, dice=True)

    def factory(derived_seed):
        select_parameter_checkpoint()
        return RankedPlanner(random.Random(derived_seed), model, picker, lambda: history()[1])

    return timed_driver(client, color, seed, game_id, factory)


def timed_driver(client, color, seed, game_id, factory):
    bridge = _recording_bridge()(PRODUCTION, seed=seed, factory=factory)
    decide = bridge.decide

    def timed(*args, **kwargs):
        reply = decide(*args, **kwargs)
        bridge.diagnostics.append(dict(phase=reply['decision'], candidate_ms=reply['think_ms']))
        return reply

    bridge.decide = timed
    return SeatDriver(client, bridge, game_id)


def healthy(row):
    from tools.openhex.arena import row_healthy
    return (row_healthy(row) and not row['truncated'] and row['winner_position'] in range(4)
            and all(row[key] == [0]*4 for key in ('defaults', 'fallbacks', 'reply_fallbacks',
                                                 'bridge_errors', 'rejected')))


def verify_screen(folder, spec=SPEC, *, defer_direct=False):
    from tools.openhex.arena import admit, percentile, source_revision, verdict
    import math
    cfg = json.loads(spec.read_bytes())
    admission = json.loads(json.dumps(admit(cfg)))
    receipts = {}
    digests = {}
    failed = 0
    external_ok = True
    arms = cfg['matchups']
    if defer_direct:
        if ([m['name'] for m in arms] != ['hybrid', 'production', 'original', 'direct']
                or any('direct' in (g['candidate'], g['control']) for g in cfg['gates'] + cfg['reported'])):
            raise ValueError('can only defer the independent direct policy diagnostic')
        arms = arms[:3]
    for matchup in arms:
        name = matchup['name']
        raw = (folder / f'{name}.json').read_bytes()
        digests[name] = hashlib.sha256(raw).hexdigest()
        receipt = receipts[name] = json.loads(raw)
        if (receipt['config_sha256'] != sha256(spec) or receipt['source'] != source_revision()
                or receipt['engine_backend'] != 'cython' or receipt['admission'] != admission):
            raise ValueError('unverified arena receipt')
        if 'qualification' in cfg:
            from scripts.joint_greedy import check_external
            external_ok &= check_external(receipt, cfg, admission)
        failed += sum(not healthy(r) for r in receipt['per_game'])
    result = verdict(cfg, receipts)
    times = []
    for row in receipts['hybrid']['per_game']:
        values = [d['candidate_ms'] for d in row['diagnostics'][row['rotation']] if 'candidate_ms' in d]
        if not values or any(not math.isfinite(t) or t < 0 for t in values):
            raise ValueError('invalid candidate timings')
        times.extend(values)
    p95 = percentile(times, .95)
    result.update(receipts=digests, failures=failed, candidate_bridge_p95_ms=p95)
    if 'qualification' in cfg:
        result['external_latency_pass'] = external_ok
        result['candidate_win_share'] = receipts['hybrid']['candidate']['win_share']
    if failed or not external_ok or p95 > cfg['gates'][0]['max_p95_ms']:
        result['verdict'] = 'FAIL'
    publish(folder/'verified.json', lambda p: p.write_text(json.dumps(result, allow_nan=False)))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--prior', action='store_true')
    args = parser.parse_args()
    verify_screen(args.folder, PRIOR if args.prior else SPEC)
