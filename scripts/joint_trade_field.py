"""DEV-only proposal ranking, keeping production timing, responses and confirmation."""
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from catan_ai.bots import make_policy
from catan_ai.openhex_tuned import OFFERS_PER_TURN
from scripts.artifact_guard import publish, sha256
from scripts.joint_events import reader
from scripts.joint_field import ROOT, SPEC, PRODUCTION, candidate_game_id, load, verify_screen
from scripts.joint_offer_picker import Bundle, CFG, key, rerank
from scripts.joint_openhex import menu
from scripts.joint_wide_offers import expand
from tools.openhex.arena import _recording_bridge
from tools.openhex.client import SeatDriver

TRADE = ROOT/'experiments/joint-172-trade-field.json'


def export(folder, stem):
    report = json.loads((folder/'DONE.json').read_bytes())
    raw = (folder/'bundle.pt').read_bytes()
    if (sha256(folder/'DONE.json') != CFG['receipt'] or not report['passed']
            or report['identity'] != json.loads(SPEC.read_bytes())['fit']
            or hashlib.sha256(raw).hexdigest() != report['bundle_sha256']):
        raise ValueError('unexpected bundle')
    state = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)['state_dict']
    Bundle(64).load_state_dict(state)
    buffer = io.BytesIO()
    np.savez(buffer, **{k: v.numpy() for k, v in state.items()})
    path = Path(f'{stem}.npz')
    publish(path, lambda p: p.write_bytes(buffer.getvalue()))
    meta = dict(npz_sha256=sha256(path), receipt=CFG['receipt'])
    publish(Path(f'{stem}.meta.json'), lambda p: p.write_text(json.dumps(meta, sort_keys=True)))


@lru_cache(maxsize=1)
def models(stem):
    cfg = json.loads(TRADE.read_bytes())
    base = json.loads(SPEC.read_bytes())
    pin = cfg['artifacts']['bundle']
    if (stem != pin['stem'] or cfg['artifacts']['joint'] != base['artifacts']['joint']
            or cfg['fit'] != base['fit']):
        raise ValueError('unexpected trade plugin')
    raw = (ROOT/f'{stem}.npz').read_bytes()
    meta = (ROOT/f'{stem}.meta.json').read_bytes()
    if (hashlib.sha256(raw).hexdigest() != pin['npz_sha256']
            or hashlib.sha256(meta).hexdigest() != pin['meta_sha256']
            or json.loads(meta) != dict(npz_sha256=pin['npz_sha256'], receipt=CFG['receipt'])):
        raise ValueError('unverified weights')
    model = load(cfg['artifacts']['joint']['stem'])
    bundle = Bundle(64).eval()
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        bundle.load_state_dict({k: torch.from_numpy(data[k]) for k in data.files})
    return model, bundle


def attach(bot, history, model, bundle, diagnostics):
    original = bot.ranked_offers

    def rank(view, seat):
        prior = set(bot._oh_made)
        candidates = [(g, m) for g, m in original(view, seat) if key(m) not in prior]
        if not candidates:
            return []
        moves = menu('actions', view, made=prior, max_offers=OFFERS_PER_TURN)
        wider = expand(candidates, moves, prior, bot._world(view), seat)
        ranked = rerank(view, history()[1], wider, model, bundle)
        choice = key(ranked[0][1])
        diagnostics.append(dict(offer_count=len(candidates), expanded_count=len(wider),
                                changed=choice != key(candidates[0][1]),
                                added=choice not in {key(m) for _, m in candidates}))
        return ranked

    bot.ranked_offers = rank
    return bot


def driver(*, client, color, seed, arg):
    game_id = candidate_game_id(seed, color)
    model, bundle = models(arg)
    history = reader(client, game_id, dice=True)

    def factory(derived_seed):
        return attach(make_policy(PRODUCTION, derived_seed), history, model, bundle, bridge.diagnostics)

    bridge = _recording_bridge()(PRODUCTION, seed=seed, factory=factory)
    decide = bridge.decide

    def timed(*args, **kwargs):
        reply = decide(*args, **kwargs)
        bridge.diagnostics.append(dict(phase=reply['decision'], candidate_ms=reply['think_ms']))
        return reply

    bridge.decide = timed
    return SeatDriver(client, bridge, game_id)


if __name__ == '__main__':
    import sys
    verify_screen(Path(sys.argv[1]), TRADE)
