"""DEV arena only. Keep production timing, offer terms, replies and cancellation."""
from dataclasses import replace
import io
import json
from pathlib import Path
import time

from scripts.artifact_guard import publish, sha256
from scripts.joint_beam import model_scores
from scripts.joint_events import reader
from scripts.joint_field import ROOT, PRODUCTION, candidate_game_id, load, verify_screen
from scripts.joint_openhex import menu
from tools.openhex.arena import _recording_bridge
from tools.openhex.client import SeatDriver, _find_trade
from tools.openhex.state import reconstruct

SPEC = ROOT/'experiments/joint-172-partner.json'


def export(fit):
    import hashlib
    import numpy as np
    import torch

    identity = json.loads(SPEC.read_bytes())['fit']
    raw = (fit/'epoch-2.pt').read_bytes()
    if sha256(fit/'DONE.json') != identity['receipt'] or hashlib.sha256(raw).hexdigest() != identity['checkpoint']:
        raise ValueError('changed five-source fit')
    weights = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    out = io.BytesIO()
    np.savez(out, **{k: v.numpy() for k, v in weights['state_dict'].items()})
    path = ROOT/'runs/partner-172.npz'
    publish(path, lambda p: p.write_bytes(out.getvalue()))
    meta = dict(fit=identity, npz_sha256=sha256(path), width=weights['width'])
    publish(path.with_suffix('.meta.json'), lambda p: p.write_text(json.dumps(meta, sort_keys=True)))


def select_partner(model, obs, history, offer, acceptors):
    import math

    if len(acceptors) not in (2, 3) or len(set(acceptors)) != len(acceptors):
        raise ValueError('invalid acceptors')
    options = menu('offer_settle', obs, acceptors=acceptors)
    scores = model_scores(model, replace(obs, events=history), options, offer)
    if len(scores) != len(options) or not all(map(math.isfinite, scores)):
        raise ValueError('invalid partner logits')
    # Score the training menu, excluding cancellation only at selection.
    return options[max(range(1, len(options)), key=scores.__getitem__)]['partner']


class PartnerDriver(SeatDriver):
    pending = None

    def _offer(self, reply, me):
        self.pending = (reply['engine_action'], me)
        try:
            super()._offer(reply, me)
        finally:
            self.pending = None

    def fetch(self):
        data = super().fetch()
        if self.pending is not None:
            self.last_state = data['state']
        return data

    def submit(self, action, duration_ms=None):
        if self.pending is not None and action['type'] == 'confirmTrade':
            move, me = self.pending
            trade = _find_trade(self.last_state, action['tradeId'])
            if (not trade or trade['proposer'] != me or trade.get('counterTo') is not None
                    or action['partner'] not in trade['accepting']):
                raise ValueError('mismatched standing offer')
            accepting = trade['accepting']
            if len(accepting) > 1:
                start = time.perf_counter()
                _, obs, ctx = reconstruct(self.last_state, me, self.board(), decision='actions')
                seats = ctx['seats']
                offer = dict(give=move['give'], receive=move['receive'])
                choice = select_partner(self.model, obs, self.history()[1], offer,
                                        [seats.engine(c) for c in accepting])
                partner = seats.color(choice)
                if partner not in accepting:
                    raise ValueError('partner outside accepting set')
                elapsed = (time.perf_counter()-start)*1000
                self.bridge.diagnostics.append(dict(phase='offer_settle', candidate_ms=elapsed,
                                                    accepting=len(accepting), changed=partner != action['partner']))
                action = dict(action, partner=partner)
        return super().submit(action, duration_ms)


def driver(*, client, color, seed, arg):
    game_id = candidate_game_id(seed, color)
    bridge = _recording_bridge()(PRODUCTION, seed=seed)
    seat = PartnerDriver(client, bridge, game_id)
    seat.model = load(arg, SPEC)
    seat.history = reader(client, game_id, dice=True)
    decide = bridge.decide

    def timed(*args, **kwargs):
        reply = decide(*args, **kwargs)
        bridge.diagnostics.append(dict(phase=reply['decision'], candidate_ms=reply['think_ms']))
        return reply

    bridge.decide = timed
    return seat


if __name__ == '__main__':
    import sys
    if sys.argv[1] == 'smoke':
        from scripts.joint_trade_smoke import run
        run(Path(sys.argv[2]), spec=SPEC, seed=14769999, diagnostic='accepting')
    else:
        folder = Path(sys.argv[1])
        games = json.loads((folder/'hybrid.json').read_bytes())['per_game']
        choices = [d for g in games for d in g['diagnostics'][g['rotation']] if d.get('phase') == 'offer_settle']
        if not any(d['changed'] for d in choices) or any(d['accepting'] not in (2, 3) for d in choices):
            raise ValueError('no valid partner intervention')
        verify_screen(folder, SPEC)
