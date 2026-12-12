"""Research-only OpenHex local driver for first replies, including counteroffers."""
import copy
from dataclasses import replace
from functools import lru_cache
import io
import json
from pathlib import Path
import time

import torch

from catan_ai.engine import BACKEND
from scripts.artifact_guard import publish, refuse_existing
from scripts.joint_counter_rank import CFG, checked, counter_mask
from scripts.joint_events import reader
from scripts.joint_inputs import joint_inputs
from scripts.joint_model import JointModel, collate_joint
from scripts.joint_openhex import menu, offer_key, res_map
from scripts.joint_routing import PRODUCTION
from scripts.t13_policy_data import board_layout
from tools.openhex.arena import _recording_bridge, percentile, play_game, row_healthy, source_revision
from tools.openhex.client import SeatDriver
from tools.openhex.decide import bundle, openhex_allowed
from tools.openhex.state import reconstruct

SEAL = '6e5e726dc1bdd974cb26182b5b87a14229359fb496a6422452da904f4b3da2ab'
SMOKE = dict(seed=14799999, rotations=4, max_actions=5000, p95_limit=2000,
             gate='Healthy rotations, zero rejections and fallback, at least one counter, reply p95 <=2s. Integration only.')


@lru_cache(maxsize=1)
def load(folder):
    root = Path(folder)
    rank = json.loads(checked(root/'rank/DONE.json', SEAL))
    base = json.loads(checked(root/'quota/DONE.json', CFG['baseline']))
    if rank['fit'] != base['fit'] or not rank['metrics']['passed']:
        raise ValueError('unverified counter fit')

    def weights(name, digest):
        return torch.load(io.BytesIO(checked(root/name, digest)), map_location='cpu', weights_only=True)

    torch.set_num_threads(1)
    model = JointModel(board_layout(), width=64)
    model.load_state_dict(weights('epoch-2.pt', rank['fit']['checkpoint'])['state_dict'])
    model.policy.load_state_dict(weights('quota/policy-0.pt', base['states'][0]))
    specialist = copy.deepcopy(model)
    specialist.policy.load_state_dict(weights('rank/counter.pt', rank['specialist']))
    return model.eval(), specialist.eval()


def responses(obs, state, me, offer):
    if (obs.phase != 'trade_response' or offer.get('counterTo') is not None
            or offer['proposer'] != state['currentPlayer'] or me == state['currentPlayer']):
        raise ValueError('requires original incoming offer')
    standing = {offer_key(res_map(t['offering']), res_map(t['requesting']))
                for t in state['trades'] if t['proposer'] == me}
    options = menu('actions', replace(obs, actions=()), max_offers=1)
    return [*obs.actions, *(dict(a, recipient=obs.trade_offer['owner']) for a in options
                            if offer_key(a['give'], a['receive']) not in standing)]


def pick(base, terms, mask):
    """Choose response class by total probability, then terms conditional on countering."""
    if not torch.isfinite(base).all() or not torch.isfinite(terms).all():
        raise ValueError('nonfinite reply score')
    best = int(base.masked_fill(mask, -torch.inf).argmax())
    if mask.any() and base[mask].logsumexp(0) > base[best]:
        return int(terms.masked_fill(~mask, -torch.inf).argmax())
    return best


@torch.inference_mode()
def choose(models, obs, moves, audit=None):
    base, specialist = models
    batch, _ = collate_joint([(joint_inputs(obs, candidates=moves), {})])
    x = base.encode(batch['graph'], batch['history'])
    args = batch['actions'], batch['legal_mask']
    mask = counter_mask(*args)[0]
    if not (~mask).any() or int(mask.sum()) != len(moves)-len(obs.actions):
        raise ValueError('wrong response menu')
    scores, terms = [m.policy_logits(x, *args)[0] for m in (base, specialist)]
    if audit is not None:
        audit(scores, batch)
    return moves[pick(scores, terms, mask)]


def wire(move, offer):
    if offer.get('counterTo') is not None:
        raise ValueError('cannot counter a counter')
    if move['type'] == 'offer_trade':
        return dict(type='proposeTrade', counterTo=offer['tradeId'],
                    offering=bundle(move['give']), requesting=bundle(move['receive']))
    kind = {'accept_trade': 'acceptTrade', 'reject_trade': 'rejectTrade'}[move['type']]
    return dict(type=kind, tradeId=offer['tradeId'])


class CounterDriver(SeatDriver):
    def act(self, state, me, decision, offer):
        if decision != 'trade_response' or offer.get('counterTo') is not None:
            return super().act(state, me, decision, offer)
        start = time.perf_counter()
        game, obs, ctx = reconstruct(state, me, self.board(), decision=decision, offer=offer,
                                     trade_answers=self.trade_answers())
        obs = replace(obs, actions=openhex_allowed(obs, ctx, game), events=self.history()[1])
        moves = responses(obs, state, me, offer)
        move = getattr(self, 'choose_reply', choose)(self.models, obs, moves, getattr(self, 'audit_reply', None))
        action = wire(move, offer)
        ms = (time.perf_counter()-start)*1000
        self.stats['decisions'] += 1
        self.stats['think_ms'].append(ms)
        # A counter is an off-turn response. Never run the original proposer's
        # wait/confirm/cancel loop, nor submit a second reply to this parent.
        result = self.submit(action, int(ms))
        if not result.get('success'):
            raise ValueError('local response refused')
        self.answered.add(offer['tradeId'])
        self.stats['answers'] += 1
        self.bridge.diagnostics.append(dict(reply_kind=move['type'], reply_ms=ms, menu_size=len(moves)))


def driver(*, client, color, seed, arg):
    return make_seat(client, color, seed, load(arg))


def make_seat(client, color, seed, models):
    if seed % 4:
        raise ValueError('expected candidate slot')
    game_id = f'arena-{seed//16}-r{seed//4%4}-{color}'
    seat = CounterDriver(client, _recording_bridge()(PRODUCTION, seed=seed), game_id)
    seat.models = models
    seat.history = reader(client, game_id, dice=True)
    return seat


def smoke(out):
    refuse_existing(out)
    revision = source_revision()
    if revision['dirty'] or BACKEND!='cython':
        raise ValueError('requires clean Cython')
    start = time.monotonic()
    specs = ['plugin:scripts.joint_counter_live:driver:runs/models']+['ours:'+PRODUCTION]*3
    games = [play_game(SMOKE['seed'], i, specs, SMOKE['max_actions'])[0] for i in range(SMOKE['rotations'])]
    replies = [d for i,g in enumerate(games) for d in g['diagnostics'][i] if 'reply_kind' in d]
    counts = {k: sum(d['reply_kind']==k for d in replies) for k in ('accept_trade','reject_trade','offer_trade')}
    latency = percentile([d['reply_ms'] for d in replies], .95) if replies else None
    clean = all(row_healthy(g) and not g['truncated'] and g['winner_position'] in range(4)
                and all(g[k]==[0]*4 for k in ('defaults','fallbacks','reply_fallbacks','bridge_errors','rejected'))
                for g in games)
    if source_revision()!=revision:
        raise ValueError('changed checkout')
    result = dict(config=SMOKE, source=revision, backend=BACKEND, elapsed_s=time.monotonic()-start,
                  games=games, counts=counts, reply_p95_ms=latency, fit=SEAL, specs=specs,
                  truncated=sum(g['truncated'] for g in games), interval=None,
                  passed=bool(clean and counts['offer_trade'] and latency<=SMOKE['p95_limit']))
    publish(out, lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print(counts, latency, result['passed'])


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    smoke(parser.parse_args().out)
