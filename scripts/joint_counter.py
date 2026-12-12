"""Rebuild OH1 games with first-response counters alongside accept and reject."""

import argparse
from collections import defaultdict
from pathlib import Path
import random

from catan_ai.engine import RESOURCES
from scripts.joint_openhex import Candidate, offer_key, offer_templates, res_map
from scripts.joint_public import PublicExtractor, Unmapped, run
from tools.openhex.decide import bundle
from tools.openhex.state import pending_decision


def responses(obs, view, color, offer):
    """Only the filtered public snapshot and the responder's own hand are needed."""
    if (obs.phase != 'trade_response' or offer.get('counterTo') is not None
            or offer['proposer'] != view['currentPlayer'] or color == view['currentPlayer']):
        raise ValueError('expected an original offer to a non-active seat')
    standing = {offer_key(res_map(t['offering']), res_map(t['requesting']))
                for t in view['trades'] if t['proposer'] == color}
    counts = tuple(obs.players[obs.seat].resources[r] for r in RESOURCES)
    return [*obs.actions, *(dict(type='offer_trade', recipient=obs.trade_offer['owner'],
                                 give=dict(give), receive=dict(get))
                            for key, give, get in offer_templates(counts) if key not in standing)]


def to_counter(move, offer):
    if move['type'] != 'offer_trade' or offer.get('counterTo') is not None:
        raise ValueError('invalid counter')
    return dict(type='proposeTrade', counterTo=offer['tradeId'],
                offering=bundle(move['give']), requesting=bundle(move['receive']))


class CounterExtractor(PublicExtractor):
    def __init__(self, replay):
        super().__init__(replay)
        self.answered = defaultdict(set)
        self.context = None
        self.recovered = 0
        self.checked = 0
        self.newly_supervised_rejects = 0
        self.masked_followups = 0
        self.masked_rejects = 0

    def build(self, decision, obs, seat, **kwargs):
        if self.context is None:
            return super().build(decision, obs, seat, **kwargs)
        from openhex.engine import OpenHexEngine
        from openhex.json_codec import _action_from_json
        state, view, color, offer = self.context
        options = responses(obs, view, color, offer)
        # The reference state only audits candidates. Never drop an option based
        # on privileged data or use the recorded terms to construct a candidate.
        engine = OpenHexEngine(random.Random(0))
        for move in options[len(obs.actions):]:
            raw = dict(to_counter(move, offer), player=color)
            error = engine._validate(state, _action_from_json(raw))
            if error:
                raise ValueError(f'invalid counter candidate: {error}')
            self.checked += 1
        self.pending.append((obs, options, None))
        return [Candidate(move) for move in options]

    def decide(self, state, color, a):
        counter = a['type'] == 'proposeTrade' and a.get('counterTo') is not None
        if not counter and a['type'] not in ('acceptTrade', 'rejectTrade'):
            return super().decide(state, color, a)
        key = a['counterTo'] if counter else a['tradeId']
        view = self.view(state, color)
        decision, offer = pending_decision(view, color, self.answered[color])
        self.answered[color].add(key)
        if (decision != 'trade_response' or offer['tradeId'] != key or offer.get('counterTo') is not None):
            if counter:
                self.skipped['counter_not_pending'] += 1
                return
            # Keep the public event, but never teach two responses to the same offer.
            self.mask = color != view['currentPlayer']
            return super().decide(state, color, a)
        chosen = (dict(type='offer_trade', give=res_map(a['offering']), receive=res_map(a['requesting']))
                  if counter else dict(type='accept_trade' if a['type'] == 'acceptTrade' else 'reject_trade'))
        self.context = state, view, color, offer
        try:
            self.record(view, color, 'trade_response', chosen, offer=offer)
            self.recorded_counter = counter
            self.first_answer = not counter
        except Unmapped as exc:
            if not counter or str(exc) != 'offer_outside_candidate_shapes' or self.decisions:
                raise
            self.skipped['counter_outside_shapes'] += 1
            self.pending.clear()
        finally:
            self.context = None

    def on_action(self, state, action):
        self.mask = self.recorded_counter = False
        self.first_answer = False
        before = len(self.rows)
        super().on_action(state, action)
        if self.first_answer:
            obs, options, _ = self.pending[-1]
            label = self.rows[-1][1]['policy']
            if len(obs.actions) == 1 and len(options) > 1:
                if label != 0 or options[0]['type'] != 'reject_trade':
                    raise ValueError('unexpected newly supervised response')
                self.newly_supervised_rejects += 1
        if self.mask or self.recorded_counter:
            if len(self.rows) != before + 1 or self.rows[-1][3] != 'trade_response':
                raise ValueError('missing response')
            if self.mask:
                label = self.rows[-1][1]['policy']
                if label >= 0:
                    kind = self.pending[-1][1][label]['type']
                    if kind not in ('accept_trade', 'reject_trade'):
                        raise ValueError('unexpected masked response')
                    self.masked_followups += 1
                    self.masked_rejects += int(kind == 'reject_trade')
                self.rows[-1][1]['policy'] = -100
                self.skipped['answer_not_pending'] += 1
            if self.recorded_counter:
                # Match the live history reader, which omits counter proposals.
                self.history.pop()
                self.recovered += 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('archive', 'meta', 'out'):
        parser.add_argument(key, type=Path)
    parser.add_argument('index', type=int)
    run(**vars(parser.parse_args()), extractor_cls=CounterExtractor)
