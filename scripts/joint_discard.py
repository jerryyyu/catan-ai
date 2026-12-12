"""Compare whole-hand discard ranking to sequential production choices in the bridge."""
from pathlib import Path
import sys
import time

import numpy as np

from scripts.joint_beam import JointPolicy
from scripts.joint_cards import JointExtractor, evaluate, fold_steps, summarize
from scripts.joint_inputs import joint_inputs
from scripts.joint_routing import PRODUCTION
from tools.openhex.decide import Bridge

PLAN = dict(seed=172267, shard=3, bootstrap=4000,
            gate='Reused Greedy DEV. All nonforced discards. Exact bundle agreement gain must '
                 'have positive game bootstrap 95% lower bound, >=20 changes in >=10 games, '
                 'combined bridge p95 below 2s and no fallback. Imitation only.')


class Probe(JointPolicy):
    inputs = None

    def rank(self, obs, moves, offer=None):
        if self.inputs is not None or obs.phase != 'discard':
            raise ValueError('expected one ranking per bundle')
        self.inputs = joint_inputs(obs, candidates=moves)
        return super().rank(obs, moves, offer)


class Extract(JointExtractor):
    def record(self, view, color, decision, chosen, **kwargs):
        if decision == 'discard':
            self.snapshot = view, color, self.trade_answers()
        return super().record(view, color, decision, chosen, **kwargs)


def choice(reply, options):
    if ('fallback' in reply or reply['decision'] != 'discard'
            or reply['action']['type'] != 'discardResources'
            or reply['engine_action'] not in options):
        raise ValueError('invalid bridge discard')
    return options.index(reply['engine_action'])


def sample(replay, data, model, cfg, plan):
    ex = Extract(replay)
    rows = []
    forced = []

    def capture(state, action):
        ex.snapshot = None
        ex.on_action(state, action)
        if ex.snapshot is None:
            return
        view, color, answers = ex.snapshot
        (obs, options, _), = ex.pending
        i = len(ex.rows)-1
        inputs, labels, seat, phase = ex.rows[i]
        t = labels['policy']
        lo, hi = data['offsets'][i:i+2]
        if (phase != 'discard' or seat != obs.seat or data['labels'][i, 0] != t
                or not np.array_equal(data['actions'][lo:hi], inputs['actions'])
                or not np.array_equal(data['history'][i], inputs['history'])
                or not np.array_equal(data['graph'][i], np.asarray(inputs['graph'], dtype=np.float32))):
            raise ValueError('replay mismatch')
        if len(options) == 1 and t == -100:
            forced.append(i)
            return
        if t not in range(len(options)):
            raise ValueError('unmapped discard')
        history = tuple(ex.history[:i])
        learned = Probe(model, read_history=lambda: (i, history))
        seed = replay['seed'] + i
        base = Bridge(PRODUCTION, seed)
        candidate = Bridge(PRODUCTION, seed, factory=lambda _: learned)
        args = dict(game_id=f'discard-{seed}', decision='discard', trade_answers=answers)
        start = time.monotonic()
        a = base.decide(view, color, ex.board, **args)
        b = candidate.decide(view, color, ex.board, **args)
        elapsed = 1000*(time.monotonic()-start)
        old, new = choice(a, options), choice(b, options)
        if learned.inputs != inputs or learned.plan:
            raise ValueError('discard features or bundle drift')
        rows.append(dict(index=i, options=len(options), target=t, old=old, new=new,
                         before=old == t, after=new == t, changed=old != new, ms=elapsed,
                         served_ms=a['think_ms'], model_ms=b['think_ms']))

    final = fold_steps(replay, capture)
    if (len(ex.history) != len(data['labels']) or
            {p['color']: p['botId'] for p in replay['players']}[final.winner.value] != replay['winnerBotId']):
        raise ValueError('bad replay')
    return dict(rows=rows, forced=forced)


if __name__ == '__main__':
    evaluate(Path(sys.argv[1]), PLAN, sample, summarize)
