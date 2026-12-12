"""Replace the expansion margin with a capped policy prior over the same T12s plans."""
from dataclasses import replace
from pathlib import Path
import random
import sys
import time

import numpy as np

from catan_ai.pv_search import candidate_sequences
from scripts.joint_cards import JointExtractor, evaluate, fold_steps, summarize
from scripts.joint_picker_speed import FastPicker
from scripts.joint_rank import adjust, model_scores

PLAN = dict(seed=172263, shard=0, per_group=4, bootstrap=4000,
            gate='Reused Greedy DEV, before any outgoing offer this turn. Require positive '
                 'game-bootstrap 95% lower bound on exact first action agreement against both '
                 'the original expansion rule and zero margin without the policy prior, '
                 '20 changes in 10 games per contrast and joint p95 under 2000 ms. Imitation only.')


def settlement_pick(scored):
    # Settlement candidates precede other sequences, as in production.
    if not scored:
        return None
    best = max(scored, key=lambda item: item[1])[0]
    if any(a['type'] == 'build_settlement' for a in best):
        return best[0]
    return None


class NoMargin(FastPicker):
    use_prior = False

    def _expansion(self, view, seat):
        settle = self.settlement_sequences(view, seat)
        if not settle:
            return None
        self._served_tree = None
        others = candidate_sequences(self, view, seat, self.K)
        paths = settle + [s for s in others if s not in settle]
        scored = self._score_sequences(view, seat, paths)
        if self.use_prior and scored:
            context = replace(view, events=self.read_history())
            scores = model_scores(self.model, context, view.actions)
            scored = adjust(scored, view.actions, scores, self.cfg)
        pick = settlement_pick(scored)
        if pick is not None:
            self.stats['settle_forced'] += 1
            if pick['type'] == 'bank_trade':
                self.stats['settle_bank_completed'] += 1
        return pick


class Vote(NoMargin):
    use_prior = True


def before_offer(history):
    for event in reversed(history):
        kind = event['action']['type']
        if kind in ('roll','end_turn'):
            return True
        if kind == 'offer_trade':
            return False
    return True


def broadcast(move):
    if move['type'] == 'offer_trade':
        return {k: move[k] for k in ('type','give','receive')}
    return move


def sample(replay, data, model, cfg, plan):
    ex = JointExtractor(replay)
    pool = {}
    seed = replay['seed']
    probe = FastPicker(random.Random(seed), model, cfg, lambda: ())

    def capture(state, action):
        ex.on_action(state, action)
        for j, (obs, options, _) in enumerate(ex.pending):
            i = len(ex.rows)-len(ex.pending)+j
            inputs, labels, seat, phase = ex.rows[i]
            if (phase != 'actions' or {'type':'end_turn'} not in obs.actions
                    or not before_offer(ex.history[:i]) or not probe.settlement_sequences(obs, seat)):
                continue
            t = labels['policy']
            lo, hi = data['offsets'][i:i+2]
            if (obs.phase != phase or t < 0 or data['labels'][i, 0] != t or seat != obs.seat
                    or not np.array_equal(data['actions'][lo:hi], inputs['actions'])
                    or not np.array_equal(data['history'][i], inputs['history'])
                    or not np.array_equal(data['graph'][i], np.asarray(inputs['graph'], dtype=np.float32))):
                raise ValueError('decision alignment failed')
            key = 'direct' if any(m['type']=='build_settlement' for m in obs.actions) else 'indirect'
            pool.setdefault(key, []).append((i, obs, options[t]))

    final = fold_steps(replay, capture)
    if (len(ex.history) != len(data['labels']) or
            {p['color']: p['botId'] for p in replay['players']}[final.winner.value] != replay['winnerBotId']):
        raise ValueError('bad replay')
    rows = []
    for key, values in sorted(pool.items()):
        rng = random.Random(f"{plan['seed']}/{seed}/{key}")
        for i, obs, teacher in rng.sample(values, min(plan['per_group'], len(values))):
            history = tuple(ex.history[:i])
            choices, forced = [], []
            start = time.monotonic()
            for cls in (FastPicker, NoMargin, Vote):
                bot = cls(random.Random(seed+i), model, cfg, lambda h=history: h)
                move = bot.choose(obs, obs.seat)
                if move not in obs.actions and move['type'] != 'offer_trade':
                    raise ValueError('invalid action')
                choices.append(broadcast(move))
                forced.append(bool(bot.stats['settle_forced']))
            rows.append(dict(index=i, group=key, teacher=broadcast(teacher), choices=choices,
                             forced=forced, ms=1000*(time.monotonic()-start)))
    return dict(population={k: len(v) for k, v in pool.items()}, rows=rows)


def report(games, plan):
    results = {}
    for i, name in enumerate(('served_margin','no_margin')):
        paired = {}
        for seed, game in games.items():
            rows = []
            for r in game['rows']:
                a, b = r['choices'][i], r['choices'][2]
                rows.append(dict(index=r['index'], ms=r['ms'], before=a==r['teacher'],
                                 after=b==r['teacher'], changed=a!=b))
            paired[seed] = dict(rows=rows)
        results[name] = summarize(paired, plan)
    return dict(arms=results, passed=all(r['passed'] for r in results.values()))


if __name__ == '__main__':
    evaluate(Path(sys.argv[1]), PLAN, sample, report)
