"""Probe actual ET planner choices and a policy override on legal card menus."""
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
import random
import argparse
import time

import numpy as np

from scripts.joint_field import PRIOR, load
from scripts.joint_rank import RankedPlanner, model_scores
from scripts.joint_union import (
    BACKEND, JointExtractor, continuation_games, fold_steps, inventory,
    publish, refuse_existing, sha256, source_revision, unpack,
)

PLAN = dict(seed=172250, shard=2, per_group=6, bootstrap=4000,
            gate='Reused Greedy DEV. Require positive paired game 95% lower bound for exact '
                 'agreement gain on sampled opportunities, at least 20 changes across 10 games '
                 'and combined p95 under 2000 ms. Diagnostic only, no strength claim.')
DEFER = dict(PLAN, shard=1, seed=172255,
             gate='Separate Greedy DEV panel from shard 2 discovery. Defer only post-roll knights '
                  'when ending ranks strictly first. Require positive paired game 95% lower bound '
                  'on exact agreement, 20 changes across 10 games and combined p95 under 2000 ms.')
KNIGHT = dict(type='play_development', card='knight')
BUY = dict(type='buy_development')


def group(phase, moves):
    if phase == 'roll' and KNIGHT in moves:
        return 'pre'
    if phase == 'actions' and {'type': 'end_turn'} in moves:
        if KNIGHT in moves:
            return 'both' if BUY in moves else 'post'
        if BUY in moves:
            return 'buy'
    return None


def reroute(view, served, rank):
    """Only intervene on roll or a bare stop. Keep plays, builds, purchases and offers."""
    if (not group(view.phase, view.actions) or served not in view.actions
            or served['type'] != ('roll' if view.phase == 'roll' else 'end_turn')):
        return served
    scores = rank(view.actions)
    if len(scores) != len(view.actions) or not np.isfinite(scores).all():
        raise ValueError('bad policy output')
    i = int(np.argmax(scores))
    if view.actions[i] in (KNIGHT, BUY) and scores[i] > scores[view.actions.index(served)]:
        return view.actions[i]
    return served


def defer_knight(view, served, rank):
    stop = {'type': 'end_turn'}
    if (view.phase != 'actions' or served != KNIGHT or served not in view.actions
            or stop not in view.actions):
        return served
    scores = rank(view.actions)
    if len(scores) != len(view.actions) or not np.isfinite(scores).all():
        raise ValueError('bad policy output')
    i = view.actions.index(stop)
    if all(scores[i] > score for j, score in enumerate(scores) if j != i):
        return view.actions[i]
    return served


class Cards(RankedPlanner):
    route = staticmethod(reroute)

    def choose(self, view, seat):
        served = super().choose(view, seat)
        def rank(moves):
            context = replace(view, events=self.read_history())
            return model_scores(self.model, context, moves)
        pick = self.route(view, served, rank)
        self.card_choice = (served, pick)
        return pick


class DeferKnight(Cards):
    route = staticmethod(defer_knight)


def kind(action):
    return 'knight' if action == KNIGHT else action['type']


def sample(replay, data, model, cfg, plan=PLAN):
    planner = DeferKnight if plan == DEFER else Cards
    ex = JointExtractor(replay)
    pool = {}

    def capture(state, action):
        ex.on_action(state, action)
        for j, (obs, options, _) in enumerate(ex.pending):
            i = len(ex.rows)-len(ex.pending)+j
            inputs, labels, seat, phase = ex.rows[i]
            key = group(phase, obs.actions)
            if not key:
                continue
            t = labels['policy']
            lo, hi = data['offsets'][i:i+2]
            if (obs.phase != phase or t < 0 or data['labels'][i, 0] != t or seat != obs.seat
                    or not np.array_equal(data['actions'][lo:hi], inputs['actions'])
                    or not np.array_equal(data['history'][i], inputs['history'])
                    or not np.array_equal(data['graph'][i], np.asarray(inputs['graph'], dtype=np.float32))):
                raise ValueError('decision alignment failed')
            pool.setdefault(key, []).append((i, obs, options[t]))

    final = fold_steps(replay, capture)
    if (len(ex.history) != len(data['labels']) or
            {p['color']: p['botId'] for p in replay['players']}[final.winner.value] != replay['winnerBotId']):
        raise ValueError('bad replay')
    seed = replay['seed']
    rows = []
    for key, values in sorted(pool.items()):
        rng = random.Random(f"{plan['seed']}/{seed}/{key}")
        for i, obs, teacher in rng.sample(values, min(plan['per_group'], len(values))):
            # One independent decision. Do not retain hypothetical offer or plan state across samples.
            history = tuple(ex.history[:i])
            bot = planner(random.Random(seed+i), model, cfg, lambda history=history: history)
            start = time.monotonic()
            pick = bot.choose(obs, obs.seat)
            ms = (time.monotonic()-start)*1000
            served, actual = bot.card_choice
            if (pick != actual or (pick != served and pick not in obs.actions)
                    or (served not in obs.actions and served['type'] != 'offer_trade')):
                raise ValueError('invalid planner action')
            rows.append(dict(index=i, group=key, teacher=kind(teacher), base=kind(served),
                             pick=kind(pick), before=teacher == served, after=teacher == pick,
                             changed=served != pick, forced=bool(bot.stats['settle_forced']), ms=ms))
    return dict(population={k: len(v) for k, v in pool.items()}, rows=rows)


def summarize(games, plan=PLAN):
    counts = []
    times = []
    for game in games.values():
        rows = game['rows']
        if (len({r['index'] for r in rows}) != len(rows)
                or any(not r['changed'] and r['before'] != r['after'] for r in rows)):
            raise ValueError('invalid decisions')
        times.extend(r['ms'] for r in rows)
        counts.append([len(rows), *(sum(r[k] for r in rows) for k in ('before','after','changed'))])
    x = np.asarray(counts)
    if not times or not np.isfinite(times).all() or min(times) < 0:
        raise ValueError('missing or invalid timing')
    draw = np.random.default_rng(plan['seed']).integers(len(x), size=(plan['bootstrap'], len(x)))
    samples = x[draw].sum(1)
    if min(samples[:, 0]) == 0:
        raise ValueError('insufficient coverage')
    ci = np.quantile((samples[:, 2]-samples[:, 1])/samples[:, 0], [.025,.975]).tolist()
    n, old, new, flips = x.sum(0).tolist()
    affected = int(np.count_nonzero(x[:, 3]))
    p95 = float(np.quantile(times, .95))
    return dict(n=n, old=old, new=new, changes=flips, affected=affected, ci95=ci, p95_ms=p95,
                passed=ci[0] > 0 and flips >= 20 and affected >= 10 and p95 < 2000)


def run(out, plan=PLAN):
    if plan not in (PLAN, DEFER):
        raise ValueError("unknown card experiment")
    evaluate(out, plan, sample, summarize)


def evaluate(out, plan, sampler, report):
    refuse_existing(out)
    rev = source_revision()
    if rev['dirty'] or BACKEND != 'cython':
        raise ValueError('clean Cython required')
    start = time.monotonic()
    cfg = json.loads(PRIOR.read_bytes())
    parent = Path('runs/scale/DONE.json')
    if sha256(parent) != cfg['fit']['receipt']:
        raise ValueError('unverified source fit')
    fit = json.loads(parent.read_bytes())
    model = load(cfg['artifacts']['joint']['stem'])
    scale = json.loads(Path('experiments/joint-172-scale.json').read_bytes())
    index = plan['shard']
    name = f'greedy-{index}'
    root = Path('runs/greedy')
    source = root/f'shard-{index:05d}.receipt.json'
    games = {}
    with ExitStack() as stack:
        archives, hashes, roles = inventory(Path('runs/input'), scale, stack)
        expected = {s for n, s in roles['dev'] if n == name}
        if (fit['inputs'] != hashes or fit['roles'] != json.loads(json.dumps(roles))
                or not expected or sha256(source) != scale['source_sha256'][name]):
            raise ValueError('wrong source')
        for replay in continuation_games(root, index):
            seed = replay['seed']
            if seed in expected:
                if seed in games:
                    raise ValueError('duplicate replay')
                data = unpack(archives[name].read(str(seed)))
                games[seed] = sampler(replay, data, model, cfg['picker'], plan)
                if len(games) % 10 == 0:
                    print(len(games), flush=True)
    if set(games) != expected or rev != source_revision() or sha256(source) != scale['source_sha256'][name]:
        raise ValueError('changed inputs')
    summary = report(games, plan)
    result = dict(plan=plan, revision=rev, backend=BACKEND, config=cfg, inputs=hashes, games=games,
                  summary=summary, truncated_seeds=[], elapsed_s=time.monotonic()-start)
    publish(out, lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--defer', action='store_true')
    args = parser.parse_args()
    run(args.out, DEFER if args.defer else PLAN)
