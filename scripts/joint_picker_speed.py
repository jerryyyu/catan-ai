"""Reuse the root encoder and skip rankings that cannot affect the beam."""
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

from scripts.joint_beam import model_scores, predictable
from scripts.joint_field import load, PRIOR
from scripts.joint_inputs import joint_inputs
from scripts.joint_model import collate_joint
from scripts.joint_rank import RankedPlanner, first
from scripts.joint_union import (
    BACKEND, UnionPlanner, continuation_games, eligible, inspect_game, inventory, publish,
    refuse_existing, sha256, source_revision, union_paths, unpack,
)

PLAN = dict(seed=172253, games=32, sample_per_game=8, shard=3, bootstrap=4000,
            gate='Same ordered scored sequences, raw scores and chosen plan on every sample. '
                 'Paired game CPU speedup lower 95% bound >=1.15 to save at least 13% picker CPU '
                 'on shared simulation workers. Wall time and p95 descriptive. No strength claim.')


def irrelevant(moves, width):
    # No children can enter the frontier. The only possible additional leaf is a single
    # purchase, guaranteed to survive the cut if the whole menu fits.
    if any(map(predictable, moves)):
        return False
    buys = sum(m['type'] == 'buy_development' for m in moves)
    return buys == 0 or (buys == 1 and len(moves) <= width)


class FastPicker(RankedPlanner):
    root = None

    @torch.inference_mode()
    def _pick(self, view, seat, fixed=True):
        if not fixed or not self.ranking or not self.enabled:
            return super()._pick(view, seat, fixed)
        if self.model.training or self.root is not None:
            raise ValueError('requires non-reentrant inference')
        history = self.read_history()
        context = replace(view, events=history)
        inputs = joint_inputs(context, candidates=view.actions)
        batch, _ = collate_joint([(inputs, {})])
        device = next(self.model.parameters()).device
        graph, past, actions, mask = (batch[k].to(device) for k in ('graph','history','actions','legal_mask'))
        tokens = self.model.encode(graph, past)
        logits = self.model.policy_logits(tokens, actions, mask)
        self.prior = (view.actions, logits.log_softmax(-1)[0].tolist())
        try:
            self.root = view, history, tokens, actions
            return UnionPlanner._pick(self, view, seat, fixed)
        finally:
            self.prior = self.root = None

    def _extend(self, view, base):
        if self.root is None:
            return super()._extend(view, base)
        original, history, tokens, actions = self.root
        if view is not original:
            raise ValueError('different root')
        width = self.cfg['width']

        def initial(moves):
            # Re-run the small head on the exact subset to preserve shape and normalization.
            indices = [i for i, a in enumerate(view.actions) if eligible(a)]
            if [view.actions[i] for i in indices] != moves:
                raise ValueError('different root menu')
            subset = actions[:, indices].contiguous()
            mask = torch.ones(subset.shape[:2], device=actions.device, dtype=torch.bool)
            return self.model.policy_logits(tokens, subset, mask).log_softmax(-1)[0].tolist()

        def rank(obs, moves):
            if irrelevant(moves, width):
                return [0.]*len(moves)
            return model_scores(self.model, obs, moves)

        return union_paths(view, base, history, self, rank, width, self.cfg['depth'], initial=initial)


class Capture:
    def _score_sequences(self, *args, **kwargs):
        scored = super()._score_sequences(*args, **kwargs)
        self.ordered = [(seq, float(value).hex()) for seq, value, _ in scored]
        return scored


class Standard(Capture, RankedPlanner):
    pass


class Optimized(Capture, FastPicker):
    pass


class Pair:
    def __init__(self, model, cfg):
        self.order = 0
        self.arms = [cls(random.Random(PLAN['seed']), model, cfg, lambda: self.read_history())
                     for cls in (Standard, Optimized)]

    def compare(self, obs, target):
        order = self.order % 2
        self.order += 1
        result = [None, None]
        for i in (order, 1-order):
            bot = self.arms[i]
            bot.ordered = None
            cpu, wall = time.process_time_ns(), time.perf_counter_ns()
            plan = bot._pick(obs, obs.seat)
            wall, cpu = time.perf_counter_ns()-wall, time.process_time_ns()-cpu
            if (plan is None or first(plan) not in obs.actions or not bot.ordered
                    or bot.prior is not None or getattr(bot, 'root', None) is not None):
                raise ValueError('invalid picker')
            raw = json.dumps([bot.ordered, plan], sort_keys=True, allow_nan=False).encode()
            result[i] = dict(digest=hashlib.sha256(raw).hexdigest(), cpu=cpu, wall=wall)
        if result[0]['digest'] != result[1]['digest']:
            raise ValueError('different scored plans or choice')
        return dict(first_arm=order, kind=target['type'], arms=result)


def summary(games):
    if len(games) != PLAN['games']:
        raise ValueError('missing games')
    rows = [r for g in games.values() for r in g]
    if any(not g or len({r['index'] for r in g}) != len(g) for g in games.values()) or any(
            len(r['arms']) != 2 or r['arms'][0]['digest'] != r['arms'][1]['digest'] for r in rows):
        raise ValueError('unpaired observations')
    draw = np.random.default_rng(PLAN['seed']).integers(len(games), size=(PLAN['bootstrap'],len(games)))
    report = dict(n=len(rows))
    for field in ('cpu','wall'):
        values = np.array([[a[field] for a in r['arms']] for r in rows])/1e6
        if not np.isfinite(values).all() or values.min() <= 0:
            raise ValueError('invalid duration')
        totals = np.add.reduceat(values, np.cumsum([0]+[len(g) for g in games.values()][:-1]), axis=0)
        samples = totals[draw].sum(1)
        report[field] = dict(speedup=float(values[:,0].sum()/values[:,1].sum()),
                             mean_ms=values.mean(0).tolist(), p95_ms=np.quantile(values,.95,axis=0).tolist(),
                             ci95=np.quantile(samples[:,0]/samples[:,1], [.025,.975]).tolist())
    report['passed'] = report['cpu']['ci95'][0] >= 1.15
    return report


def run(out):
    refuse_existing(out)
    start = time.monotonic()
    rev = source_revision()
    if rev['dirty'] or BACKEND != 'cython':
        raise ValueError('requires clean Cython')
    cfg = json.loads(PRIOR.read_bytes())
    scale = json.loads(Path('experiments/joint-172-scale.json').read_bytes())
    path = Path('runs/scale/DONE.json')
    if sha256(path) != cfg['fit']['receipt']:
        raise ValueError('changed fit')
    done = json.loads(path.read_bytes())
    bot = Pair(load(cfg['artifacts']['joint']['stem']), cfg['picker'])
    games = {}
    warmup = None
    root = Path('runs/greedy')
    index = PLAN['shard']
    name = f'greedy-{index}'
    receipt = root/f'shard-{index:05d}.receipt.json'
    with ExitStack() as stack:
        archives, hashes, roles = inventory(Path('runs/input'), scale, stack)
        if (hashes != done['inputs'] or json.loads(json.dumps(roles)) != done['roles']
                or sha256(receipt) != scale['source_sha256'][name]):
            raise ValueError('changed source')
        keys = random.Random(PLAN['seed']).sample([s for n,s in roles['dev'] if n == name], PLAN['games']+1)
        for replay in continuation_games(root, index):
            s = replay['seed']
            if s not in keys:
                continue
            if s in games or (warmup is None) != (s == min(keys)):
                raise ValueError('duplicate or unordered warmup game')
            data = unpack(archives[name].read(str(s)))
            rows = inspect_game(bot, replay, data, PLAN, include_end=True)
            if s != min(keys):
                games[s] = rows
                print(s, len(games), flush=True)
            else:
                warmup = rows
    if set(games) != set(keys)-{min(keys)} or not warmup or rev != source_revision():
        raise ValueError('unmatched panel')
    stats = summary(games)
    record = dict(plan=PLAN, revision=rev, backend=BACKEND, config=cfg, inputs=hashes,
                  warmup_seed=min(keys), games=games, metrics=stats, elapsed_s=time.monotonic()-start,
                  truncated_seeds=[])
    publish(out, lambda p: p.write_text(json.dumps(record, allow_nan=False)))
    print(stats)


if __name__ == '__main__':
    run(Path(sys.argv[1]))
