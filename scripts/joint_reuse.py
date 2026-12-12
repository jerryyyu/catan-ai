"""Measure exact root encoding reuse and terminal branch pruning in the T12s picker."""
import argparse
from pathlib import Path
import time

import numpy as np

from scripts.joint_beam import model_scores
from scripts.joint_rank import RankedPlanner, first
from scripts.joint_union import eligible, run


class ReusePlanner(RankedPlanner):
    reuse = True
    root_cache = None

    def _pick(self, view, seat, fixed=True):
        if not self.reuse or not fixed or not self.ranking:
            return super()._pick(view, seat, fixed)
        if self.model.training or self.root_cache is not None:
            raise ValueError('expected non-nested inference')
        self.root_cache = {}
        try:
            return super()._pick(view, seat, fixed)
        finally:
            self.root_cache = None

    def _prior_scores(self, context, moves):
        return model_scores(self.model, context, moves, root_cache=self.root_cache)

    def _beam_scores(self, obs, moves):
        if self.root_cache is None:
            return super()._beam_scores(obs, moves)
        # A sole action has log probability zero. Without an eligible
        # extension the beam already recorded any legal end-turn leaf.
        if len(moves) == 1 or not any(map(eligible, moves)):
            return [0.] * len(moves)
        return model_scores(self.model, obs, moves, root_cache=self.root_cache)


class ReuseProbe(ReusePlanner):
    flip = False

    def _openhex_sequences(self, view, seat):
        self.plans = super()._openhex_sequences(view, seat)
        return self.plans

    def compare(self, view, target):
        self.flip = not self.flip
        costs, choices = {}, {}
        for enabled in (self.flip, not self.flip):
            self.reuse = enabled
            self.plans = None
            wall, cpu = time.perf_counter_ns(), time.thread_time_ns()
            pick = self._pick(view, view.seat)
            key = 'reuse' if self.reuse else 'original'
            costs[key] = [(time.thread_time_ns()-cpu)/1e6, (time.perf_counter_ns()-wall)/1e6]
            if self.plans is None or pick is None or first(pick) not in view.actions or self.root_cache is not None:
                raise ValueError('invalid picker result')
            choices[key] = (self.plans, pick)
        if choices['original'] != choices['reuse']:
            raise ValueError('changed plans or choice')
        return dict(costs=costs, reuse_first=self.flip, plans=len(self.plans), hit=first(pick) == target)


def summarize(games, cfg):
    costs = np.array([[np.sum([r['costs'][k] for r in rows], axis=0) for k in ('original', 'reuse')]
                      for rows in games.values()])
    if len(games) != cfg['games'] or not np.isfinite(costs).all() or costs.min() <= 0:
        raise ValueError('incomplete picker benchmark')
    ids = np.random.default_rng(cfg['seed']).integers(len(games), size=(cfg['bootstrap'], len(games)))
    old, new = costs[ids].sum(1).transpose(1, 0, 2)
    ci = np.quantile(old / new, [.025, .975], axis=0)
    old, new = costs.sum(0)
    rows = [r for group in games.values() for r in group]
    p95 = np.quantile([r['costs']['reuse'][1] for r in rows], .95)
    return dict(n=len(rows), cpu_wall_speedup=(old/new).tolist(), ci95=ci.tolist(), p95_ms=p95,
                passed=bool(ci[0, 0] > cfg['minimum_speedup'] and p95 < cfg['max_p95_ms']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('root', 'greedy', 'fit', 'out'):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()), probe=ReuseProbe, summary=summarize, ranked=True, reuse=True)
