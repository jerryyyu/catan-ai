"""Use a capped first-move policy prior to rerank close T12s plans."""

import argparse
from dataclasses import replace
import math
from pathlib import Path
import time

import numpy as np

from scripts.joint_beam import model_scores
from scripts.joint_union import Probe, UnionPlanner, run


def first(seq):
    return seq[0] if seq else {'type': 'end_turn'}


def adjust(scored, moves, scores, cfg):
    """Penalize each distinct first move once, independent of continuation length."""
    if len(moves) != len(scores) or not all(map(math.isfinite, scores)):
        raise ValueError('invalid policy scores')
    if not scored:
        return []
    priors = [scores[moves.index(first(seq))] for seq, _, _ in scored]
    peak = max(priors)
    return [(seq, value - min(cfg['max_penalty'], cfg['prior_weight'] * (peak - prior)), world)
            for (seq, value, world), prior in zip(scored, priors, strict=True)]


class RankedPlanner(UnionPlanner):
    ranking = True
    prior = None

    def _prior_scores(self, context, moves):
        return model_scores(self.model, context, moves)

    def _pick(self, view, seat, fixed=True):
        # Scope to the plan picker. The separate expansion override also uses
        # _argmax and must retain its original score units and margins.
        if not fixed or not self.ranking:
            return super()._pick(view, seat, fixed)
        context = view if self.read_history is None else replace(view, events=self.read_history())
        self.prior = (view.actions, self._prior_scores(context, view.actions))
        try:
            return super()._pick(view, seat, fixed)
        finally:
            self.prior = None

    def _argmax(self, scored):
        if self.prior is not None:
            scored = adjust(scored, *self.prior, self.cfg)
        return super()._argmax(scored)


def screened_context(view):
    """Match the post-setup OpenHex input without changing engine or planner state."""
    if view.phase in ('setup_settlement', 'setup_road') or view.setup_index == 0:
        return view
    return replace(view, setup_index=0)


class ServingPlanner(RankedPlanner):
    """Apply the arena convention only at the two served joint-policy calls."""

    def _prior_scores(self, context, moves):
        return super()._prior_scores(screened_context(context), moves)

    def _beam_scores(self, obs, moves):
        return super()._beam_scores(screened_context(obs), moves)


class RankProbe(RankedPlanner, Probe):
    def compare(self, view, target):
        self.ranking = False
        row = super().compare(view, target)
        union = self.starts
        self.ranking = True
        start = time.monotonic()
        pick = self._pick(view, view.seat)
        elapsed = 1000 * (time.monotonic()-start)
        if pick is None or first(pick) not in view.actions or self.starts != union:
            raise ValueError('reranking changed candidates or returned invalid choice')
        return dict(row, ranked_hit=first(pick) == target, ranked_ms=elapsed,
                    pick_kind=first(pick)['type'])


def summarize(games, cfg):
    counts = []
    times = []
    for rows in games.values():
        buy = [r for r in rows if r['kind'] == 'buy_development']
        counts.append([len(rows), *(sum(r[k] for r in rows) for k in ('base_hit', 'hit', 'ranked_hit')),
                       len(buy), sum(r['base_hit'] for r in buy), sum(r['ranked_hit'] for r in buy)])
        times.extend(r['ranked_ms'] for r in rows)
    matrix = np.array(counts)
    if (len(games) != cfg['games'] or not matrix[:, 0].min() or not matrix[:, 4].sum()
            or not np.isfinite(times).all()):
        raise ValueError('missing paired decisions')
    ids = np.random.default_rng(cfg['seed']).integers(len(games), size=(cfg['bootstrap'], len(games)))
    samples = matrix[ids].sum(1).T
    gains = [(samples[3]-samples[i])/samples[0] for i in (1, 2)]
    intervals = [np.quantile(g, [.025, .975]).tolist() for g in gains]
    n, base, union, ranked, buys, old, new = matrix.sum(0)
    p95 = np.quantile(times, .95)
    return dict(n=int(n), production=base/n, union=union/n, ranked=ranked/n,
                gain_vs_production_ci95=intervals[0], gain_vs_union_ci95=intervals[1],
                buys=int(buys), base_buy_recall=old/buys, ranked_buy_recall=new/buys, p95_ms=p95,
                passed=bool(min(ci[0] for ci in intervals) > 0 and new >= old and p95 < cfg['max_p95_ms']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'greedy', 'fit', 'out'):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()), probe=RankProbe, summary=summarize, ranked=True)
