"""Does the search's menu lack moves the joint policy wants? Self-play of the joint search seat, nothing changed.

At every ranked own-turn pick, compare the policy's ranking of all legal first moves with the first moves of the plans
the search scored, by move kind: how much policy probability has no scored plan, how often the policy's best move has
none, and how often the pick is a plan only the policy proposed. Offers are counted apart: the search makes them after
the plan, by its own ranking. This decides whether wider proposals are worth building (loop v2); it measures no strength.

    python scripts/cython_run.py -- env CATAN_TILES_ACCEL=1 python scripts/joint_pv_menu_probe.py \\
        --stem checkpoints/joint-loop1 --seeds 28000100 40 --out runs/menu-probe.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import multiprocessing
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import joint_pv as jp  # noqa: E402


def compare(view, seat, logp, starts, picked):
    """One pick: ``logp`` {action index: log probability} over every legal option, ``starts`` the scored plans' first
    move indices, ``picked`` the pick's."""
    plain = {i: p for i, p in logp.items() if not jp.OFFER <= i < jp.N_GLOBAL}
    best = max(plain, key=plain.get)
    total = sum(map(math.exp, plain.values()))
    missing = {i: math.exp(p) / total for i, p in plain.items() if i not in starts}
    return {'kind': kind(best), 'best_missing': best not in starts, 'missing_mass': sum(missing.values()),
            'missing_kinds': sorted({kind(i) for i, p in missing.items() if p >= .05}),
            'best_picked': best == picked, 'offer_mass': 1 - total}


def kind(i):
    for lo, name in ((jp.ROAD, 'road'), (jp.CITY, 'city'), (jp.SETTLE, 'settlement'), (jp.ROBBER, 'robber'),
                     (jp.STEAL, 'steal'), (jp.OFFER, 'offer'), (jp.ACCEPT, 'answer'), (jp.DISCARD, 'discard'),
                     (jp.BANK, 'bank'), (jp.MONO, 'card'), (jp.KNIGHT, 'card'), (jp.BUY, 'buy'), (jp.END, 'end')):
        if i >= lo:
            return name
    return 'roll'


def probe(base):
    """``base`` (the joint search planner's class) recording ``compare`` rows; every decision is unchanged."""

    class Probe(base):
        rows = None

        def _score_sequences(self, view, seat, seqs, base_world=None):
            out = super()._score_sequences(view, seat, seqs, base_world)
            if self.rows is not None and self.context is not None:
                self._starts = {jp.action_index(s[0] if s else {'type': 'end_turn'}, seat) for s, _, _ in out}
            return out

        def _pick(self, view, seat, fixed=True):
            self._starts = None
            pick = super()._pick(view, seat, fixed)
            if self._starts and pick is not None and view.phase == 'actions':
                opts = jp.options(view, seat)
                p = jp.logits(self.joint_net, [jp.input_row(view, self._world(view))])[0][0]
                logp = dict(zip(opts, jp.log_softmax([float(p[i]) for i in opts])))
                self.rows.append(compare(view, seat, logp, self._starts,
                                         jp.action_index(pick[0] if pick else {'type': 'end_turn'}, seat)))
            return pick

    return Probe


def play(job):
    from joint_pv_seats import make_search_planner
    from scripts.vpto_trade_rules import rebind_choose
    from tools.openhex.client import LocalTable
    from tools.openhex.decide_counted import R14_POLICY, policy_seat
    stem, seed = job
    table, bots = LocalTable(seed), []
    for k, c in enumerate(table.colors):
        bot = make_search_planner(stem, random.Random(seed * 4 + k), 'float32')
        bot.__class__ = probe(type(bot))
        bot.rows = []
        rebind_choose(bot)
        bots.append(bot)
        table.seats[c] = policy_seat(R14_POLICY, client=table.client(c), color=c, seed=seed, factory=lambda _s, b=bot: b)
    table.play()
    return [r for b in bots for r in b.rows], [b.joint_stats for b in bots]


def summarize(rows, stats):
    n = len(rows)
    kinds = {}
    for r in rows:
        k = kinds.setdefault(r['kind'], [0, 0])
        k[0] += 1
        k[1] += r['best_missing']
    missing = {}
    for r in rows:
        for k in r['missing_kinds']:
            missing[k] = missing.get(k, 0) + 1
    return {'picks': n, 'best_missing': sum(r['best_missing'] for r in rows) / n,
            'missing_mass': sum(r['missing_mass'] for r in rows) / n,
            'best_picked': sum(r['best_picked'] for r in rows) / n,
            'by_best_kind': {k: {'n': a, 'missing': b} for k, (a, b) in sorted(kinds.items())},
            'picks_with_a_missing_move_at_5pct': missing,
            'policy_only_plans_picked': sum(s['picked_proposed'] for s in stats) / max(sum(s['picks'] for s in stats), 1)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stem', required=True)
    ap.add_argument('--seeds', type=int, nargs=2, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args(argv)
    first, count = args.seeds
    rows, stats = [], []
    with concurrent.futures.ProcessPoolExecutor(args.workers, multiprocessing.get_context('spawn')) as pool:
        for r, s in pool.map(play, [(args.stem, seed) for seed in range(first, first + count)]):
            rows += r
            stats += s
    out = {'stem': args.stem, 'npz_sha256': jp.artifact_sha256(args.stem), 'seeds': args.seeds, **summarize(rows, stats)}
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
