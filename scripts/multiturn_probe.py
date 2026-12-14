"""Offline decision-change rate and latency of the two-turn lookahead (``planner_hybrid_158k_d12_l2``) vs Release 14.

Seeded native games: the lookahead seat sits in seat ``seed % 4`` and three Release 14 seats fill the rest. Every
decision of the lookahead seat is timed (wall clock around ``choose``). At each decision where the lookahead runs,
its record (``lookahead_probe``) gives Release 14's pick on that exact view and state and the lookahead's pick, so
the change rate is measured on the same decisions, not on separate games. Not a strength measurement.

    uv run --group native --with numpy --with torch==2.15.0 python scripts/cython_run.py -- uv run --group native \\
        --with numpy --with torch==2.15.0 python scripts/multiturn_probe.py --seeds 16710100 24 --workers 4 \\
        --out runs/multiturn-probe-v1.json
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from catan_ai.engine import BACKEND, Game  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402

CANDIDATE, CONTROL = 'planner_hybrid_158k_d12_l2', 'planner_hybrid_158k_d12'


def run_game(seed):
    from catan_ai.bots import make_policy
    me = seed % 4
    bots = [make_policy(CANDIDATE if s == me else CONTROL, seed * 17 + s) for s in range(4)]
    bots[me].lookahead_probe = probe = []
    game = Game.new([f'p{i}' for i in range(4)], seed)
    times, kinds = [], {}
    while game.winner is None and game.turn < 1000:
        s = game.current
        view = Observation.for_policy(game, s, bots[s])
        start = time.perf_counter()
        action = bots[s].choose(view, s)
        if s == me:
            times.append(1000 * (time.perf_counter() - start))
            kinds[view.phase] = kinds.get(view.phase, 0) + 1
        game.apply(s, action)
    changes = [{'turn': r['turn'], 'release': r['release'], 'pick': r['pick']}
               for r in probe if r['pick'] != r['release']]
    return {'seed': seed, 'seat': me, 'winner': game.winner, 'turns': game.turn, 'ms': times, 'phases': kinds,
            'lookahead_decisions': len(probe), 'changed': len(changes), 'changes': changes,
            'stats': bots[me].lookahead_stats}


def first(seq):
    return seq[0]['type'] if seq else 'end_turn'


def quantile(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', nargs=2, type=int, required=True, metavar=('START', 'COUNT'))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f'{args.out} exists')
    start = time.time()
    with Pool(args.workers) as pool:
        games = pool.map(run_game, range(args.seeds[0], args.seeds[0] + args.seeds[1]), chunksize=1)
    ms = [t for g in games for t in g['ms']]
    actions = sum(g['phases'].get('actions', 0) for g in games)
    looked, changed = sum(g['lookahead_decisions'] for g in games), sum(g['changed'] for g in games)
    kinds = {}
    for g in games:
        for c in g['changes']:
            key = f"{first(c['release'])} -> {first(c['pick'])}"
            kinds[key] = kinds.get(key, 0) + 1
    summary = {'games': len(games), 'decisions': len(ms), 'actions_phase_decisions': actions,
               'lookahead_decisions': looked, 'changed': changed,
               'change_rate_of_all_decisions': changed / len(ms), 'change_rate_of_actions_phase': changed / actions,
               'change_rate_of_lookahead_decisions': changed / looked if looked else None,
               'changes_by_kind': dict(sorted(kinds.items(), key=lambda kv: -kv[1])),
               'ms_p50': quantile(ms, .5), 'ms_p95': quantile(ms, .95), 'ms_p99': quantile(ms, .99), 'ms_max': max(ms),
               'candidate_wins': sum(g['winner'] == g['seat'] for g in games),
               'truncated': sum(g['winner'] is None for g in games)}
    from catan_ai.experiments import source_files
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    report = {'config': {**vars(args), 'out': str(args.out), 'candidate': CANDIDATE, 'control': CONTROL},
              'backend': BACKEND, 'revision': revision, 'source': source_files(), 'elapsed_s': time.time() - start,
              'summary': summary, 'games': games}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
