"""Disposable local profiling of the #305 polished matchup on its original smoke boards."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

from catan_ai.tiles_value import use_tiles_dtype
from scripts import joint_polished as screen, joint_rank
from scripts.artifact_guard import publish, refuse_existing
from scripts.joint_lazy import LazyPicker
from scripts.joint_native_critic import critic
from tools.openhex.arena import play_game, source_revision
from tools.openhex.client import reference
from tools.openhex.fast_state_copy import fast_engine_type

MODES = ('standard', 'lazy-typed', 'lazy-typed-f32')


def measure(name, rotation, mode):
    if mode not in MODES:
        raise ValueError('unknown mode')
    cfg = screen.template(name)
    match = cfg['matchups'][0]
    dtype = 'float32' if mode == MODES[-1] else 'float64'
    with ExitStack() as stack:
        stack.enter_context(use_tiles_dtype(dtype))
        if mode != 'standard':
            stack.enter_context(patch.object(joint_rank, 'RankedPlanner', LazyPicker))
            stack.enter_context(patch.object(reference(), 'OpenHexEngine', fast_engine_type()))
        cls = joint_rank.RankedPlanner
        init = cls.__init__
        bots = []

        def check(self, *args):
            init(self, *args)
            for net in (self.net, self.setup_net):
                if net.dtype_name != dtype or (net._native_engine is not None) != (dtype == 'float32'):
                    raise ValueError('unexpected value backend')
            bots.append(self)

        stack.enter_context(patch.object(cls, '__init__', check))
        start = time.perf_counter()
        row, _ = play_game(cfg['smoke_seed'], rotation, [match['candidate'], *match['opponents']], cfg['max_actions'])
        elapsed = time.perf_counter()-start
        screen.joint_u158.validate(row, 'production')
        plans = [e['polished_plans'] for e in row['diagnostics'][rotation] if 'polished_plans' in e]
        if len(bots) != 4 or not any(n > 1 for n in plans) or (mode != 'standard' and not bots[rotation].calls):
            raise ValueError('missing planner, lazy encoding or polished scoring')
        trace = {k: row[k] for k in ('seed', 'rotation', 'winner_position', 'vp', 'actions', 'action_trace_sha256')}
        times = [e['candidate_ms'] for e in row['diagnostics'][rotation] if 'candidate_ms' in e]
        print(name, rotation, mode, elapsed, len(plans), trace['action_trace_sha256'][:10], flush=True)
        return dict(seconds=elapsed, plans=plans, trace=trace, candidate_ms=times)


def run(out):
    refuse_existing(out)
    rev = source_revision()
    if rev['dirty'] or screen.joint_u158.BACKEND != 'cython':
        raise ValueError('requires clean Cython')
    critic()
    names = ('158-production', '500-production')
    for mode in MODES:
        measure(names[0], 0, mode)
    pairs = []
    for i in range(8):
        order = MODES[i % 3:] + MODES[:i % 3]
        runs = {m: measure(names[i % 2], i//2, m) for m in order}
        pairs.append(runs)
    if rev != source_revision():
        raise ValueError('producer moved')
    stats = {}
    for mode in MODES:
        same = [all(r[mode][k] == r['standard'][k] for k in ('trace', 'plans')) for r in pairs]
        stats[mode] = dict(matches=sum(same), passed=all(same),
                           seconds=sum(r[mode]['seconds'] for r in pairs))
    print(stats)
    publish(out, lambda p: p.write_text(json.dumps(dict(source=rev, stats=stats, pairs=pairs), allow_nan=False)))


if __name__ == '__main__':
    run(Path(sys.argv[1]))
