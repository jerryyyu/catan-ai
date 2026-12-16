"""Matched offline throughput. One board per worker, four sequential rotations."""
from contextlib import nullcontext
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

from scripts import vpto_perf_single

from scripts import vpto_perf_native_screen as n
from scripts.vpto_perf_prod_board import local_board
from scripts.vpto_perf_setup_decision import Decisions
from scripts.vpto_perf_road import cached_game
from tools.openhex import fast_encode, u158_accel

ORDER = ('stock', 'fast', 'geometry', 'geometry', 'fast', 'stock')


SINGLE = ('stock', 'geometry', 'single', 'single', 'geometry', 'stock')


def run_board(out, prior, index, barrier, order=ORDER):
    try:
        meta, games, source = n.preflight(prior)
        bindings = meta['bindings']
        with (out / f'{index}.jsonl').open('x') as log:
            print(json.dumps(dict(meta, pid=os.getpid(), pool=8, board=index)), file=log, flush=True)
            for phase, arm in enumerate(order):
                fast = arm != 'stock'
                barrier.wait(timeout=300)
                start, cpu = time.monotonic_ns(), time.process_time_ns()
                items = []
                cache, decisions = n.RotationCache(21500000 + index), Decisions()
                for r in range(4):
                    i = index * 4 + r
                    seed, rotation, first = n.screen_slot(i)
                    if rotation != r or seed != 21500000 + index:
                        raise ValueError('slot')
                    cfg = dict(smoke={'seed': seed}, seats={'ours': n.spec('vpto', fast)},
                               seat_options={'vp': n.spec('vp', fast)}, max_actions=source['max_actions'])
                    builds = []
                    original = n.planner

                    def counted(role, seed, builds=builds, original=original):
                        builds.append(role)
                        return original(role, seed)

                    if arm == 'single':
                        cfg['seats']['ours'] = vpto_perf_single.spec('vpto')
                        cfg['seat_options']['vp'] = vpto_perf_single.spec('vp')
                    calls = n.Counter()
                    token = n._calls.set(calls)
                    before = cache.hits, cache.rows
                    try:
                        with (cache.active(seed) if fast else nullcontext()), n.stack.observe_game() as reports, (
                                decisions.active(r) if fast else nullcontext()), (
                                local_board() if arm in ('geometry', 'single') else nullcontext()) as board, (
                                patch.object(n, 'planner', counted) if fast and order == SINGLE else nullcontext()):
                            if fast:
                                item, counts = cached_game(n.bench.screen, cfg, rotation, False)
                                item['road_cache'] = counts
                            else:
                                item = n.bench.screen(cfg, rotation, False)
                        if fast:
                            item['reuse'] = [cache.hits - before[0], cache.rows - before[1]]
                            item['setup_hits'] = decisions.index if r else 0
                        if builds:
                            item['builds'] = builds
                        if board is not None:
                            item['geometry'] = [board.hits, board.misses]
                            if not board.hits or board.misses != 1:
                                raise ValueError('geometry scope')
                        item.update(observed=[reports], calls=calls)
                        items.append(item)
                    finally:
                        n._calls.reset(token)
                stop, used = time.monotonic_ns(), time.process_time_ns() - cpu
                for r, item in enumerate(items):
                    i = index * 4 + r
                    for k in ('game', 'replay'):
                        if any(item[k] != games[i][t][k] for t in ('base', 'fast')):
                            raise ValueError(f'replay divergence {arm} {i}')
                    n.check_seats(item, fast, bindings, reuse=fast)
                    if fast:
                        n.check(dict(base=games[i]['base'], fast=item, order=games[i]['order']),
                                i, games[i], bindings, reuse_actions=True)
                print(json.dumps(dict(phase=phase, arm=arm, start=start, stop=stop, cpu=used, items=items)),
                      file=log, flush=True)
            if u158_accel.verify_build() != meta['u158'] or fast_encode.verify_build() != meta['native_setup']:
                raise ValueError('binary drift')
            print(json.dumps(dict(done=True)), file=log)
    except BaseException:
        barrier.abort()
        raise


if __name__ == '__main__':
    order = SINGLE if sys.argv[1:2] == ['--single-build'] else ORDER
    out, prior = map(Path, sys.argv[2:] if order == SINGLE else sys.argv[1:])
    out.mkdir()
    ctx = mp.get_context('spawn')
    barrier = ctx.Barrier(8)
    workers = [ctx.Process(target=run_board, args=(out, prior, i, barrier, order)) for i in range(8)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    if any(w.exitcode for w in workers):
        raise SystemExit('worker failed')
