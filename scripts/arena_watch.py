"""``tools.openhex.arena.run_games`` with a progress line and a stall alarm; ``scripts/openhex_arena.py`` plays with it.

It is a file of its own because the served hybrid bot pins the bytes of ``tools/openhex/arena.py``.
Games, workers, seeds and the order of results are the same. It prints how many games are finished, never a result.
"""
import concurrent.futures
import multiprocessing
import os
import sys
import threading

from scripts._worker_env import single_thread_blas
from tools.openhex import arena

PROGRESS_SECONDS = 60
STALL_TICKS = 10   # progress lines, so 10 minutes; the longest of 61,232 recorded games took 53 s (2026-12-23)


class ArenaStalled(RuntimeError):
    pass


def _watch(futures, tasks, workers):
    """Return when every game is finished or one has failed. One game that runs for ``STALL_TICKS`` lines is a stall.

    Counting lines and not the clock keeps a paused or sleeping run from looking stalled.
    """
    finished, over, lock, ticks = [0], threading.Event(), threading.Lock(), {}

    def count(future):
        with lock:   # early games are counted in this thread, later ones in the pool's
            finished[0] += 1
            if finished[0] == len(futures) or future.exception():
                over.set()
    for future in futures:
        future.add_done_callback(count)
    while futures and not over.wait(PROGRESS_SECONDS):
        # Games start in order. The pool also calls one queued game "running": it is the last, so it is cut off.
        running = [i for i, future in enumerate(futures) if future.running()][:workers]
        ticks = {i: ticks.get(i, 0) + 1 for i in running}
        print(f'arena: {finished[0]} of {len(futures)} games finished', file=sys.stderr, flush=True)
        stuck = [i for i in running if ticks[i] >= STALL_TICKS]
        if stuck:
            raise ArenaStalled(f'ARENA STALLED: {len(stuck)} of {len(running)} running games did not finish in '
                               f'{STALL_TICKS * PROGRESS_SECONDS / 60:g} minutes; seed/rotation '
                               + ', '.join('{}/{}'.format(*tasks[i][:2]) for i in stuck))


def run_games(tasks, workers):
    """As ``arena.run_games``. A failed or stalled run stops its own workers: a stuck game never lets the pool close."""
    if workers < 1:
        raise ValueError('workers must be >= 1')
    previous = os.environ.get('PYTHONHASHSEED')
    os.environ['PYTHONHASHSEED'] = '0'  # read by each spawned interpreter at start-up
    try:
        context = multiprocessing.get_context('spawn')
        with single_thread_blas(workers), \
                concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            try:
                futures = [pool.submit(arena._task, task) for task in tasks]
                _watch(futures, tasks, workers)
                for future in futures:   # a failed game raises here, before an unfinished one is waited for
                    if future.done():
                        future.result()
                return [future.result() for future in futures]
            except BaseException:
                # Only this pool's workers. ``kill_workers`` is new in Python 3.14; the project supports 3.11.
                for worker in list((pool._processes or {}).values()):
                    worker.kill()   # the pool sees it, fails what is left and closes
                raise
    finally:
        if previous is None:
            os.environ.pop('PYTHONHASHSEED', None)
        else:
            os.environ['PYTHONHASHSEED'] = previous
