"""Paired local CPU timing on the three pinned offline action fixtures.

Run with PYTHONPATH=src:. python tests/bench_gs_attention.py from the project root.
No screen results or data generated. One worker at a time, warmed before timing.
"""
import os
import resource
import time

from test_openhex_gs_speed import PINNED, test_goodsettler_actions_match_pre_optimization_log
from tools.openhex.goodsettler import runtime


def children_cpu():
    stats = resource.getrusage(resource.RUSAGE_CHILDREN)
    return stats.ru_utime + stats.ru_stime


def measure(enabled):
    os.environ['GOODSETTLER_TRACE'] = '1'
    os.environ['GOODSETTLER_BOARD_ATTENTION'] = str(int(enabled))
    start = children_cpu()
    worker = runtime(os.getpid())
    try:
        identity = worker.identity
        assert identity['traced'] and identity['board_attention'] == enabled and identity['threads'] == 1
        print(identity, flush=True)
        t = time.perf_counter()
        for seed in sorted(PINNED):
            test_goodsettler_actions_match_pre_optimization_log(seed)
        elapsed = time.perf_counter() - t
    finally:
        worker.close()
        runtime.cache_clear()
    print('attention', enabled, 'warmed wall', elapsed, 'worker CPU incl startup', children_cpu() - start, flush=True)


if __name__ == '__main__':
    for enabled in (False, True, True, False):
        measure(enabled)
