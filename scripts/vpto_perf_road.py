"""Per-game memoization for an isolated serial offline worker only."""
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from threading import current_thread, main_thread
from unittest.mock import patch


@contextmanager
def road_cache():
    """Cache only the public graph arguments. Never retain a board, policy, or game."""
    from catan_ai import engine, encoding, turn_encoder, unified_planner

    if current_thread() is not main_thread():
        raise RuntimeError('requires an isolated serial worker')
    original = engine.longest_road
    targets = (engine._implementation, encoding, turn_encoder, unified_planner)
    if any(m.longest_road is not original for m in targets):
        raise RuntimeError('unexpected road dispatch')

    @lru_cache(maxsize=2048)
    def compute(edges, blocked):
        return original(set(edges), set(blocked))

    def lookup(edges, blocked):
        if len(edges) <= 1:
            return original(edges, blocked)
        return compute(frozenset(edges), frozenset(blocked))

    with ExitStack() as restore:
        restore.callback(compute.cache_clear)
        for owner in targets:
            restore.enter_context(patch.object(owner, 'longest_road', lookup))
        yield compute.cache_info


def cached_game(play, *args):
    """Time this entire call including cache setup and teardown in the caller."""
    with road_cache() as stats:
        result = play(*args)
        info = stats()
        if not info.hits:
            raise RuntimeError('inactive road cache')
        return result, info._asdict()
