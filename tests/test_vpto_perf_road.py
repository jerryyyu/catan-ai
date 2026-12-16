import random

import pytest

from catan_ai import engine
from scripts.vpto_perf_road import road_cache


def test_road_cache_parity():
    rng = random.Random(173)
    graph = [(i, (i + 1) % 12) for i in range(12)] + [(i, i + 6) for i in range(6)]
    with road_cache() as stats:
        road = engine._implementation.longest_road
        for _ in range(300):
            edges = set(rng.sample(graph, rng.randrange(16)))
            blocked = set(rng.sample(range(12), rng.randrange(6)))
            expected = engine.longest_road(edges, blocked)
            assert road(edges, blocked) == expected
            assert road(edges.copy(), blocked.copy()) == expected
        assert stats().hits > 200


def test_mutations_and_scope():
    from catan_ai import encoding
    original = engine.longest_road
    with pytest.raises(LookupError):
        with road_cache() as stats:
            edges = {(0, 1), (1, 2)}
            blocked = set()
            assert encoding.longest_road(edges, blocked) == 2
            blocked.add(1)
            assert encoding.longest_road(edges, blocked) == 1
            edges.add((2, 3))
            assert encoding.longest_road(edges, blocked) == 2
            assert stats().misses == 3
            raise LookupError
    assert stats().currsize == 0
    assert engine._implementation.longest_road is encoding.longest_road is original
    with road_cache() as fresh:
        assert fresh().currsize == 0


def test_cache_requires_hits_and_rejects_nesting():
    from scripts.vpto_perf_road import cached_game
    with pytest.raises(RuntimeError, match='inactive'):
        cached_game(lambda: None)
    with road_cache(), pytest.raises(RuntimeError, match='dispatch'), road_cache():
        pytest.fail()

    def play():
        query = engine._implementation.longest_road
        return [query({(1, 2), (2, 3)}, set()) for _ in range(2)]

    answers, stats = cached_game(play)
    assert answers == [2, 2]
    assert stats['misses'] == stats['hits'] == 1
