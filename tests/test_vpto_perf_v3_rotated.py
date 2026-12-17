from concurrent.futures import ThreadPoolExecutor

import pytest

from catan_ai.engine import Game, RESOURCES
from catan_ai.observation import Observation
from scripts.encoding_v3 import V3Rows
from scripts import vpto_perf_v3 as v3
from scripts.vpto_perf_v3_rotated import rotated_offers


@pytest.mark.parametrize('actor', range(4))
def test_batches_and_restoration(actor):
    world = Game.new(list('abcd'), 37)
    a, b, c = RESOURCES[:3]
    for s, player in enumerate(world.players):
        player.resources.update({a: 3, b: 1 + s / 7, c: 2 + s / 3})
        player.development = [('knight', 0)] * s
        player.settlements.add(s + 1)
        player.roads.update(world.board.edges[2*s:2*s + 2])
    view = Observation.from_game(world, actor)
    recs = [(actor + i) % 4 for i in (3, 1, 3, 2, 1)]
    cands = [({a: 1, b: 1}, c, rec) for rec in recs]
    before = [p.resources.copy() for p in world.players]
    original = v3.offer_batches

    def extend(s, rows):
        return V3Rows(view, s)(rows)

    with rotated_offers(verify=True) as stats:
        with pytest.raises(RuntimeError), rotated_offers():
            pass
        for subset in ([], cands[:1], cands):
            rows = v3.offer_batches(world, actor, subset, extend)
            assert rows[0][0] == actor and len(rows[0][1]) == len(subset) + 1
        assert stats == {'calls': 3, 'candidates': 6, 'rows': 19}
    assert original is v3.offer_batches
    assert before == [p.resources for p in world.players]


def test_foreign_thread_refused_and_exception_restores():
    original = v3.offer_batches
    with pytest.raises(RuntimeError, match='concurrent'), rotated_offers(), ThreadPoolExecutor(1) as pool:
        pool.submit(v3.offer_batches, None, None, None, None).result()
    assert original is v3.offer_batches
