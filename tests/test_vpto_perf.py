"""Compare the offline offer input builder with the full clone-and-encode path."""

import pytest

from catan_ai import encoding as enc
from catan_ai.engine import Game, RESOURCES
from scripts.vpto_perf import offer_rows


@pytest.mark.parametrize('actor', range(4))
def test_offer_inputs(actor):
    np = pytest.importorskip('numpy')
    world = Game.new(list('abcd'), 42)
    for s, player in enumerate(world.players):
        for j, r in enumerate(RESOURCES):
            player.resources[r] = 2 + j + (0 if s == actor else (s + 1) / 7)
    before = [p.resources.copy() for p in world.players]
    a, b, c = RESOURCES[:3]
    offers = [(give, c, rec) for rec in reversed(range(4)) if rec != actor
              for give in ({a: 1}, {a: 2}, {a: 1, b: 1})]
    for candidates in ([], offers[:2], offers):
        ref = [enc.encode_world(world, actor)]
        ref.extend(enc.encode_world(world, s) for s in sorted({r for _, _, r in candidates}))
        for give, get, rec in candidates:
            child = world.clone()
            me, other = child.players[actor].resources, child.players[rec].resources
            for resource, count in give.items():
                me[resource] -= count
                other[resource] += count
            me[get] += 1
            other[get] -= 1
            ref.extend(enc.encode_world(child, s) for s in (actor, rec))
        got = offer_rows(world, actor, candidates)
        assert got.tobytes() == np.asarray(ref, np.float32).tobytes()
        assert before == [p.resources for p in world.players]
