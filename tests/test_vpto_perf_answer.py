from contextlib import contextmanager
from types import SimpleNamespace
import struct

import pytest

from catan_ai.engine import Game, Resource
from catan_ai.encoding import encode_world
from scripts import trade_answers_r15 as ta, vpto_perf_answer as fast


def packed(rows):
    return [struct.pack('1324d', *row) for row in rows]


@pytest.mark.parametrize('seat,owner', [(s, o) for s in range(4) for o in range(4) if s != o])
@pytest.mark.parametrize('estimate', [0.125, 2, 18.999999999999996])
def test_trade_rows(seat, owner, estimate):
    world = Game.new(list('abcd'), 19)
    world.players[seat].resources[Resource.ORE] = 2
    world.players[owner].resources[Resource.BRICK] = estimate
    world.players[owner].resources[Resource.WOOL] = 0.35
    world.players[(owner + 1) % 4].resources[Resource.BRICK] = 1
    offer = dict(owner=owner, give={'brick': 2, 'wool': 1}, receive={'ore': 2})
    after = ta.accept_world(world, seat, offer)
    expected = [encode_world(g, s) for s in (seat, owner) for g in (world, after)]
    assert packed(fast.answer_rows(world, seat, offer)) == packed(expected)
    assert world.players[owner].resources[Resource.BRICK] == estimate


@pytest.mark.parametrize('v3', [True, False])
@pytest.mark.parametrize('rotate_rows', [False, True])
def test_batches_and_restoration(v3, rotate_rows):
    world = Game.new(list('abcd'), 3)
    world.players[1].resources[Resource.ORE] = 2
    view = SimpleNamespace(trade_offer=dict(owner=0, give={'brick': 1}, receive={'ore': 2}))
    calls = []
    active = [1]

    @contextmanager
    def rotate(seat):
        active.append(seat)
        try:
            yield
        finally:
            active.pop()

    def logits(rows):
        calls.append((active[-1], packed(rows)))
        return [sum(row) / 100 for row in rows]

    planner = SimpleNamespace(offline_rotate_trades=rotate_rows, _world=lambda v: world, _logits=logits,
                              net=SimpleNamespace(seat_rows=rotate) if v3 else None)
    original = ta.value_answer
    expected = original(planner, view, 1)
    batches = calls.copy()
    calls.clear()
    with pytest.raises(RuntimeError, match='already active'), fast.fast_answers():
        assert ta.value_answer(planner, view, 1) == expected
        assert calls == batches and active == [1]
        with fast.fast_answers():
            pass
    assert ta.value_answer is original
