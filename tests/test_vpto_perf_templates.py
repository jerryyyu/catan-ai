"""Compare every byte, including relative road/vertex slots and observer-only fields."""
import pytest

from catan_ai import encoding as enc
from catan_ai.engine import Game, RESOURCES
from scripts.vpto_perf import offer_rows
from scripts.vpto_perf_answer import answer_rows


@pytest.mark.parametrize('actor', range(4))
def test_template_bytes(actor):
    np = pytest.importorskip('numpy')
    from scripts.vpto_perf_templates import templates
    for seed in range(8):
        world = Game.new(list('abcd'), 19 + seed)
        for s, player in enumerate(world.players):
            player.settlements.add(seed * 4 + s)
            player.cities.add(40 + s)
            player.roads.update(world.board.edges[s * 3:s * 3 + 3])
            player.development = [(card, 0) for card in enc.CARDS[:s + 1]]
            for r, res in enumerate(RESOURCES):
                player.resources[res] = (s + r + 1) / 7
        seats = [actor, *(i for i in range(4) if i != actor)]
        actual = list(templates(world, actor, seats))
        for row, observer in zip(actual, seats, strict=True):
            assert row.tobytes() == np.asarray(enc.encode_world(world, observer), np.float64).tobytes()
            row[:] = -1
        a, b = RESOURCES[:2]
        candidates = [({a: 1}, b, i) for i in seats[1:]]
        ref = offer_rows(world, actor, candidates)
        assert ref.tobytes() == offer_rows(world, actor, candidates, rotate=True).tobytes()
        for other in seats[1:]:
            trade = dict(owner=other, give={a.value: 2}, receive={b.value: 1})
            expected = np.asarray(answer_rows(world, actor, trade), np.float64)
            got = np.asarray(answer_rows(world, actor, trade, rotate=True))
            assert expected.tobytes() == got.tobytes()


def test_rotated_v3_context_bytes():
    np = pytest.importorskip('numpy')
    from catan_ai.observation import Observation
    from scripts.encoding_v3 import V3Rows
    world = Game.new(list('abcd'), 37)
    world.players[1].development = [('knight', 0), ('monopoly', 0)]
    world.players[0].resources[RESOURCES[0]] = 0.35
    view = Observation.from_game(world, 1)
    offer = dict(owner=0, give={'brick': 1}, receive={'ore': 1})
    ref = answer_rows(world, 1, offer)
    actual = answer_rows(world, 1, offer, rotate=True)
    for observer, start in ((1, 0), (0, 2)):
        encode = V3Rows(view, observer)
        expected = encode(ref[start:start + 2])
        assert expected.dtype == np.float64
        assert expected.tobytes() == encode(actual[start:start + 2]).tobytes()
