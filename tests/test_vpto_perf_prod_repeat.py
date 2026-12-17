import pytest

np = pytest.importorskip('numpy')

from scripts.value_swap_seat import _v3  # noqa: E402
from scripts.vpto_perf_prod_repeat import memoized_value  # noqa: E402
from test_tiles_accel_v3 import _v3_net  # noqa: E402


@pytest.fixture
def model():
    w, mean, sd, rows = _v3_net()
    return _v3().TilesValueNetV3.from_arrays(w, mean, sd), rows


def test_disjoint_seats_and_mutable_results(model):
    net, rows = model
    first, second = memoized_value(net), memoized_value(net)
    ref = net.logits(rows).tobytes()
    first.logits(rows)[:] = 0
    assert first.logits(rows.copy()).tobytes() == ref
    first.logits(rows)[:] = 1
    assert first.logits(rows).tobytes() == ref
    assert first.logits.hits == 3 and first.logits.saved_rows == 192
    assert not second.logits.entries and 'logits' not in vars(net)
    assert second.logits(rows).tobytes() == ref and not second.logits.hits
    with pytest.raises(ValueError):
        memoized_value(first)


def test_context_and_batch_order_matter(model):
    net, rows = model
    score = memoized_value(net).logits
    x = rows[:2].copy()
    score(x)
    x[0, -1] += 1  # same v2 prefix with changed v3 context
    for batch in (x, x[::-1].copy(), x[:1], rows[::2], x.tolist(), np.tile(rows, (3, 1))):
        assert score(batch).tobytes() == net.logits(batch).tobytes()
    assert not score.hits and len(score.entries) == 4
    for i in range(10):
        score(rows[i:i + 1])
    assert len(score.entries) == 8
    score(x)
    assert not score.hits


def test_hidden_redeal_preserves_cached_inputs(model):
    from catan_ai.encoding import encode_world
    from catan_ai.engine import Game, Resource
    from catan_ai.observation import Observation
    from catan_ai.tactical import public_projection

    net, _ = model
    served = _v3().V3ServingNet(memoized_value(net))
    game = Game.new(list('abcd'), 11)
    actor = game.current
    other = (actor + 1) % 4
    game.players[other].resources[Resource.BRICK] = 1
    game.players[other].development = [(game.deck.pop(), 0)]
    clone = game.clone(copy_events=True)
    clone.players[other].resources[Resource.BRICK] = 0
    clone.players[other].resources[Resource.ORE] = 1
    card, _ = clone.players[other].development[0]
    j = next(i for i, c in enumerate(clone.deck) if c != card)
    clone.players[other].development = [(clone.deck[j], 0)]
    clone.deck[j] = card

    def score(state):
        view = Observation.from_game(state, actor)
        served.bind(view)
        return served.logits([encode_world(public_projection(view), actor)]).tobytes()

    assert score(game) == score(clone)
    assert served.inner.logits.hits == 1
