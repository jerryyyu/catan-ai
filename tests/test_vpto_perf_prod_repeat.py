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
