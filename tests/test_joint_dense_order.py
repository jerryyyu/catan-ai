from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts import joint_dense_order as order  # noqa: E402
from test_joint_dense import Archive, game  # noqa: E402

d = order.d


def packed(row):
    return tuple((x.shape, x.dtype.str, x.tobytes()) for x in row)


@pytest.mark.parametrize('steps', [1, 4, 7, 12, 13])
def test_same_prefix_and_reproducible_shuffle(steps, monkeypatch):
    monkeypatch.setitem(d.CONFIG, 'batch', 4)
    monkeypatch.setitem(d.CONFIG, 'games_per_block', 2)
    entries = [('t13-0', i) for i in range(11)]
    archives = {'t13-0': Archive({str(i): game(i) for _, i in entries})}
    original = d.stream(entries, archives, defaultdict(Counter))
    expected = [packed(row) for batch in islice(original, steps) for row, _ in batch]

    def collect(arm):
        audit = {}
        result = list(order.batches(entries, archives, arm, audit, steps=steps, window=4))
        assert [len(b) for b in result] == [4]*steps
        assert audit['rows'] == steps*4
        return [packed(row) for batch in result for row in batch], audit

    control, a = collect('control')
    assert control == expected
    assert collect('light') == (control, a)
    assert collect('placement') == (control, a)
    mixed, b = collect('shuffle')
    assert collect('shuffle') == (mixed, b)
    assert Counter(mixed) == Counter(control)
    assert a['order_sha256'] == a['prefix_sha256'] == b['prefix_sha256']
    if steps > 1:
        assert a['order_sha256'] != b['order_sha256']
    with pytest.raises(ValueError, match='not enough'):
        list(order.batches(entries, archives, 'control', {}, steps=14, window=4))


def test_lossless_nodes_and_masked_menus():
    data = d.unpack(game(4))
    data['graph'][1:, 5, 3] = -0.
    data['graph'][2:4, 1, 0] = 7
    # Include simultaneous updates and a reversion to a previous value.
    data['graph'][2, 3, 1] = 1.
    rows = [packed(r) for r, _ in d.positions(data.copy(), Counter(), False)]
    compact = order.Game(data)
    assert [packed(compact.row(i)) for i in range(len(rows))] == rows
    assert compact.nodes.nbytes + compact.index.nbytes < sum(len(row[0][2]) for row in rows)


def test_weight_isolation():
    base = d.CONFIG['weights'].copy()
    assert order.weights('control') == order.weights('shuffle') == base
    assert order.weights('light') == dict(base, value=.1, placement_value=.05)
    assert order.weights('placement') == dict(base, placement_value=.05)
    assert d.CONFIG['weights'] == base
    with pytest.raises(ValueError):
        order.weights('other')
