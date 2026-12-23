from copy import copy
from itertools import islice
from pathlib import Path
import random
import shutil

import pytest

np = pytest.importorskip('numpy')

from catan_ai.engine import Resource as R  # noqa: E402
from scripts import vpto_perf_prod_sparse as sparse  # noqa: E402
from test_vpto_perf_prod_offers import Seat  # noqa: E402
from test_vpto_perf_v3 import _inject, _offers, _random_v3, checkpoint, t3, vh  # noqa: E402,F401


@pytest.fixture(autouse=True)
def compiler(monkeypatch):
    if not shutil.which('cc'):
        pytest.skip('offline probe requires cc')
    monkeypatch.delenv('CATAN_TILES_ACCEL', raising=False)


def test_ties_keep_first_key_and_first_eligible_recipient():
    a = {R.GRAIN: 1}
    b = {R.WOOL: 1}
    cands = [(a, R.ORE, 1), (b, R.ORE, 1), (a, R.ORE, 2), (a, R.ORE, 3)]
    out = sparse._winners(cands, [0., .2, .2, .2], [None, .1, .2, .1])
    assert [offer['recipient'] for gain, offer in out] == [2, 1]
    assert not sparse._winners(cands, [-1, 0, .1, .1], [None, None, .2, .2])


@pytest.mark.parametrize('pinned', [False, True])
def test_rank_and_privacy(pinned):
    if pinned and not Path('checkpoints/value-t16v3.npz').exists():
        pytest.skip('requires local checkpoint')
    model = t3.TilesValueNetV3('checkpoints/value-t16v3', dtype='float64') if pinned else _random_v3(7, 'float64')
    stock, fast, timed = [Seat(t3.V3ServingNet(model)) for _ in range(3)]
    sparse.install_sparse(fast)
    sparse.install_sparse(timed, verify=False)
    rng = random.Random(10)
    seen = 0
    for _, seat, view, _, _, _ in islice(_offers([51], 160, 3), 12):
        stock.net.bind(view)
        expected = vh.to_ranked(stock, view, seat)
        for bot in (fast, timed):
            for obs in (view, _inject(view, seat, rng)):
                bot.net.bind(obs)
                root = bot.net.rows
                assert bot.ranked_offers(obs, seat) == expected
                assert bot.net.rows is root
        seen += 1
    assert seen == 12
    assert fast.vh_stats['offer_calls'] == len(timed.vh_stats['ms']) == seen * 2
    assert 'ranked_offers' not in vars(stock)
    with pytest.raises(ValueError):
        fast.ranked_offers(view, seat)
    fast.net.bind(view)
    fast.net.inner = copy(model)
    with pytest.raises(ValueError):
        fast.ranked_offers(view, seat)


def test_selected_rows_exact(monkeypatch):
    net = _random_v3(3, 'float64')
    model = sparse.normalized_value(net, verify=False)
    rows = np.random.default_rng(15).normal(size=(17, len(net.mean)))
    expected = net.logits(rows)
    for ids in ([0, 8], [0, 2, 3, 6, 16], list(range(17))):
        actual = sparse._recipient(model, rows, ids, None)
        np.testing.assert_allclose(actual, expected[ids], atol=1e-12, rtol=1e-12)
        if actual.tobytes() == expected[ids].tobytes():
            assert sparse._recipient(model, rows, ids, net).tobytes() == actual.tobytes()
        else:
            with pytest.raises(ArithmeticError, match='recipient'):
                sparse._recipient(model, rows, ids, net)
    corrupted = expected.copy()
    corrupted.view(np.uint64)[8] ^= np.uint64(1)
    monkeypatch.setattr(sparse, '_selected', lambda model, rows, ids: corrupted[ids])
    with pytest.raises(ArithmeticError, match='recipient'):
        sparse._recipient(model, rows, [0, 8], net)


def test_refuse_wrong_precision_or_duplicate():
    with pytest.raises(ValueError):
        sparse.install_sparse(Seat(t3.V3ServingNet(_random_v3(7, 'float32'))))
    bot = Seat(t3.V3ServingNet(_random_v3(7, 'float64')))
    sparse.install_sparse(bot)
    with pytest.raises(ValueError):
        sparse.install_sparse(bot)
