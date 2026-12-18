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
@pytest.mark.parametrize('defer,full', [(False, False), (True, False), (False, True)])
def test_rank_and_privacy(pinned, defer, full):
    if pinned and not Path('checkpoints/value-t16v3.npz').exists():
        pytest.skip('requires local checkpoint')
    model = t3.TilesValueNetV3('checkpoints/value-t16v3', dtype='float64') if pinned else _random_v3(7, 'float64')
    stock, fast, timed = [Seat(t3.V3ServingNet(model)) for _ in range(3)]
    sparse.install_sparse(fast, defer=defer, cache_rankings=full)
    sparse.install_sparse(timed, verify=False, defer=defer, cache_rankings=full)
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


def test_exact_selection_lru_and_private_results(monkeypatch):
    calls = []

    def compute(model, rows, ids):
        calls.append(model)
        return np.array(ids, dtype=np.float64)

    monkeypatch.setattr(sparse, '_selected', compute)
    memo = sparse._MenuMemo('first')
    rows = np.zeros((3, 1797))
    for _ in range(3):
        result = memo(rows.copy(), [0, 2])
        assert result.tolist() == [0, 2]
        result[:] = -1
    assert calls == ['first']
    assert memo(rows, [0, 1]).tolist() == [0, 1]
    rows[1, -1] = -0.0  # unselected row still belongs to full input
    memo(rows, [0, 2])
    sparse._MenuMemo('second')(rows, [0, 2])
    assert calls == ['first'] * 3 + ['second']
    for i in range(5):
        memo(rows + i + 1, [0, 2])
    assert len(memo.entries) == 8
    first = np.zeros_like(rows)
    memo(first, [0, 2])  # touch oldest, evict the different selection instead
    memo(rows + 8, [0, 2])
    memo(first, [0, 2])
    assert len(calls) == 10 and len(memo.entries) == 8
    memo(first, [0, 1])
    assert len(calls) == 11
    for _ in range(2):
        memo(np.zeros((129, 1797)), [0, 1])
    assert len(calls) == 13 and len(memo.entries) == 8


@pytest.mark.parametrize('verify', [True, False])
@pytest.mark.parametrize('defer,full', [(False, False), (True, False), (False, True)])
def test_repeated_ranking_restores_offers_and_context(verify, monkeypatch, defer, full):
    inner = _random_v3(7, 'float64')
    bot = Seat(t3.V3ServingNet(inner))
    calls = []
    selected = sparse._selected

    def count(model, rows, ids):
        calls.append(len(rows))
        return selected(model, rows, ids)

    monkeypatch.setattr(sparse, '_selected', count)
    sparse.install_sparse(bot, verify=verify, cache=True, defer=defer, cache_rankings=full)
    _, seat, view, *_ = next(_offers([51], 160, 3))
    bot.net.bind(view)
    root = bot.net.rows
    expected = vh.to_ranked(bot, view, seat)
    result = bot.ranked_offers(view, seat)
    assert result == expected and calls
    calls.clear()
    result.append(('mutable', {}))
    assert bot.ranked_offers(view, seat) == expected
    assert not calls and bot.net.rows is root
    assert bot.vh_stats['offer_calls'] == len(bot.vh_stats['ms']) == 2


@pytest.mark.parametrize('one_wins', [False, True])
def test_defer_preserves_full_surviving_batch_and_strict_margin(monkeypatch, one_wins):
    bot = Seat(t3.V3ServingNet(_random_v3(7, 'float64')))
    for _, seat, view, *_ in _offers([51], 160, 3):
        bot.net.bind(view)
        cands = sparse.candidates(bot, bot._world(view), seat)
        recipients = [c[2] for c in cands]
        if len(set(recipients)) > 1 and recipients.count(recipients[-1]) > 1:
            break
    else:
        pytest.fail('missing multi-recipient fixture')
    original = sparse.offer_batches
    batches = {}

    def record(*args, **kwargs):
        result = original(*args, **kwargs)
        for s, rows in result:
            assert s not in batches
            batches[s] = rows.tobytes()
        return result

    def score(rows, ids):
        values = np.zeros(len(ids))
        if one_wins and len(batches[seat]) == rows.nbytes:
            values[-1] = 1.
        return values

    monkeypatch.setattr(sparse, 'offer_batches', record)
    root = bot.net.rows
    expected = sparse._score(bot, view, seat, None, False, score)
    eager = batches.copy()
    batches.clear()
    assert sparse._score(bot, view, seat, None, False, score, defer=True) == expected
    assert len(expected) == int(one_wins)
    assert len(eager) > len(batches)
    kept = [seat, recipients[-1]] if one_wins else [seat]
    assert batches == {s: eager[s] for s in kept}
    assert bot.net.rows is root


def test_ranking_key_and_private_copies():
    from types import SimpleNamespace

    templates = {0: np.zeros((1, 1797)), 2: np.zeros((1, 1797))}
    world = SimpleNamespace(players=[SimpleNamespace(resources={R.ORE: 1., R.WOOL: 2.}) for _ in range(4)])
    cands = [({R.WOOL: 1}, R.ORE, 2), ({R.WOOL: 2}, R.ORE, 2)]
    key = sparse._ranking_key(0, templates, world, cands)
    assert key != sparse._ranking_key(0, templates, world, cands[::-1])
    templates[2][0, -1] = -0.
    assert key != sparse._ranking_key(0, templates, world, cands)
    templates[2][0, -1] = 0.
    assert key == sparse._ranking_key(0, templates, world, cands)
    world.players[2].resources = {R.WOOL: 2., R.ORE: 1.}
    assert key != sparse._ranking_key(0, templates, world, cands)
    offers = sparse._winners(cands, [.3, .4], [.1, .1])
    result = sparse._copy_offers(offers)
    result[0][1]['give'].clear()
    result[0][1]['receive'].clear()
    result[0][1]['recipient'] = 3
    assert offers == sparse._winners(cands, [.3, .4], [.1, .1])


def test_full_cache_skips_expansion_and_keeps_stats(monkeypatch):
    bot = Seat(t3.V3ServingNet(_random_v3(7, 'float64')))
    with pytest.raises(ValueError, match='eager'):
        sparse.install_sparse(bot, defer=True, cache_rankings=True)
    sparse.install_sparse(bot, verify=False, cache_rankings=True)
    _, seat, view, *_ = next(_offers([51], 160, 3))
    bot.net.bind(view)
    expected = vh.to_ranked(bot, view, seat)
    assert bot.ranked_offers(view, seat) == expected
    monkeypatch.setattr(sparse, '_expand_offers', lambda *args: pytest.fail('expected a ranking hit'))
    assert bot.ranked_offers(view, seat) == expected
    assert bot.vh_stats['offer_calls'] == 2
