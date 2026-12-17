from copy import copy
from dataclasses import replace
from pathlib import Path
import random

import pytest

pytest.importorskip('numpy')

from test_vpto_perf_v3 import Planner, _inject, _random_v3, _walk, checkpoint, t3, vh  # noqa: E402,F401
from scripts.vpto_perf_prod_offers import install_offers  # noqa: E402


class Seat(vh.ValueHeuristicMixin, Planner):
    VH = 'to'


@pytest.mark.parametrize('pinned', [False, True])
def test_stock_order_counts_and_privacy(monkeypatch, pinned):
    monkeypatch.delenv('CATAN_TILES_ACCEL', raising=False)
    if pinned:
        if not all(Path(f'checkpoints/{name}.npz').exists() for name in (
                'value-t16v3', 'u158', 'value_tiles_va_p1', 'value_tiles_va_t12s', 'value_tiles_va_t9')):
            pytest.skip('local R19 checkpoint required')
        from scripts.openhex_daemon import seat_factory
        factory = seat_factory('r19')
        stock, quick = factory(17), factory(17)
        assert stock.net is not quick.net
    else:
        model = _random_v3(7, 'float64')
        stock, quick = [Seat(t3.V3ServingNet(model)) for _ in range(2)]
    calls = []

    def record(bot):
        # Do not patch the checkpoint loader's shared instance.
        inner = bot.net.inner = copy(bot.net.inner)
        score = inner.logits

        def capture(rows):
            calls.append((rows.shape, rows.tobytes()))
            return score(rows)

        inner.logits = capture

    record(stock)
    record(quick)
    install_offers(quick)
    kinds = set()
    rng = random.Random(33)
    for _, seat, view, _ in _walk(51, 160):
        def run(bot, obs):
            calls.clear()
            bot.net.bind(obs)
            root = bot.net.rows
            result = bot.ranked_offers(obs, obs.seat)
            assert bot.net.rows is root
            return result, list(calls)

        if not kinds:
            players = list(view.players)
            empty = dict.fromkeys(players[seat].resources, 0)
            players[seat] = replace(players[seat], resources=empty, resource_count=0)
            view = replace(view, players=tuple(players))
        expected = run(stock, view)
        assert run(quick, view) == expected
        assert run(quick, _inject(view, seat, rng)) == expected
        assert expected[1]
        kinds.add('empty' if len(calls) == 1 else 'ranked' if expected[0] else 'rejected')
        if len(kinds) == 3:
            break
    with pytest.raises(ValueError):
        quick.ranked_offers(view, seat)  # The last bound context is the injected view.
    assert kinds == {'empty', 'ranked', 'rejected'}
    assert quick.vh_stats['offer_calls'] == 2 * stock.vh_stats['offer_calls'] == len(quick.vh_stats['ms'])
    assert 'ranked_offers' not in vars(stock)


def test_refuses_rebinding_or_other_identities(monkeypatch):
    monkeypatch.delenv('CATAN_TILES_ACCEL', raising=False)
    with pytest.raises(ValueError):
        install_offers(Seat(t3.V3ServingNet(_random_v3(7, 'float32'))))
    bot = Seat(t3.V3ServingNet(_random_v3(7, 'float64')))
    bot.VH = None
    with pytest.raises(ValueError):
        install_offers(bot)
    bot.VH = 'to'
    install_offers(bot)
    with pytest.raises(ValueError):
        install_offers(bot)
