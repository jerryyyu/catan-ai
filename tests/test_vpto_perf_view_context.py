from types import SimpleNamespace

import pytest

from scripts import tiles_value_v3
from scripts.vpto_perf_view_context import install


def _view(actor):
    p = SimpleNamespace(development=('knight', 'monopoly'), development_turns=(1, 4), knights=2)
    history = [{'seat': s, 'action': {'type': 'play_development', 'card': 'monopoly'}}
               for s in range(4) for _ in range(s)]
    return SimpleNamespace(seat=actor, events=history, players=[p]*4, turn=4, phase='trade_response',
                           rolled=7, played_development=True, free_roads=1, pending_setup_vertex=7,
                           trade_offer=dict(owner=2, recipient=1, give={'ore': 1}, receive={'grain': 1}))


def _net():
    return tiles_value_v3.V3ServingNet(SimpleNamespace(meta={}, dtype_name='float32'))


@pytest.mark.parametrize('verify', [True, False])
def test_rotation_private_fields_and_nested_restore(verify):
    net, stock = _net(), _net()
    install(net, verify=verify)
    with pytest.raises(ValueError):
        install(net)
    with pytest.raises(RuntimeError), net.seat_rows(0):
        pass
    for actor in range(4):
        view = _view(actor)
        net.bind(view)
        stock.bind(view)
        root = net.rows
        assert root.ctx.root_own == (0, 1, 1, 0, 0) and sum(root.ctx.bought) == 1
        for s in range(4):
            with net.seat_rows(s), stock.seat_rows(s):
                outer = net.rows
                assert outer.ctx == stock.rows.ctx
                if actor != s:
                    assert not any(outer.ctx.bought)
                    assert outer.ctx.root_own is outer.ctx.root_knights is None
                with pytest.raises(RuntimeError):
                    net.bind(view)
                for t in range(4):
                    with net.seat_rows(t), stock.seat_rows(t):
                        assert net.rows.ctx == stock.rows.ctx
                with pytest.raises(LookupError), net.seat_rows(actor):
                    raise LookupError
                assert net.rows is outer
            assert net.rows is root


def test_failed_bind_and_history_change():
    net = _net()
    install(net)
    v = _view(2)
    net.bind(v)
    v.events.clear()
    with pytest.raises(ArithmeticError), net.seat_rows(3):
        pass
    net.bind(v)
    with net.seat_rows(3):
        assert not any(map(sum, net.rows.ctx.played))
    with pytest.raises(AttributeError):
        net.bind(object())
    with pytest.raises(RuntimeError), net.seat_rows(2):
        pass
    assert net.view is net.rows is None
    with pytest.raises(RuntimeError):
        net.logits([])


