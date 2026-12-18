from types import SimpleNamespace

import pytest

from scripts.vpto_perf_view_context import _v3, install


def _view(actor):
    p = SimpleNamespace(development=('knight', 'monopoly'), development_turns=(1, 4), knights=2)
    history = [{'seat': s, 'action': {'type': 'play_development', 'card': 'monopoly'}}
               for s in range(4) for _ in range(s)]
    return SimpleNamespace(seat=actor, events=history, players=[p]*4, turn=4, phase='trade_response',
                           rolled=7, played_development=True, free_roads=1, pending_setup_vertex=7,
                           trade_offer=dict(owner=2, recipient=1, give={'ore': 1}, receive={'grain': 1}))


def _net():
    return _v3().V3ServingNet(SimpleNamespace(meta={}, dtype_name='float32'))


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


def test_native_reference_and_single_scan(monkeypatch, tmp_path):
    pytest.importorskip('numpy')
    from scripts import vpto_perf_v3, vpto_perf_v3_rows
    from tools.openhex import v3_accel
    monkeypatch.setattr(vpto_perf_v3, 'make_fast_planner', lambda *a, **kw: SimpleNamespace(net=_net()))
    monkeypatch.setattr(v3_accel, 'load_library', lambda *a: None)
    monkeypatch.setattr(v3_accel, 'extend_v3', lambda rows, ctx, **kw: ctx)
    net = vpto_perf_v3_rows.make_native_planner(None, None, build_dir=tmp_path).net
    install(net, verify=False)
    view = _view(1)
    stock = _net()
    stock.bind(view)
    import encoding_v3
    original = encoding_v3.context
    scans = []

    def counted(v):
        scans.append(v)
        return original(v)

    monkeypatch.setattr(encoding_v3, 'context', counted)
    net.bind(view)
    for s in range(4):
        with stock.seat_rows(s), net.seat_rows(s):
            assert net.rows([]) == stock.rows.ctx
        assert net.rows([]) == stock.rows.ctx
    assert len(scans) == 1 + 4  # one bind plus four stock switches
    view.seat = 3
    with pytest.raises(RuntimeError), net.seat_rows(1):
        pass


def test_native_installer_keeps_float64_inner_and_requires_fresh_wrapper(tmp_path, monkeypatch):
    from scripts.vpto_perf_v3_rows import install_native_rows
    from tools.openhex import v3_accel

    monkeypatch.setattr(v3_accel, 'load_library', lambda path: None)
    inner = SimpleNamespace(meta={}, dtype_name='float64')
    net = _v3().V3ServingNet(inner)
    install_native_rows(net, build_dir=tmp_path)
    assert net.inner is inner and net.inner.dtype_name == 'float64'
    with pytest.raises(TypeError):
        install_native_rows(net, build_dir=tmp_path)
    install(net)
    net.bind(_view(1))
    with net.seat_rows(3):
        assert net.rows.ctx.root_own is net.rows.ctx.root_knights is None
        assert not any(net.rows.ctx.bought)
    assert net.rows.ctx.root_own is not None
    for prepare in (lambda n: n.bind(_view(0)), install):
        other = _net()
        prepare(other)
        with pytest.raises(TypeError):
            install_native_rows(other, build_dir=tmp_path)
