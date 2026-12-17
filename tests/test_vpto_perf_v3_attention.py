import platform

import pytest

from scripts.vpto_perf_v3_attention import attention_copy


def test_disabled(monkeypatch):
    monkeypatch.delenv('CATAN_TILES_ACCEL', raising=False)
    with pytest.raises(ValueError):
        attention_copy(None)


@pytest.mark.skipif(platform.system() != 'Darwin' or platform.machine() != 'arm64', reason='Apple Silicon')
@pytest.mark.parametrize('project', [False, True])
def test_private_attention(monkeypatch, project):
    from test_tiles_accel_v3 import _kernel, _v3_net, _batches, t3
    from scripts.vpto_perf_v3 import global_forward

    mod = _kernel('_tiles_accel_v3')
    w, mean, sd, rows = _v3_net()
    monkeypatch.delenv('CATAN_TILES_ACCEL', raising=False)
    net = t3.TilesValueNetV3.from_arrays(w, mean, sd, dtype='float32')
    net._build_native_engine(mod)
    global_forward(net)
    original = net._native_engine
    monkeypatch.setenv('CATAN_TILES_ACCEL', '1')
    fast = attention_copy(net, verify=True, project=project)
    assert net._native_engine is original and fast._native_engine is not original
    with pytest.raises(ValueError):
        mod.layout(fast._native_engine)
    with pytest.raises(ValueError):
        fast._native_mod.layout(original)
    for x in _batches(rows):
        for raw in (True, False):
            assert fast._native_forward(x, raw).tobytes() == net._native_forward(x, raw).tobytes()
    assert fast.attention_calls == 14
    if project:
        from scripts.vpto_perf_v3_attention import kernel
        with pytest.raises(ValueError):
            kernel(False).layout(fast._native_engine)
        for n in (2, 3, 15, 16, 17, 127, 128, 129, 257, 2):
            x = rows[:1].repeat(n, axis=0)
            x[1::3, 0] += 1
            for raw in (True, False):
                fast._native_forward(x, raw)  # verify compares every byte


def test_preserves_bound_context(monkeypatch):
    from types import SimpleNamespace
    from scripts import vpto_perf_v3_attention as probe
    from scripts.tiles_value_v3 import bind_planner

    bot = SimpleNamespace(choose=lambda view, seat: bot.net.inner)
    bind_planner(bot, SimpleNamespace(meta={}, dtype_name="float32"))
    wrapper = bot.net
    views = []
    monkeypatch.setattr(wrapper, 'bind', views.append)
    monkeypatch.setattr(probe, 'attention_copy', lambda net, verify, project: 'fast')
    probe.install_attention(bot)
    assert bot.net is wrapper and bot.choose('view', 0) == 'fast'
    assert views == ['view']
