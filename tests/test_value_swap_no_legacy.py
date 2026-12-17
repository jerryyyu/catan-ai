"""Value-swap seats build without the T9 and T12s nets they replace (``value_swap_seat._legacy_nets_deferred``)."""
import json
from pathlib import Path
import random
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from scripts import value_swap_seat as vs  # noqa: E402

T15C = 'checkpoints/value-t15c'
R16 = 'planner_hybrid_158k_d12_ta_value'
NEEDED = ('u158', 'value_tiles_va_p1', 'value-t15c')


def test_deferred_net_carries_committed_meta_and_refuses_use():
    stem = ROOT / 'checkpoints' / 'value_tiles_va_t9'
    net = vs.DeferredNet(stem)
    assert net.meta == json.loads(Path(f'{stem}.meta.json').read_text())
    with pytest.raises(RuntimeError, match='deferred legacy net used'):
        net.logits([])


def _fake_loader(monkeypatch):
    """Replace the real loader with a recorder (the deferral wrapper then installs around it, and is removed with it)."""
    from catan_ai import tiles_value
    loaded = []

    def fake(stem=None, **kw):
        loaded.append(Path(stem))
        return ('real', Path(stem).name)

    monkeypatch.setattr(tiles_value, 'load_tiles_value_net', fake)
    return tiles_value, loaded


def test_only_legacy_stems_are_deferred(monkeypatch):
    tiles_value, loaded = _fake_loader(monkeypatch)
    with vs._legacy_nets_deferred():
        for arm in ('t9', 't12s'):
            assert isinstance(tiles_value.load_tiles_value_net(ROOT / f'checkpoints/value_tiles_va_{arm}'), vs.DeferredNet)
        assert tiles_value.load_tiles_value_net(ROOT / 'checkpoints/value_tiles_va_p1') == ('real', 'value_tiles_va_p1')
    assert loaded == [ROOT / 'checkpoints/value_tiles_va_p1']
    # outside the context the installed wrapper is the original loader
    assert tiles_value.load_tiles_value_net(ROOT / 'checkpoints/value_tiles_va_t9') == ('real', 'value_tiles_va_t9')


def test_other_threads_and_retained_loaders_get_real_nets(monkeypatch):
    """Codex HOLD on #495 @dcf07cc6: deferral is confined to the constructing thread and context."""
    from concurrent.futures import ThreadPoolExecutor
    import threading
    tiles_value, _ = _fake_loader(monkeypatch)
    stems = [ROOT / f'checkpoints/value_tiles_va_{arm}' for arm in ('t9', 't12s')]
    inside, release = threading.Event(), threading.Event()
    with ThreadPoolExecutor(2) as pool:
        def construct():
            with vs._legacy_nets_deferred():
                retained = tiles_value.load_tiles_value_net
                assert all(isinstance(retained(s), vs.DeferredNet) for s in stems)
                inside.set()
                release.wait(10)
            return retained

        constructing = pool.submit(construct)
        assert inside.wait(10)
        concurrent = [tiles_value.load_tiles_value_net(s) for s in stems]   # main thread, during construction
        other = pool.submit(lambda: [tiles_value.load_tiles_value_net(s) for s in stems]).result(10)
        release.set()
        retained = constructing.result(10)
    expected = [('real', s.name) for s in stems]
    assert concurrent == expected and other == expected
    assert [retained(s) for s in stems] == expected   # a reference kept from inside the context, called later


def test_concurrent_real_t12s_load_is_the_real_net():
    stem = ROOT / 'checkpoints' / 'value_tiles_va_t12s'
    if not Path(f'{stem}.npz').exists():
        pytest.skip('local T12s export absent')
    pytest.importorskip('numpy')
    from concurrent.futures import ThreadPoolExecutor
    from catan_ai import tiles_value
    with vs._legacy_nets_deferred():
        assert isinstance(tiles_value.load_tiles_value_net(stem), vs.DeferredNet)
        with ThreadPoolExecutor(1) as pool:
            net = pool.submit(tiles_value.load_tiles_value_net, stem).result(60)
        retained = tiles_value.load_tiles_value_net
    assert not isinstance(net, vs.DeferredNet) and net.meta['npz_sha256'] == vs.PINS['checkpoints/value_tiles_va_t12s'][1]
    assert len(net.logits([[0.0] * len(net.mean)])) == 1   # scores, unlike a DeferredNet
    assert not isinstance(retained(stem), vs.DeferredNet)


def _weights_or_skip():
    pytest.importorskip('numpy')
    pytest.importorskip('torch')
    if not all((ROOT / f'checkpoints/{s}.npz').exists() for s in NEEDED):
        pytest.skip('needs local u158, P1 and t15c weights')


def _no_legacy_files(tmp_path, monkeypatch):
    """Point the base constructors at a checkpoint dir that has the T9/T12s metadata but not their weights."""
    from catan_ai import value_arms_serving
    for name in ('value_tiles_va_t9.meta.json', 'value_tiles_va_t12s.meta.json'):
        (tmp_path / name).write_bytes((ROOT / 'checkpoints' / name).read_bytes())
    for name in ('value_tiles_va_p1.npz', 'value_tiles_va_p1.meta.json'):
        (tmp_path / name).symlink_to(ROOT / 'checkpoints' / name)
    monkeypatch.setattr(value_arms_serving, 'CHECKPOINTS', tmp_path)
    monkeypatch.setattr(vs, 'LEGACY_STEMS', frozenset(str((tmp_path / f'value_tiles_va_{a}').resolve())
                                                      for a in ('t9', 't12s')))


@pytest.mark.parametrize('base', vs.BASES)
def test_seat_builds_without_t9_or_t12s(tmp_path, monkeypatch, base):
    _weights_or_skip()
    _no_legacy_files(tmp_path, monkeypatch)
    bot = vs.make_planner(T15C, random.Random(3), base=base)
    assert bot.net.meta['npz_sha256'] == vs.PINS[T15C][1]
    assert bot.setup_net.meta['npz_sha256'] == '6220b36f8ee2d1181c2aa17a0d943ad2344aa5a308012fe58f735a8aa3b67655'
    ident = bot.admission_identity()
    assert ident['value_arm'] == 't15c' and ident['value_npz_sha256'] == vs.PINS[T15C][1]


def _legacy_build(stem, rng, dtype, base=vs.R13_BASE):
    """The pre-change ``_build`` (main @a542fc2): base constructor with T9 and T12s loaded, then swapped."""
    arm = vs.verify(stem)
    bot = vs._base(base, rng)
    if stem in vs.PINS_V3:
        vs._v3().bind_planner(bot, vs.load_net_v3(stem))
    else:
        bot.net = vs.load_net(stem)
    bot.VALUE_ARM = arm
    return bot


def test_r16_plays_move_for_move_as_before(monkeypatch):
    _weights_or_skip()
    if not all((ROOT / f'checkpoints/value_tiles_va_{a}.npz').exists() for a in ('t9', 't12s')):
        pytest.skip('needs local T9/T12s weights for the legacy control')
    lean = vs.traces(T15C, 5200001, 1, 'float64', R16)
    lean_ident = vs.make_planner(T15C, random.Random(3), base=R16).admission_identity()
    monkeypatch.setattr(vs, '_build', _legacy_build)
    assert vs.traces(T15C, 5200001, 1, 'float64', R16) == lean
    assert vs.make_planner(T15C, random.Random(3), base=R16).admission_identity() == lean_ident


V3 = 'checkpoints/value-t16v3'
V3_BASE = vs.FACTORY_BASES['make_r16_vp_to_v3_seat']


def _v3_or_skip():
    _weights_or_skip()
    if not (ROOT / f'{V3}.npz').exists():
        pytest.skip('needs the local t16v3 export')


def test_v3_seat_builds_without_t9_or_t12s(tmp_path, monkeypatch):
    """``make_r16_vp_to_v3_seat``'s per-game policy (R16-VP+TO base, encoder-v3 t16v3 net)."""
    _v3_or_skip()
    _no_legacy_files(tmp_path, monkeypatch)
    bot = vs.make_planner(V3, random.Random(3), base=V3_BASE)
    assert not any(isinstance(v, vs.DeferredNet) for v in vars(bot).values())
    assert bot.net.meta['npz_sha256'] == vs.PINS_V3[V3][1]
    ident = bot.admission_identity()
    assert ident['value_arm'] == 't16v3' and ident['value_npz_sha256'] == vs.PINS_V3[V3][1]


def test_v3_seat_plays_move_for_move_as_before(monkeypatch):
    _v3_or_skip()
    if not all((ROOT / f'checkpoints/value_tiles_va_{a}.npz').exists() for a in ('t9', 't12s')):
        pytest.skip('needs local T9/T12s weights for the legacy control')
    lean = vs.traces(V3, 5200001, 1, 'float64', V3_BASE)
    lean_ident = vs.make_planner(V3, random.Random(3), base=V3_BASE).admission_identity()
    monkeypatch.setattr(vs, '_build', _legacy_build)
    assert vs.traces(V3, 5200001, 1, 'float64', V3_BASE) == lean
    assert vs.make_planner(V3, random.Random(3), base=V3_BASE).admission_identity() == lean_ident


# Codex HOLD on #495 @1f60d153: the module is importable as top-level ``value_swap_seat`` (tests) and as
# ``scripts.value_swap_seat`` (daemon, arena); both copies must defer through the one installed loader, in either order.
ORDERS = [('value_swap_seat', 'scripts.value_swap_seat'), ('scripts.value_swap_seat', 'value_swap_seat')]
_PRELUDE = f'''
import importlib, sys
sys.path[:0] = [{str(ROOT)!r}, {str(ROOT / 'scripts')!r}, {str(ROOT / 'src')!r}]
from pathlib import Path
ROOT = Path({str(ROOT)!r})
'''


def _run(code):
    import subprocess
    out = subprocess.run([sys.executable, '-c', _PRELUDE + code], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0 and out.stdout.strip().endswith('ok'), out.stderr[-3000:]


@pytest.mark.parametrize('order', ORDERS)
def test_both_import_paths_defer_in_a_fresh_process(order):
    _run(f'''
from catan_ai import tiles_value
def absent_legacy(stem=None, **kw):
    if 'value_tiles_va_t' in str(stem):
        raise FileNotFoundError(stem)
    return 'real'
tiles_value.load_tiles_value_net = absent_legacy
mods = [importlib.import_module(name) for name in {order!r}]
assert mods[0] is not mods[1]
for m in mods:
    for arm in ('t9', 't12s'):
        with m._legacy_nets_deferred():
            net = tiles_value.load_tiles_value_net(ROOT / f'checkpoints/value_tiles_va_{{arm}}')
        assert isinstance(net, m.DeferredNet), net
    assert tiles_value.load_tiles_value_net(ROOT / 'checkpoints/value_tiles_va_p1') == 'real'
print('ok')
''')


@pytest.mark.parametrize('order', ORDERS)
def test_both_import_paths_build_without_t9_or_t12s_in_a_fresh_process(tmp_path, order):
    _weights_or_skip()
    for name in ('value_tiles_va_t9.meta.json', 'value_tiles_va_t12s.meta.json'):
        (tmp_path / name).write_bytes((ROOT / 'checkpoints' / name).read_bytes())
    for name in ('value_tiles_va_p1.npz', 'value_tiles_va_p1.meta.json'):
        (tmp_path / name).symlink_to(ROOT / 'checkpoints' / name)
    _run(f'''
import random
from catan_ai import value_arms_serving
tmp = Path({str(tmp_path)!r})
value_arms_serving.CHECKPOINTS = tmp
mods = [importlib.import_module(name) for name in {order!r}]
for m in mods:
    m.LEGACY_STEMS = frozenset(str((tmp / f'value_tiles_va_{{a}}').resolve()) for a in ('t9', 't12s'))
for m in mods:
    bot = m.make_planner({T15C!r}, random.Random(3), base={R16!r})
    assert bot.admission_identity()['value_arm'] == 't15c'
print('ok')
''')
