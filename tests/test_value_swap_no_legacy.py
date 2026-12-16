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


def test_only_legacy_stems_are_deferred(monkeypatch):
    from catan_ai import tiles_value
    loaded = []
    monkeypatch.setattr(tiles_value, 'load_tiles_value_net', lambda stem=None, **kw: loaded.append(stem) or 'real')
    real = tiles_value.load_tiles_value_net
    with vs._legacy_nets_deferred():
        for arm in ('t9', 't12s'):
            assert isinstance(tiles_value.load_tiles_value_net(ROOT / f'checkpoints/value_tiles_va_{arm}'), vs.DeferredNet)
        assert tiles_value.load_tiles_value_net(ROOT / 'checkpoints/value_tiles_va_p1') == 'real'
    assert tiles_value.load_tiles_value_net is real and loaded == [ROOT / 'checkpoints/value_tiles_va_p1']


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
    """The pre-change ``_build``: base constructor with T9 and T12s loaded, then swapped."""
    arm = vs.verify(stem)
    bot = vs._base(base, rng)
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
