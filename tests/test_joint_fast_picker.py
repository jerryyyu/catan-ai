from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts.joint_fast_picker import AcceleratedPicker, decisive  # noqa: E402


def test_only_strict_margin_skips_competing_first_move():
    buy = {'type': 'buy_development'}
    rows = [([], 1., None), ([buy], .85, None)]
    assert not decisive(rows, .15)
    assert decisive(rows, .14)
    assert decisive(rows[1:]*2, .15)
    assert not decisive([([], float('inf'), None), ([buy], float('inf'), None)], .15)


@pytest.mark.parametrize('bad', [None, 'net', 'setup_net'])
def test_precision_scope_and_native_required(monkeypatch, bad):
    from types import SimpleNamespace
    from catan_ai.tiles_value import current_tiles_dtype, use_tiles_dtype
    from scripts.joint_rank import RankedPlanner

    def build(self, *args):
        for key in ('net', 'setup_net'):
            setattr(self, key, SimpleNamespace(dtype_name=current_tiles_dtype(),
                                               _native_engine=None if key == bad else object()))

    monkeypatch.setattr(RankedPlanner, '__init__', build)
    with use_tiles_dtype('float64'):
        if bad:
            with pytest.raises(ValueError, match='Accelerate'):
                AcceleratedPicker(None, None, {}, lambda: ())
        else:
            assert AcceleratedPicker(None, None, {}, lambda: ()).net.dtype_name == 'float32'
        assert current_tiles_dtype() == 'float64'


def test_native_history_path_is_excluded():
    with pytest.raises(ValueError, match='OpenHex'):
        AcceleratedPicker(None, None, {}, None)
