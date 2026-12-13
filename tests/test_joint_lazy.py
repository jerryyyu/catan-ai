from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts.joint_lazy import decisive  # noqa: E402


def test_only_strict_margin_skips_competing_first_move():
    buy = {'type': 'buy_development'}
    rows = [([], 1., None), ([buy], .85, None)]
    assert not decisive(rows, .15)
    assert decisive(rows, .14)
    assert decisive(rows[1:]*2, .15)
    assert not decisive([([], float('inf'), None), ([buy], float('inf'), None)], .15)
