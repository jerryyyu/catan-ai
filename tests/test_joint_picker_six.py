from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts.joint_picker_six import paired  # noqa: E402

CFG = dict(seed=172203, games=2, bootstrap=100, max_p95_ms=2000)


def sample(end):
    return {s: [dict(index=i, kind=k, ranked_hit=i != 0 or end, after=True,
                     pick_kind=k if i or end else 'bank_trade', ranked_ms=5)
                for i, k in enumerate(('end_turn', 'buy_development', 'build_city'))]
            for s in ('a', 'b')}


def test_recall_and_purchase_guard():
    old, new = sample(False), sample(True)
    stats = paired(old, new, CFG)
    assert stats['passed'] and stats['bank_instead_of_end'] == [2, 0]
    assert stats['gain_ci95'] == pytest.approx([1/3, 1/3])
    new['a'][1].update(ranked_hit=False, pick_kind='end_turn')
    assert not paired(old, new, CFG)['passed']


def test_mismatched_and_impossible_rows_rejected():
    for patch in (dict(index=8), dict(kind='build_road'), dict(after=False), dict(ranked_ms=float('nan'))):
        new = sample(True)
        new['b'][1].update(patch)
        with pytest.raises(ValueError):
            paired(sample(False), new, CFG)
