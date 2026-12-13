import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('numpy')
from scripts.joint_teacher_worker import signal  # noqa: E402
from scripts.joint_teacher_probe import audit  # noqa: E402


def test_sparse_signal_keeps_discounted_values_and_masks():
    values = [.2, .3, .1, .05]
    row = signal([9, 99, 9], values, [1, 0, 1], 0, 3)
    assert row['values'] == values and row['seats'] == [3, 0, 1, 2]
    assert row['ids'] == row['order'] == [0, 2]
    assert row['gap'] == 0 and row['entropy'] == pytest.approx(math.log(2))
    with pytest.raises(ValueError):
        signal([9, 99, 9], values, [1, 0, 1], 1, 3)
    with pytest.raises(ValueError):
        signal([float('nan')], values, [1], 0, 1)
    with pytest.raises(ValueError):
        signal([1], values[:3], [1], 0, 1)


def test_reconcile_forced_ends_per_poll():
    row = signal([3, 7], [.2]*4, [0, 1], 1, 0)
    assert row['gap'] is None and row['entropy'] == 0
    record = dict(row, kind='policy', menu=[['END_TURN', None]], forced=True)
    poll = dict(color='a', records=[record], actions=[dict(type='endTurn')])
    assert audit([poll], list('abcd')) == dict(end_turns=1, forced_ends=1)
    with pytest.raises(ValueError, match='wrong policy seat'):
        audit([poll], list('bcda'))
    with pytest.raises(ValueError, match='unmatched end turn'):
        audit([dict(poll, records=[]), dict(poll, actions=[])], list('abcd'))


def test_confirmations_match_margin_slot_order_and_wire():
    colors = list('abcd')
    candidates = [dict(partner=3, gain=.25), dict(partner=0, gain=.25)]
    record = dict(kind='confirm', actor=2, margin=.1, pick=3, candidates=candidates)
    pick = dict(type='confirmTrade', partner='d')
    end = dict(kind='policy', seats=[2], ids=[0], pick=0, menu=[['END_TURN', None]], forced=True)

    def check(row, wire):
        audit([dict(color='c', records=[row], actions=[wire]),
               dict(color='c', records=[end], actions=[dict(type='endTurn')])], colors)

    check(record, pick)
    check(dict(record, margin=.25, pick=None), dict(type='cancelTrade'))
    with pytest.raises(ValueError, match='confirmation score'):
        check(dict(record, pick=0), dict(pick, partner='a'))
    with pytest.raises(ValueError, match='confirmation slots'):
        check(dict(record, candidates=candidates[::-1]), pick)
    with pytest.raises(ValueError, match='unmatched confirmation'):
        check(record, dict(pick, partner='b'))
    check(dict(kind='trade_front', actor=2), dict(type='cancelTrade'))
    with pytest.raises(ValueError, match='unmatched confirmation'):
        check(dict(kind='trade_front', actor=2), pick)
