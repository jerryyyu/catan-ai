import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.joint_teacher_audit import policy, trace  # noqa: E402


def row():
    return dict(ids=[1, 7], width=352, menu=[['END_TURN', None], ['BUILD_CITY', 2]],
                logits=[5000., 5000.], seats=[3, 0, 1, 2], values=[.4, .2, .2, .3],
                forced=False, order=[1, 7], pick=1, gap=0., entropy=math.log(2))


def test_tied_logits_preserve_index_order_and_independent_values():
    kind, temps = policy(row(), 3)
    assert kind == 'END_TURN'
    assert temps[1] == (.5, math.log(2))


def test_temperature_softening_and_forced_row():
    data = row()
    data.update(logits=[0., 16.], order=[7, 1], pick=7, gap=16.,
                entropy=math.log1p(math.exp(-16)) + 16/(1+math.exp(16)))
    _, temps = policy(data, 3)
    assert temps[1][0] > .99 > temps[8][0]
    data.update(ids=[7], order=[7], menu=[data['menu'][1]], logits=[16.],
                forced=True, entropy=0., gap=None)
    assert policy(data, 3)[1][1] == (1., 0.)


@pytest.mark.parametrize('change', [
    dict(order=[7, 1]), dict(pick=7), dict(gap=.1), dict(entropy=.1), dict(logits=[math.inf, 0]),
    dict(ids=[1, 1]), dict(ids=[1, 352]), dict(seats=[3, 1, 0, 2]), dict(values=[0, 0, 0, math.nan]),
    dict(menu=[['END_TURN', None]]*2), dict(forced=True),
])
def test_signal_corruption(change):
    with pytest.raises(ValueError):
        policy(row() | change, 3)


def test_trace_binds_action_order_and_seat():
    polls = [dict(color='red', actions=[dict(type='endTurn')]),
             dict(color='blue', actions=[dict(type='rollDice')])]
    count, digest = trace(polls)
    assert count == 2 and trace(polls[::-1])[1] != digest
    polls[0]['color'] = 'blue'
    assert trace(polls)[1] != digest
