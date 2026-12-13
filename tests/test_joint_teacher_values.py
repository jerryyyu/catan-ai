import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.joint_teacher_values import endings, metrics, summarize  # noqa: E402


def fixture():
    record = dict(kind='policy', ids=[5], width=352, menu=[['END_TURN', None]],
                  logits=[0.], seats=[3, 0, 1, 2], values=[.3, .7, .1, .1],
                  forced=True, order=[5], pick=5, gap=None, entropy=0.)
    poll = dict(color='d', records=[record], actions=[dict(type='endTurn')])
    return dict(colors=list('abcd'), polls=[poll], outcome=dict(winner='a'),
                coverage=dict(end_turns=1, forced_ends=1))


def test_end_actor_and_winner_wrap_and_mass_is_not_one():
    rows = endings(fixture())
    assert rows[0][:2] == (True, 1)
    stats = metrics(rows)
    assert stats['mass'] == pytest.approx(1.2)
    assert stats['raw']['brier'] == pytest.approx(.09)
    assert stats['normalized']['brier'] == pytest.approx(.25**2)
    assert stats['nll'][0] == pytest.approx(-math.log(.7/1.2))


def test_game_weight_and_wrong_seat_contrasts():
    rows = endings(fixture())
    other = [(False, 0, [.7, .1, .1, .1], 1.)]
    panel = summarize([[], rows*8, other])
    assert panel['observed'] == .5 and panel['games'] == 2 and panel['rows'] == 9
    assert panel['orders']['0123']['excess'] == 0
    assert panel['orders']['1023']['excess'] > 0 and len(panel['orders']) == 24


@pytest.mark.parametrize('fault', ['missing', 'duplicate', 'zero', 'seat', 'mismatch'])
def test_invalid_end(fault):
    game = fixture()
    records = game['polls'][0]['records']
    if fault == 'missing':
        records.clear()
    elif fault == 'duplicate':
        records.append(records[0])
    elif fault == 'zero':
        records[0]['values'] = [0.]*4
    elif fault == 'seat':
        records[0]['seats'] = list(range(4))
    else:
        game['coverage']['forced_ends'] = 0
    with pytest.raises(ValueError):
        endings(game)
