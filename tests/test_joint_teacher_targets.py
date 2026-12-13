from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.joint_teacher_targets import align, wire  # noqa: E402


def record(**kw):
    return dict(ids=[2, 41], pick=41, logits=[-5., 3.],
                menu=[['END_TURN', None], ['BUY_DEVELOPMENT_CARD', None]]) | kw


def translate(label):
    return wire(label, {})['type']


def test_invert_teacher_order():
    assert align(record(), ['buyDevCard', 'endTurn'], 0, translate) == [3., -5.]
    with pytest.raises(ValueError, match='wrong pick'):
        align(record(), ['endTurn', 'buyDevCard'], 0, translate)
    with pytest.raises(ValueError, match='bijection'):
        align(record(), ['buyDevCard', 'endTurn', 'buildRoad'], 0, translate)


@pytest.mark.parametrize('kw', [dict(ids=[41, 41]), dict(pick=2), dict(logits=[0., float('inf')]),
                                dict(menu=[['END_TURN', None]]*2)])
def test_invalid_menu(kw):
    with pytest.raises(ValueError):
        align(record(**kw), ['buyDevCard', 'endTurn'], 0, translate)


def test_drop_incomplete_and_translate_geometry():
    partial = record(menu=[['PLAY_YEAR_OF_PLENTY', ['WOOD']], ['END_TURN', None]])
    assert align(partial, ['endTurn'], 0, translate) is None
    nodes = {'9': (1, -1, 0), '2': (2, -1, -1)}
    assert wire(['BUILD_ROAD', [9, 2]], nodes)['vertices'] == [
        dict(x=1, y=-1, z=0), dict(x=2, y=-1, z=-1)]
    assert wire(['MARITIME_TRADE', ['WOOD', 'WOOD', None, None, 'ORE']], {}) == dict(
        type='tradeWithBank', offering={'wood': 2}, requesting={'ore': 1})
