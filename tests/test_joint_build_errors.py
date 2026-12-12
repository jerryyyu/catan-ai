from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts.joint_build_errors import KINDS, classify, summarize  # noqa: E402


def fixture():
    kinds = ['build_city', 'build_city', 'build_settlement', 'end_turn']
    actions = np.array([[0, KINDS.index(k)] for k in kinds]*2)
    data = dict(labels=np.array([[0], [3]]), offsets=np.array([0, 4, 8]), actions=actions)
    rows = [[i, True, t, [1., True, 1], [1., True, 3], [1., True, 0]] for i, t in enumerate([0, 3])]
    return data, rows


def test_same_kind_wrong_site_and_overbuilding():
    cells = classify(*fixture())
    assert all(cell[0] == 'both' for cell in cells)
    result = summarize([cells]*2)
    city = result['build_city']
    assert city['eligible'] == 4 and city['demonstrated'] == 2
    assert city['kind_recall'] == [1, 0, 1]
    assert city['exact'] == [0, 0, 1]
    assert city['false_positives'] == [2, 0, 2]
    assert city['exact_delta_ci95'] == [[1, 1], [1, 1]]
    assert result['build_settlement'] is None


def test_fail_closed_on_missing_rows_bad_label_or_illegal_prediction():
    data, rows = fixture()
    for bad in (rows[:1], rows[::-1], rows*2):
        with pytest.raises(ValueError):
            classify(data, bad)
    for j, value in [(1, False), (2, 1), (3, [1., True, -1]), (4, [1., False, 0])]:
        data, rows = fixture()
        rows[0][j] = value
        with pytest.raises(ValueError):
            classify(data, rows)
