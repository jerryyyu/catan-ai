from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts.joint_redraw_fit import SOURCES, TEST, compare, replace  # noqa: E402


def test_slots_preserve_action_and_route_and_protect_uniform():
    groups = {i: (0, i % 2) for i in range(6)}
    record = dict(swaps=[0, 1], replacements=[3, 4], rows=3, baseline=1, redraw=3)
    args = groups, {0, 1}, {0, 1, 2}
    assert replace(*args, [2], record) == [4, 3, 2]
    with pytest.raises(ValueError):
        replace(*args, [1], record)
    for replacements in ([3, 5], [2, 3], [0, 3], [4, 4]):
        with pytest.raises(ValueError):
            replace(*args, [2], dict(record, replacements=replacements))


def test_gate_rejects_regression_missing_games_and_no_gain(monkeypatch):
    monkeypatch.setitem(TEST, 'dev_per_source', 2)
    monkeypatch.setitem(TEST, 'bootstrap', 100)
    results = {s: {i: dict(policy=[10, 10, 9], value=[1, 1, 1],
                            placement_value=[8, 8, 8]) for i in range(2)} for s in SOURCES}
    assert compare(results)['passed']
    for metric in ('policy', 'value', 'placement_value'):
        row = results['public'][0][metric]
        row[2] *= 1.3
        assert not compare(results)['passed']
        row[2] /= 1.3
    for games in results.values():
        for game in games.values():
            game['policy'][2] = 10
    assert not compare(results)['passed']
    del results['public'][0]
    with pytest.raises(ValueError):
        compare(results)
