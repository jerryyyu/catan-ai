import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import joint_legacy as legacy  # noqa: E402


@pytest.mark.parametrize('index', [-1, 950, 999])
def test_excludes_test_split(tmp_path, index):
    with pytest.raises(ValueError, match='train split'):
        legacy.inputs(tmp_path, index)


def test_bad_seal(tmp_path):
    (tmp_path / 'manifest.json').write_text('{}')
    with pytest.raises(ValueError, match='manifest'):
        legacy.inputs(tmp_path, 0)


def test_replay_guards(tmp_path, monkeypatch):
    path = tmp_path / 'game.json'
    meta = dict(identity_sha256='a', config=dict(policy='teacher', max_turns=1000))
    record = dict(identity='a', seed=3500000, winner=None, truncated_game=True)
    path.write_text(json.dumps(record))

    def read():
        return legacy.recover(path, 3500000, legacy.sha256(path), meta)

    assert read() is None
    with pytest.raises(ValueError, match='corrupt'):
        legacy.recover(path, 3500000, 'bad', meta)
    record.update(winner=0, turns=30, value_rows=[dict(point='roll')])
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match='inconsistent'):
        read()
    record['truncated_game'] = False
    path.write_text(json.dumps(record))
    monkeypatch.setattr(legacy, 'replay', lambda *a, **kw: (legacy.sha256(path), False))
    with pytest.raises(ValueError, match='incomplete'):
        read()


def test_only_one_step_rounding_in_derived_roll_scores():
    import math
    scores = [0.7761899498375766, 0.8791363145804995]
    row = dict(turn=4, seat=0, features=[0.0]*38 + scores)
    assert legacy.check_roll(row, 4, 0, [0.0]*38, scores) == 0
    lower = math.nextafter(scores[0], 0)
    assert legacy.check_roll(row, 4, 0, [0.0]*38, [lower, scores[1]]) == 1
    for bad in (math.nextafter(lower, 0), math.nan, math.inf):
        with pytest.raises(ValueError, match='roll score'):
            legacy.check_roll(row, 4, 0, [0.0]*38, [bad, scores[1]])
    with pytest.raises(ValueError, match='observation'):
        legacy.check_roll(row, 4, 0, [math.ulp(0.0)] + [0.0]*37, scores)
