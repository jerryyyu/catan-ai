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


def test_original_verification_requires_every_field_except_elapsed_time():
    from scripts.joint_t10_worker import verify
    record = dict(seed=3500029, turns=57, winner=1, seconds=5, value_rows=[[.7761899498375766]])
    verify(record, dict(record, seconds=6))
    for change in (dict(turns=58), dict(winner=0), dict(value_rows=[[.7761899498375765]])):
        with pytest.raises(ValueError, match='mismatch'):
            verify(record, dict(record, **change))
