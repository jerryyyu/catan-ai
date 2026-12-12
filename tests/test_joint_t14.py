from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.joint_t14 import records, validate  # noqa: E402


def test_partial_run_fails_closed(tmp_path):
    (tmp_path / 'train-0000.json').write_text('{}')
    for index in (-1, 0, 10, 95):
        with pytest.raises(ValueError, match='sidecar'):
            next(records(tmp_path, index))


def test_v2_record_identity_and_flags():
    cfg = dict(policy='p', bot_identity={'a': 1})
    outcome = dict(winner=0, turns=72, truncated=False)
    record = dict(**cfg, players=[f'p-{i}' for i in range(4)], seed=5100000, winner=0, turns=72,
                  format='catan-action-record-v2', explored=1, actions=[[0, {}, {'explore': True}]])
    validate(record, 5100000, outcome, cfg)
    for change in (dict(policy='q'), dict(seed=5575000), dict(winner=1), dict(turns=73), dict(explored=0),
                   dict(bot_identity={}), dict(actions=[[0, {}]]), dict(actions=[[0, {}, {'other': True}]])):
        with pytest.raises(ValueError):
            validate({**record, **change}, 5100000, outcome, cfg)
    with pytest.raises(ValueError):
        validate(record, 5100000, dict(outcome, truncated=True), cfg)
