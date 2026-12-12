from pathlib import Path
import json
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts.joint_knight import Holding, FastPicker, DeferKnight, SPEC, check_pair, details  # noqa: E402
from tools.openhex.arena import check_power  # noqa: E402


def test_knight_ablation():
    cfg = json.loads(SPEC.read_bytes())
    assert check_power(cfg)['joint'] >= .8
    assert Holding.choose is DeferKnight.choose and Holding._pick is FastPicker._pick
    a, b = cfg['matchups']
    assert a['opponents'] == b['opponents']
    log = dict(eligible=1, deferred=0, enabled=True)
    row = dict(seed=1, rotation=0, candidate_position=0, seats=[a['candidate'], *a['opponents']],
               diagnostics=[[dict(knights=log), dict(candidate_ms=1)]], action_trace_sha256='a')
    other = dict(row)
    check_pair(row, other, cfg)
    log['deferred'] = 1
    with pytest.raises(ValueError, match='trace'):
        check_pair(row, other, cfg)
    other['action_trace_sha256'] = 'b'
    check_pair(row, other, cfg)
    log['deferred'] = 0
    with pytest.raises(ValueError, match='trace'):
        check_pair(row, other, cfg)
    log['enabled'] = False
    with pytest.raises(ValueError, match='audit'):
        details(row, a)
    log['deferred'] = 1
    row['seats'][0] = b['candidate']
    with pytest.raises(ValueError, match='audit'):
        details(row, b)
