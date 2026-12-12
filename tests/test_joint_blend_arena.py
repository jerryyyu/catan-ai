import json
from pathlib import Path
import sys

import pytest

pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import joint_blend_arena as arena  # noqa: E402
from tools.openhex.arena import check_power, AdmissionRefused  # noqa: E402


def test_design():
    cfg = json.loads(arena.DECLARATION.read_bytes())
    assert check_power(cfg)['joint'] >= .80
    with pytest.raises(AdmissionRefused):
        check_power(dict(cfg, seeds=[14780000, 128]))
    a, b = cfg['matchups']
    assert a['opponents'] == b['opponents'] == ['ours:'+arena.PRODUCTION]*3
    assert a['candidate'].replace(':blend:', ':control:') == b['candidate']
    assert cfg['smoke'] not in range(cfg['seeds'][0], sum(cfg['seeds']))


def test_isolation(monkeypatch):
    monkeypatch.setattr(arena, 'healthy', lambda g: True)
    rows = [dict(beam='blend', plans=2, changed=1), dict(candidate_ms=7)]
    games = [dict(rotation=1, candidate_position=1, diagnostics=[[], rows, [], []])]
    assert arena.diagnostics('blend', games) == dict(decisions=1, changed=1, p95_ms=7)
    with pytest.raises(ValueError):
        arena.diagnostics('control', games)
    rows[0].update(beam='control', changed=0, plans=1)
    with pytest.raises(ValueError):
        arena.diagnostics('control', games)
    rows[0].update(plans=2)
    assert arena.diagnostics('control', games)['changed'] == 0
    rows[1]['candidate_ms'] = float('nan')
    with pytest.raises(ValueError):
        arena.diagnostics('control', games)
