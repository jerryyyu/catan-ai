import json
from pathlib import Path
import sys

import pytest

pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import joint_isolate as iso  # noqa: E402
from tools.openhex.arena import AdmissionRefused, check_power  # noqa: E402


def test_power():
    cfg = json.loads(iso.DECLARATION.read_bytes())
    check_power(cfg)
    with pytest.raises(AdmissionRefused):
        check_power(dict(cfg, multiplicity=4))
    with pytest.raises(AdmissionRefused):
        check_power(dict(cfg, seeds=[14770000, 100]))


@pytest.mark.parametrize('arm,phases', [('road', ['setup_road']*2), ('robber', ['robber', 'steal'])])
def test_diagnostics(monkeypatch, arm, phases):
    monkeypatch.setattr(iso, 'healthy', lambda g: True)
    rows = [{'learned_phase': p} for p in phases] + [{'candidate_ms': 1}]
    games = [dict(rotation=1, candidate_position=1, diagnostics=[[], rows, [], []])]
    assert iso.diagnostics(arm, games)['p95_ms'] == 1
    rows.append({'learned_phase': 'actions'})
    with pytest.raises(ValueError):
        iso.diagnostics(arm, games)
    rows.pop()
    rows.pop(0)
    with pytest.raises(ValueError):
        iso.diagnostics(arm, games)
