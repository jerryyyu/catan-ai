import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.joint_greedy import OPPONENT, SPEC, check_external  # noqa: E402
from tools.openhex.arena import check_power, external_poll_summary, validate_config  # noqa: E402


def test_greedy_declaration():
    cfg = json.loads(SPEC.read_bytes())
    validate_config(cfg)
    assert check_power(cfg)['joint'] >= .8
    base = json.loads(SPEC.with_name('joint-172-prior.json').read_bytes())
    assert cfg['seeds'][0] >= sum(base['seeds'])
    assert all(cfg[k] == base[k] for k in ('fit_revision', 'fit', 'artifacts', 'picker'))
    for arm, control in zip(cfg['matchups'], base['matchups'], strict=True):
        assert arm['candidate'] == control['candidate']
        assert arm['opponents'] == [OPPONENT]*3


def test_check_external_rejects_wrong_identity_seats_and_timings():
    admission = {'policies': {OPPONENT: {'qualified_external': 'pin'}}}
    row = dict(rotation=1, winner_position=1, candidate_won=True,
               plugin_diagnostics={str(i): dict(poll_ms=[9], upstream_ms=[1]) for i in (0, 2, 3)})
    report = dict(catanrl={OPPONENT: 'pin'}, per_game=[row], external_poll_ms=external_poll_summary([row]))
    cfg = dict(max_poll_ms=10)
    assert check_external(report, cfg, admission)
    assert not check_external(report, dict(max_poll_ms=8), admission)
    for changed in (dict(catanrl={}), dict(external_poll_ms={}),
                    dict(per_game=[dict(row, winner_position=2)]),
                    dict(per_game=[dict(row, plugin_diagnostics={})])):
        with pytest.raises(ValueError):
            check_external({**report, **changed}, cfg, admission)
