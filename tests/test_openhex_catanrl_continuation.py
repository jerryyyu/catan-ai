import json

import pytest

from scripts import openhex_catanrl_selfplay_run as runner


def test_continuation_requires_the_predeclared_performance_target(tmp_path, monkeypatch):
    qualification = tmp_path / 'qualification.json'
    qualification.write_text(json.dumps({'comparator': {'variant': 'openhex-v1-native-graph'}}))
    report = tmp_path / 'perf.json'
    pins = {'eligible_for_rollout': True, 'identical_games': 256, 'games_per_arm': 256, 'workers': 30,
            'candidate': {'receipt_sha256': runner.sha256(qualification)}}
    cfg = {'qualification_receipt_sha256': runner.sha256(qualification),
           'qualification': {'require_performance_target': True}, 'workers': 30,
           'variant': 'openhex-v1-native-graph'}
    monkeypatch.setattr(runner, 'identity', lambda *_: {'variant': 'openhex-v1-native-graph'})
    report.write_text(json.dumps({**pins, 'target_met': False}))
    cfg['performance_receipt_sha256'] = runner.sha256(report)
    with pytest.raises(ValueError, match='throughput target'):
        runner.check_qualification(cfg, report, qualification)

    report.write_text(json.dumps({**pins, 'target_met': True}))
    cfg['performance_receipt_sha256'] = runner.sha256(report)
    assert runner.check_qualification(cfg, report, qualification) == {'variant': 'openhex-v1-native-graph'}
