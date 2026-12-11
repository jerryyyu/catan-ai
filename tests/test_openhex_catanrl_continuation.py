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


def test_binder_publishes_only_matching_ultra_evidence(tmp_path, monkeypatch):
    from scripts import openhex_catanrl_bind_continuation as binder

    stage = tmp_path / 'qualification'
    (stage / 'candidate').mkdir(parents=True)
    raw = stage / 'candidate/shard-00000.receipt.json'
    raw.write_text('sealed candidate')
    perf_path = stage / 'perf.json'
    graph = {'binary_sha256': 'kernel'}
    candidate = tmp_path / 'candidate.json'
    candidate.write_text(json.dumps({'variant': 'openhex-v1-native-graph', 'graph_kernel': graph,
                                     'workers': 30, 'seeds': [300, 256]}))
    template = tmp_path / 'draft.json'
    template.write_text(json.dumps({'variant': 'openhex-v1-native-graph', 'graph_kernel': graph,
                                    'workers': 30, 'status': 'draft',
                                    'qualification': {'require_performance_target': True},
                                    'qualification_receipt_sha256': 'UNBOUND',
                                    'performance_receipt_sha256': 'UNBOUND'}))
    output = tmp_path / 'ready.json'
    result = {'workers': 30, 'identical_games': 256, 'target_met': True,
              'candidate': {'receipt_sha256': binder.sha256(raw)}}
    monkeypatch.setattr(binder, 'compare', lambda *_: result)
    perf_path.write_text(json.dumps({**result, 'workers': 10}))
    with pytest.raises(ValueError, match='full-width Ultra'):
        binder.bind(template, tmp_path / 'ref.json', candidate, stage, output)
    assert not output.exists()

    perf_path.write_text(json.dumps(result))
    ready = binder.bind(template, tmp_path / 'ref.json', candidate, stage, output)
    assert ready['status'] == 'ready'
    assert ready['performance_receipt_sha256'] == binder.sha256(perf_path)
    assert ready['qualification_receipt_sha256'] == binder.sha256(raw)
