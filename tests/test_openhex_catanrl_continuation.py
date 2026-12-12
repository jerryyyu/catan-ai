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


@pytest.mark.parametrize(('fused_passes', 'selected'), [(True, 'fused'), (False, 'graph')])
def test_binder_selects_fastest_passing_variant(tmp_path, monkeypatch, fused_passes, selected):
    from scripts import openhex_catanrl_bind_continuation as binder

    stage = tmp_path / 'qualification'
    template = tmp_path / 'draft.json'
    template.write_text(json.dumps({'variant': 'UNBOUND', 'workers': 30, 'status': 'draft',
                                    'qualification': {'require_performance_target': True},
                                    'qualification_receipt_sha256': 'UNBOUND',
                                    'performance_receipt_sha256': 'UNBOUND'}))
    output = tmp_path / 'ready.json'
    configs, hashes, expected = {}, {}, {}
    for name, variant in binder.ARMS.items():
        configs[name] = tmp_path / f'{name}.json'
        cfg = {'variant': variant, 'workers': 30, 'seeds': [300, 256]}
        if name != 'ref':
            cfg.update(local_critic_sha256='fixture', graph_kernel={'binary_sha256': 'graph'},
                       comparison={'required_equal_replays': True, 'target_games_per_minute_ratio': 1.05})
        if name == 'fused':
            cfg['residual_kernel'] = {'binary_sha256': 'residual'}
        configs[name].write_text(json.dumps(cfg))
        raw = stage / name / 'shard-00000.receipt.json'
        raw.parent.mkdir(parents=True)
        raw.write_text(name)
        hashes[name] = binder.sha256(raw)

    ref = {'receipt_sha256': hashes['ref'], 'games_per_minute': 400}
    graph = {'receipt_sha256': hashes['graph'], 'games_per_minute': 450}
    fused = {'receipt_sha256': hashes['fused'], 'games_per_minute': 500}
    common = {'workers': 30, 'games_per_arm': 256, 'identical_games': 256,
              'target_met': True, 'health_passed': True, 'parity_passed': True}
    expected['graph'] = {**common, 'reference': ref, 'candidate': graph}
    expected['fused'] = {**common, 'reference': graph, 'candidate': fused,
                         'target_met': fused_passes, 'parity_passed': fused_passes}
    graph_path = stage / 'perf-graph.json'
    graph_path.write_text(json.dumps(expected['graph']))
    residual_path = stage / 'perf-fused-vs-graph.json'
    residual_path.write_text(json.dumps({**expected['fused'], 'workers': 10}))

    def compare(_ref_config, reference, _candidate_config, candidate):
        assert reference.name == ('ref' if candidate.name == 'graph' else 'graph')
        return expected[candidate.name]

    monkeypatch.setattr(binder, 'compare', compare)
    with pytest.raises(ValueError, match='does not match the sealed qualification receipts'):
        binder.bind(template, configs, stage, output)
    assert not output.exists()
    assert not (stage / 'perf-fused.json').exists()

    residual_path.write_text(json.dumps(expected['fused']))
    ready = binder.bind(template, configs, stage, output)
    assert ready['status'] == 'ready'
    assert ready['qualification_arm'] == selected
    assert ready['variant'] == binder.ARMS[selected]
    assert ready['performance_receipt_sha256'] == binder.sha256(stage / f'perf-{selected}.json')
    assert ready['qualification_receipt_sha256'] == hashes[selected]
    assert ('residual_kernel' in ready) == (selected == 'fused')
    if selected == 'fused':
        composed = json.loads((stage / 'perf-fused.json').read_bytes())
        assert composed['reference'] == ref
        assert composed['candidate'] == fused
        assert composed['throughput_ratio'] == 1.25
        assert composed['verified_edges'] == {
            'baseline_to_graph': binder.sha256(graph_path),
            'graph_to_fused': binder.sha256(residual_path),
        }
        assert binder.bind(template, configs, stage, tmp_path / 'another-ready.json') == ready
    else:
        assert not (stage / 'perf-fused.json').exists()
