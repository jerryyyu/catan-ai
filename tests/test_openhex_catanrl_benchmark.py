"""The v2 benchmark must be tied to its fresh, qualified comparator."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import openhex_catanrl_benchmark as benchmark  # noqa: E402


@pytest.mark.parametrize('local_pin', [None, benchmark.catanrl.LOCAL_CRITIC_SHA256, 'unqualified'])
def test_v2_admission_recomputes_selection_and_rejects_overlapping_boards(tmp_path, monkeypatch, local_pin):
    config = {
        'seeds': [1000000, 64],
        'budget': {'total_wall_seconds': 100},
        'required_trace_fraction': 1.0,
        'minimum_tight_throughput_ratio': 1.2,
    }
    monkeypatch.setattr(benchmark, 'load_config', lambda path: (config, 'qual-config'))
    monkeypatch.setattr(benchmark, 'inspect_arm',
                        lambda receipt, *args: (receipt['rows'], receipt['healthy']))
    source = {'head': 'c' * 40, 'dirty': False}

    def write(name, raw):
        path = tmp_path / f'{name}.json'
        data = json.dumps(raw).encode()
        path.write_bytes(data)
        return path, sha256(data).hexdigest()

    arms = {}
    for name, variant, elapsed in (('full', 'openhex-v2', 30), ('tight', 'openhex-v2-tight-batch', 20)):
        spec = f'{benchmark.catanrl.SEAT_SPEC}:{variant}'
        identity = {'variant': variant, 'native_sha256': 'native'}
        if name == 'tight' and local_pin is not None:
            identity['local_critic_sha256'] = local_pin
        _, digest = write(name, {
            'matchup': {'name': name},
            'rows': [{'action_trace_sha256': 'trace', 'winner_position': 0}],
            'healthy': True,
            'elapsed_s': elapsed,
            'catanrl': {spec: identity},
        })
        arms[name] = {'receipt_sha256': digest, 'elapsed_s': elapsed, 'health_pass': True}
    report = {'config_sha256': 'qual-config', 'source': source, 'workers': 10, 'wall_seconds': 51,
              'trace_fraction': 1.0, 'tight_throughput_ratio': 1.5, 'arms': arms, 'selected_arm': 'tight'}
    path, digest = write('qualification', report)
    receipt_sha = arms['tight']['receipt_sha256']
    paired = {'seeds': [1000064, 256]}
    if local_pin == 'unqualified':
        with pytest.raises(SystemExit, match='different comparator builds'):
            benchmark.check_v2_qualification(path, paired, digest, receipt_sha)
        return
    assert set(benchmark.check_v2_qualification(path, paired, digest, receipt_sha)) == {
        f'{benchmark.catanrl.SEAT_SPEC}:openhex-v2-tight-batch',
    }

    with pytest.raises(SystemExit, match='overlaps'):
        benchmark.check_v2_qualification(path, {'seeds': [1000063, 256]}, digest, receipt_sha)

    path, digest = write('qualification', {**report, 'selected_arm': 'full'})
    with pytest.raises(SystemExit, match='selected arm'):
        benchmark.check_v2_qualification(path, paired, digest, receipt_sha)

    path, digest = write('qualification', report)
    (tmp_path / 'full.json').write_text('{}')
    with pytest.raises(SystemExit, match='arm receipt changed'):
        benchmark.check_v2_qualification(path, paired, digest, receipt_sha)


def test_current_benchmark_binds_only_the_clean_qualification(tmp_path, monkeypatch):
    exams = benchmark.ROOT / 'experiments'
    paired, _ = benchmark.load_config(exams / 'openhex-catanrl-paired-v2-post-146.json')
    qualifier, _ = benchmark.load_config(benchmark.ROOT / paired['qualification_config'])
    source = {'head': benchmark.source_revision()['head'], 'dirty': False}
    # Actions checks out a shallow merge revision, so use that local Git object.
    qualifier_draft = tmp_path / 'qualification-draft.json'
    qualifier['serving_main'] = source['head']
    qualifier_draft.write_text(json.dumps(qualifier))
    draft = tmp_path / 'paired-draft.json'
    paired.update(serving_main=source['head'], qualification_config=str(qualifier_draft))
    draft.write_text(json.dumps(paired))
    launch = tmp_path / 'qualification-config.json'
    launch.write_text(json.dumps(dict(qualifier, status='ready')))
    _, launch_pin = benchmark.load_config(launch)
    monkeypatch.setattr(benchmark, 'source_revision', lambda: source)
    report = tmp_path / 'qualification.json'
    arm_pin = 'a' * 64
    report.write_text(json.dumps({
        'source': source, 'config_sha256': launch_pin, 'selected_arm': 'tight',
        'workers': qualifier['budget']['workers'],
        'economic': {'python_checkpoint_sha256': paired['economic_sha256']},
        'arms': {'tight': {'receipt_sha256': arm_pin}},
    }))
    summary_pin = sha256(report.read_bytes()).hexdigest()
    comparator = {'local_critic_sha256': benchmark.catanrl.LOCAL_CRITIC_SHA256}

    def qualify(path, cfg, digest, arm, setup):
        assert (path, cfg, digest, arm, setup) == (report, paired, summary_pin, arm_pin, launch)
        return {f'{benchmark.catanrl.SEAT_SPEC}:openhex-v2-tight-batch': comparator}

    monkeypatch.setattr(benchmark, 'check_v2_qualification', qualify)
    result = tmp_path / 'ready.json'
    config = benchmark.bind_current_benchmark(draft, launch, report, result)
    assert config == dict(paired, status='ready', qualification_report_sha256=summary_pin,
                          compatibility_receipt_sha256=arm_pin, required_producer_head=source['head'])
    assert json.loads(result.read_bytes()) == config
    benchmark.check_required_head(config, source)
    with pytest.raises(SystemExit, match='qualification-bound source'):
        benchmark.check_required_head(config, {'head': 'f' * 40, 'dirty': False})
    with pytest.raises(FileExistsError):
        benchmark.bind_current_benchmark(draft, launch, report, result)

    legacy_out = tmp_path / 'legacy.json'
    comparator.clear()
    with pytest.raises(ValueError, match='lacks the clean local-critic identity'):
        benchmark.bind_current_benchmark(draft, launch, report, legacy_out)
    assert not legacy_out.exists()
    launch.write_text(json.dumps(dict(qualifier, status='ready', seeds=[9999999, 64])))
    with pytest.raises(ValueError, match='changed the declared design'):
        benchmark.bind_current_benchmark(draft, launch, report, legacy_out)
    assert not legacy_out.exists()
