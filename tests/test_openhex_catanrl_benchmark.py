"""The v2 benchmark must be tied to its fresh, qualified comparator."""

from hashlib import sha256
import json

import pytest

from scripts import openhex_catanrl_benchmark as benchmark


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
