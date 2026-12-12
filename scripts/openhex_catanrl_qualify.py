"""Run the v2 CatanRL health, trace parity and throughput qualification."""

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from catan_ai.engine import BACKEND  # noqa: E402
from scripts.artifact_guard import refuse_existing, sha256  # noqa: E402
from scripts.openhex_arena import _write, run  # noqa: E402
from tools.openhex.arena import (  # noqa: E402
    STRICT_ENV, _pin_economic_binding, check_artifacts, load_config, resolve_workers,
    source_revision, verify_inventory,
)

CONFIG = ROOT / 'experiments/openhex-catanrl-qualification-v2.json'


def inspect_arm(receipt, config, config_sha, source, workers):
    if (receipt['config'] != config or receipt['config_sha256'] != config_sha
            or receipt['source'] != source or receipt['engine_backend'] != 'cython'
            or receipt['workers'] != workers or receipt['shard'] != [0, 1]):
        raise ValueError('qualification receipt does not match its producer and declaration')
    rows = verify_inventory(receipt, receipt['matchup']['name'])
    health = config['health']
    for field in ('unhealthy', 'truncated', 'rejected_actions'):
        if receipt[field] > health[f'max_{field}']:
            return rows, False
    poll = receipt['external_poll_ms']['poll_ms']['p95']
    decision = receipt['think_ms_ours']['p95']
    return rows, (poll is not None and poll <= health['max_external_poll_p95_ms']
                  and decision is not None and decision <= health['max_our_decision_p95_ms'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    report_path = args.out / 'qualification.json'
    refuse_existing(report_path)
    config, config_sha = load_config(args.config)
    source = source_revision()
    if BACKEND != 'cython' or source['dirty']:
        raise SystemExit('qualification requires a clean Cython producer')
    workers = resolve_workers(config['budget']['workers'])
    artifacts = check_artifacts(config)
    economic = _pin_economic_binding()
    if economic['python_checkpoint_sha256'] != config['economic_sha256']:
        raise SystemExit('unexpected economic checkpoint')

    os.environ[STRICT_ENV] = '1'
    start = perf_counter()
    rc = run(args.config, args.out, workers, (0, 1), None, True)
    elapsed = perf_counter() - start
    if check_artifacts(config) != artifacts or _pin_economic_binding() != economic or source_revision() != source:
        raise SystemExit('qualification inputs changed')
    arms, traces = {}, {}
    for name in ('full', 'tight'):
        path = args.out / f'{name}.json'
        receipt = json.loads(path.read_bytes())
        rows, healthy = inspect_arm(receipt, config, config_sha, source, workers)
        arms[name] = {'receipt_sha256': sha256(path), 'health_pass': healthy,
                      'elapsed_s': receipt['elapsed_s']}
        traces[name] = {(row['seed'], row['rotation']):
                        (row['action_trace_sha256'], row['winner_position']) for row in rows}

    matches = sum(result == traces['tight'].get(key) for key, result in traces['full'].items())
    trace_fraction = matches / len(traces['full'])
    ratio = arms['full']['elapsed_s'] / arms['tight']['elapsed_s']
    full_pass = arms['full']['health_pass'] and elapsed <= config['budget']['total_wall_seconds']
    tight_pass = (full_pass and arms['tight']['health_pass']
                  and trace_fraction >= config['required_trace_fraction']
                  and ratio >= config['minimum_tight_throughput_ratio'])
    selected = 'tight' if tight_pass else 'full' if full_pass else None
    report = {'source': source, 'config_sha256': config_sha, 'workers': workers,
              'wall_seconds': elapsed, 'arena_exit_code': rc, 'arms': arms,
              'artifacts': artifacts, 'economic': economic,
              'matched_traces': matches, 'trace_fraction': trace_fraction,
              'tight_throughput_ratio': ratio, 'selected_arm': selected}
    _write(report_path, report)
    print(json.dumps(report, indent=2))
    return int(selected is None)


if __name__ == '__main__':
    sys.exit(main())
