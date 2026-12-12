"""Run and seal the fresh paired T9 versus production catanrl arena benchmark."""

import argparse
from hashlib import sha256 as digest
import json
import os
from pathlib import Path
from statistics import NormalDist
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from catan_ai.engine import BACKEND  # noqa: E402
from scripts.artifact_guard import refuse_existing, sha256  # noqa: E402
from scripts.openhex_arena import _write, run  # noqa: E402
from tools.openhex import catanrl  # noqa: E402
from tools.openhex.arena import (  # noqa: E402
    STRICT_ENV, _pin_economic_binding, check_artifacts, load_config, pair, parse_seat, resolve_workers, source_revision, verify_inventory,
)

CONFIG = ROOT / 'experiments/openhex-catanrl-paired-v1.json'
HEALTH_RECEIPT = ROOT / 'runs/openhex-catanrl-compatibility-v1/t9-vs-openhex-v1.json'


def check_compatibility_receipt(path, expected_sha):
    raw = path.read_bytes()
    if digest(raw).hexdigest() != expected_sha:
        raise SystemExit('the compatibility receipt does not match the declaration')
    receipt = json.loads(raw)
    rows = verify_inventory(receipt, 'compatibility receipt')
    if (len(rows) != 256 or receipt['unhealthy'] or receipt['truncated'] or receipt['rejected_actions']
            or receipt['engine_backend'] != 'cython' or receipt['source']['dirty']):
        raise SystemExit('the compatibility receipt failed its health conditions')
    return receipt['catanrl']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--compatibility-receipt', type=Path, default=HEALTH_RECEIPT)
    args = parser.parse_args()
    report_path = args.out / 'paired-report.json'
    refuse_existing(report_path)
    config, config_sha = load_config(CONFIG)
    source = source_revision()
    if config['status'] != 'ready' or BACKEND != 'cython' or source['dirty']:
        raise SystemExit('a ready declaration and clean Cython producer are required')
    comparator = check_compatibility_receipt(args.compatibility_receipt, config['compatibility_receipt_sha256'])
    for spec, pin in comparator.items():
        if catanrl.identity(ROOT / 'runs/external/catanrl', parse_seat(spec)['arg']) != pin:
            raise SystemExit('the installed comparator differs from the health-verified build')
    economic = _pin_economic_binding()
    if economic['python_checkpoint_sha256'] != config['economic_sha256']:
        raise SystemExit('the economic checkpoint differs from the declared release')
    artifacts = check_artifacts(config)
    os.environ[STRICT_ENV] = '1'
    workers = resolve_workers(config['budget']['workers'])
    start = perf_counter()
    rc = run(CONFIG, args.out, workers, (0, 1), None, True)
    elapsed = perf_counter() - start
    if check_artifacts(config) != artifacts or _pin_economic_binding() != economic or source_revision() != source:
        raise SystemExit('the producer or pinned weights changed during the benchmark')
    report = {'config_sha256': config_sha, 'source': source, 'economic': economic, 'artifacts': artifacts,
              'wall_seconds': elapsed, 'arena_exit_code': rc, 'arms': {}}
    receipts = {}
    limits = config['health']
    healthy = elapsed <= config['budget']['total_wall_seconds']
    for matchup in config['matchups']:
        name = matchup['name']
        path = args.out / f'{name}.json'
        before = sha256(path)
        receipt = json.loads(path.read_text())
        if before != sha256(path) or receipt['config_sha256'] != config_sha or receipt['source'] != source:
            raise SystemExit(f'{name}: unexpected producer, declaration or altered receipt')
        if receipt['catanrl'] != comparator:
            raise SystemExit(f'{name}: comparator differs from the health-verified build')
        verify_inventory(receipt, name)
        receipts[name] = receipt
        poll = receipt['external_poll_ms']['poll_ms']['p95']
        think = receipt['think_ms_ours']['p95']
        checks = {key: receipt[key] <= limits[f'max_{key}']
                  for key in ('unhealthy', 'truncated', 'rejected_actions')}
        checks.update(poll_latency=poll is not None and poll <= limits['max_external_poll_p95_ms'],
                      decision_latency=think is not None and think <= limits['max_our_decision_p95_ms'])
        healthy &= all(checks.values())
        report['arms'][name] = {'receipt_sha256': before, 'checks': checks, 'candidate': receipt['candidate'],
                                'p95_external_poll_ms': poll, 'p95_decision_ms': think}
    report['health'] = 'PASS' if healthy else 'HOLD'
    if healthy:
        report['comparison'] = pair(receipts['prod'], receipts['t9'])
        paired = report['comparison']['paired']
        radius = NormalDist().inv_cdf(.975) * paired['se_floored']
        paired['ci95'] = [max(-1., paired['point'] - radius), min(1., paired['point'] + radius)]
    _write(report_path, report)
    print(json.dumps(report, indent=2))
    return int(not healthy)


if __name__ == '__main__':
    sys.exit(main())
