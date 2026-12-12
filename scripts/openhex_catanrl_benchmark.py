"""Run and seal the fresh paired T9 versus production catanrl arena benchmark."""

import argparse
from hashlib import sha256 as digest
import json
import os
from pathlib import Path
from statistics import NormalDist
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from catan_ai.engine import BACKEND  # noqa: E402
from scripts.artifact_guard import publish, refuse_existing, sha256  # noqa: E402
from scripts.openhex_arena import _write, run  # noqa: E402
from scripts.openhex_catanrl_qualify import CONFIG as QUALIFICATION_CONFIG, inspect_arm  # noqa: E402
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


def check_v2_qualification(path, paired_config, qualification_sha, expected_receipt_sha,
                           qualification_config=QUALIFICATION_CONFIG):
    raw = path.read_bytes()
    if digest(raw).hexdigest() != qualification_sha:
        raise SystemExit('the v2 qualification summary does not match the paired declaration')
    qualification = json.loads(raw)
    config, config_sha = load_config(qualification_config)
    qualification_start, qualification_count = config['seeds']
    paired_start, paired_count = paired_config['seeds']
    if (paired_start < qualification_start + qualification_count
            and qualification_start < paired_start + paired_count):
        raise SystemExit('paired benchmark seed block overlaps the qualification')
    if (qualification['config_sha256'] != config_sha or qualification['source']['dirty']
            or qualification['wall_seconds'] > config['budget']['total_wall_seconds']):
        raise SystemExit('the v2 qualification summary failed its producer or budget conditions')

    receipts = {}
    healthy = {}
    traces = {}
    for name, variant in (('full', 'openhex-v2'), ('tight', 'openhex-v2-tight-batch')):
        arm = qualification['arms'][name]
        raw_arm = (path.parent / f'{name}.json').read_bytes()
        if digest(raw_arm).hexdigest() != arm['receipt_sha256']:
            raise SystemExit(f'{name}: qualification arm receipt changed')
        receipt = json.loads(raw_arm)
        rows, health_pass = inspect_arm(receipt, config, config_sha, qualification['source'],
                                        qualification['workers'])
        spec = f'{catanrl.SEAT_SPEC}:{variant}'
        if (set(receipt['catanrl']) != {spec} or receipt['matchup']['name'] != name
                or receipt['catanrl'][spec]['variant'] != variant
                or health_pass != arm['health_pass'] or receipt['elapsed_s'] != arm['elapsed_s']):
            raise SystemExit(f'{name}: qualification arm differs from its summary')
        receipts[name] = receipt
        healthy[name] = health_pass
        traces[name] = [(row['action_trace_sha256'], row['winner_position']) for row in rows]

    full_pin = next(iter(receipts['full']['catanrl'].values()))
    tight_pin = next(iter(receipts['tight']['catanrl'].values()))
    variant_fields = {'variant', 'local_critic_sha256'}
    if (full_pin.get('local_critic_sha256') is not None
            or tight_pin.get('local_critic_sha256') not in (None, catanrl.LOCAL_CRITIC_SHA256)
            or {k: v for k, v in full_pin.items() if k not in variant_fields} != {
                k: v for k, v in tight_pin.items() if k not in variant_fields}):
        raise SystemExit('v2 qualification arms used different comparator builds')
    fraction = sum(a == b for a, b in zip(traces['full'], traces['tight'], strict=True)) / len(traces['full'])
    ratio = receipts['full']['elapsed_s'] / receipts['tight']['elapsed_s']
    tight_pass = (healthy['full'] and healthy['tight'] and fraction >= config['required_trace_fraction']
                  and ratio >= config['minimum_tight_throughput_ratio'])
    selected = 'tight' if tight_pass else 'full' if healthy['full'] else None
    if (selected is None or qualification['selected_arm'] != selected
            or qualification['trace_fraction'] != fraction or qualification['tight_throughput_ratio'] != ratio
            or qualification['arms'][selected]['receipt_sha256'] != expected_receipt_sha):
        raise SystemExit('the v2 qualification selected arm does not match the paired declaration')
    return receipts[selected]['catanrl']


def bind_current_benchmark(draft, qualification_config, qualification_report, out):
    """Bind the current-policy draft to a qualifying run of its exact declared design."""
    refuse_existing(out)
    config, _ = load_config(draft)
    pin_keys = ('qualification_report_sha256', 'compatibility_receipt_sha256')
    if (config.get('status') != 'draft' or not config.get('serving_main')
            or any(config.get(key) != 'UNBOUND' for key in pin_keys)):
        raise ValueError('expected an unbound current-production benchmark draft')
    declared, _ = load_config(ROOT / config['qualification_config'])
    setup, setup_sha = load_config(qualification_config)
    if (declared.get('status') != 'draft' or setup != dict(declared, status='ready')
            or setup.get('serving_main') != config['serving_main']):
        raise ValueError('the qualification launch changed the declared design')

    raw = qualification_report.read_bytes()
    report = json.loads(raw)
    source = report['source']
    if (report['selected_arm'] != 'tight' or report['workers'] != setup['budget']['workers']
            or report['config_sha256'] != setup_sha
            or report['economic']['python_checkpoint_sha256'] != config['economic_sha256']
            or source != source_revision() or source['dirty']):
        raise ValueError('qualification did not pass under the pinned source, worker count and economic checkpoint')
    policy_delta = subprocess.run(
        ['git', 'diff', '--quiet', config['serving_main'], source['head'], '--', 'src/catan_ai', 'checkpoints'],
        cwd=ROOT, check=False,
    )
    if policy_delta.returncode:
        raise ValueError('qualification source changes the production policy tree or checkpoint bindings')

    summary_sha = digest(raw).hexdigest()
    arm_sha = report['arms']['tight']['receipt_sha256']
    comparator = check_v2_qualification(qualification_report, config, summary_sha, arm_sha, qualification_config)
    if any(pin.get('local_critic_sha256') != catanrl.LOCAL_CRITIC_SHA256 for pin in comparator.values()):
        raise ValueError('qualification lacks the clean local-critic identity')
    if (sha256(qualification_config) != setup_sha or sha256(qualification_report) != summary_sha
            or source_revision() != source):
        raise ValueError('qualification inputs changed during binding')
    config.update(status='ready', qualification_report_sha256=summary_sha, compatibility_receipt_sha256=arm_sha,
                  required_producer_head=source['head'])
    publish(out, lambda path: path.write_text(json.dumps(config, indent=2) + '\n'))
    return config


def check_required_head(config, source):
    if config.get('serving_main') and config.get('required_producer_head') != source['head']:
        raise SystemExit('current-production benchmark must use its qualification-bound source')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--qualification-report', type=Path)
    parser.add_argument('--bind-qualification', action='store_true', help='seal a ready config at --out without running games')
    parser.add_argument('--qualification-config', type=Path, default=QUALIFICATION_CONFIG)
    parser.add_argument('--compatibility-receipt', type=Path, default=HEALTH_RECEIPT)
    args = parser.parse_args()
    if args.bind_qualification:
        if args.qualification_report is None:
            parser.error('--bind-qualification requires --qualification-report')
        bind_current_benchmark(args.config, args.qualification_config, args.qualification_report, args.out)
        return 0
    report_path = args.out / 'paired-report.json'
    refuse_existing(report_path)
    config, config_sha = load_config(args.config)
    source = source_revision()
    if config['status'] != 'ready' or BACKEND != 'cython' or source['dirty']:
        raise SystemExit('a ready declaration and clean Cython producer are required')
    check_required_head(config, source)
    qualification_sha = config.get('qualification_report_sha256')
    if qualification_sha:
        if args.qualification_report is None:
            parser.error('the v2 comparator requires --qualification-report')
        comparator = check_v2_qualification(args.qualification_report, config, qualification_sha,
                                            config['compatibility_receipt_sha256'], args.qualification_config)
    else:
        comparator = check_compatibility_receipt(args.compatibility_receipt, config['compatibility_receipt_sha256'])
    for matchup in config['matchups']:
        if set(matchup['opponents']) != comparator.keys():
            raise SystemExit(f"{matchup['name']}: opponents differ from the qualified comparator")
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
    rc = run(args.config, args.out, workers, (0, 1), None, True)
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
