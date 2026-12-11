"""Bind one offline-passing T13 arm and run the predeclared OpenHex screen."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from catan_ai.engine import BACKEND  # noqa: E402
from catan_ai.unified_t13_policy import ARMS, PREFIX  # noqa: E402
from scripts.artifact_guard import publish  # noqa: E402
from tools.openhex.arena import admit, check_power, run_matchup, source_revision, validate_config, verdict  # noqa: E402

from gate_t13_graph import pick  # noqa: E402
from train_value_v2 import file_sha256  # noqa: E402


def read(path):
    return json.loads(path.read_text())


def selection(config, offline, latency):
    """Resolve the single candidate without inspecting fresh screen games."""
    gates = offline['offline']
    bars = config['offline']
    graph = gates['graph_top4']
    graph_pass = graph['difference'] >= bars['graph_top4_point_min'] and graph['lcb'] > bars['graph_top4_paired_lcb_min']
    for arm in ('graph', 'flat'):
        value = gates['values'][arm]['lcb']
        timing = latency['summary'][arm]
        if (value > bars['auc_paired_lcb_min'] and timing['p95'] <= bars['max_p95_decision_seconds']
                and timing['work']['unified_picks'] > 0 and (arm == 'flat' or graph_pass)):
            return arm
    return None


def _write(path, data):
    publish(path, lambda tmp: tmp.write_text(json.dumps(data, indent=2) + '\n'))


def verify_offline_inventory(directory, declaration, offline):
    if offline['t13_done_sha256'] != declaration['t13_done_sha256']:
        raise ValueError('offline comparison does not bind T13')
    test_shards = (declaration['test'][1] + 4999) // 5000
    inventory = {f'test-{index:04d}.npz' for index in range(test_shards)}
    if set(offline['shards']) != inventory:
        raise ValueError('offline prediction inventory is incomplete')
    for name, sha in offline['shards'].items():
        if file_sha256(directory / name) != sha:
            raise ValueError(f'{name}: sealed offline predictions changed')


def strength_verdict(bound, receipts):
    final = verdict(bound, receipts)
    check = final['gates']['F1']
    healthy = all(row['truncated'] == row['rejected_actions'] == row['unhealthy'] == 0 for row in receipts.values())
    check['checks']['both_matchups_healthy'] = healthy
    check['pass'] = check['pass'] and healthy
    final['verdict'] = 'PASS' if check['pass'] else 'FAIL'
    return final


def bind_screen(template, selection_record, checkpoint_sha):
    candidate = 'ours:' + PREFIX + selection_record['arm']
    control = template['control']
    seats = [control] * 3
    matchups = [
        {'name': 'unified-t13', 'candidate': candidate, 'opponents': seats},
        {'name': 'p1-et', 'candidate': control, 'opponents': seats},
    ]
    return dict(template, status='ready', matchups=matchups,
                selection={**selection_record, 'checkpoint_sha256': checkpoint_sha})


def run(args):
    if BACKEND != 'cython':
        raise ValueError('run the comparison through scripts/cython_run.py')
    template = read(args.screen)
    validate_config(template)
    if template['status'] != 'predeclared':
        raise ValueError('launch only from the frozen screen declaration')
    declaration_path = ROOT / template['model']
    declaration = read(declaration_path)
    declaration_sha = file_sha256(declaration_path)
    offline_path, latency_path = args.offline / 'DONE.json', args.latency
    offline, latency = read(offline_path), read(latency_path)
    arms = {arm: pick(getattr(args, arm), arm, declaration, declaration_sha) for arm in ARMS}
    digests = {arm: receipt['checkpoint_sha256'] for arm, (receipt, _) in arms.items()}
    if (offline['declaration_sha256'] != declaration_sha or latency['declaration_sha256'] != declaration_sha
            or offline['arms'] != digests or latency['models'] != digests):
        raise ValueError('offline and latency receipts must bind the same evaluated checkpoints')
    verify_offline_inventory(args.offline, declaration, offline)

    arm = selection(declaration, offline, latency)
    selection_record = {'arm': arm, 'screen_declaration_sha256': file_sha256(args.screen),
                        'offline_sha256': file_sha256(offline_path), 'latency_sha256': file_sha256(latency_path)}
    check_power(template)
    if arm is None:
        args.output.mkdir(parents=True, exist_ok=False)
        _write(args.output / 'verdict.json', {**selection_record, 'verdict': 'NO_OFFLINE_PASS'})
        return

    identity = source_revision()
    if not identity['head'] or identity['dirty']:
        raise ValueError('an arena screen needs a clean committed checkout')
    checkpoint = arms[arm][1]
    candidate = 'ours:' + PREFIX + arm
    bound = bind_screen(template, selection_record, digests[arm])
    validate_config(bound)
    os.environ['CATAN_UNIFIED_T13_MODEL'] = str(checkpoint.resolve())
    os.environ['CATAN_UNIFIED_T13_SHA256'] = digests[arm]
    admission = admit(bound)
    loaded = admission['policies'][candidate]['unified_t13']
    if (loaded['sha256'], loaded['arm'], loaded['declaration_sha256']) != (digests[arm], arm, declaration_sha):
        raise ValueError('arena admitted weights different from the screened model')
    args.output.mkdir(parents=True, exist_ok=False)
    config_path = args.output / 'config.json'
    _write(config_path, bound)
    config_sha = file_sha256(config_path)
    receipts = {}
    for matchup in bound['matchups']:
        receipt = run_matchup(bound, config_sha, matchup, workers=template['workers'], admission=admission)
        if receipt['source'] != identity or admit(bound) != admission:
            raise ValueError('policy identity changed during an arena matchup')
        name = matchup['name']
        _write(args.output / f'{name}.json', receipt)
        receipts[name] = receipt
    final = strength_verdict(bound, receipts)
    final['receipt_sha256'] = {name: file_sha256(args.output / f'{name}.json') for name in receipts}
    _write(args.output / 'verdict.json', final)
    print(json.dumps(final, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('flat', 'graph', 'offline', 'latency', 'screen', 'output'):
        parser.add_argument(f'--{field}', type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
