"""Verify the frozen readout experiment's final paired receipts."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from catan_ai.search_eval import summarize  # noqa: E402
from jsettlers_paired import pair  # noqa: E402


def read(path):
    return json.loads(path.read_bytes())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def internal(run, name, weights):
    result = read(run / f'{name}.json')
    declaration = read(ROOT / f'experiments/{name}.json')
    if result['config'] != declaration or result['checkpoint']['readout']['sha256'] != weights:
        raise ValueError(f'{name}: declaration or weights mismatch')
    recomputed = summarize(declaration, result['games'])
    if recomputed != result['summary']:
        raise ValueError(f'{name}: paired summary does not reproduce from individual matches')
    return recomputed


def external(run, name, weights=None):
    path = run / name / 'receipt.json'
    result = read(path)
    declaration = ROOT / f'experiments/{name}.json'
    if result['config'] != read(declaration) or result['config_sha256'] != sha256(declaration):
        raise ValueError(f'{name}: declaration mismatch')
    if result['source_dirty'] or result['elapsed_sec'] > result['config']['compute_budget_seconds']:
        raise ValueError(f'{name}: source or compute budget mismatch')
    if len(result['shards']) != result['config']['shards']:
        raise ValueError(f'{name}: wrong shard count')
    for shard in result['shards']:
        receipt = path.parent / f'shard-{shard["index"]}' / 'receipt.json'
        if sha256(receipt) != shard['receipt_sha256']:
            raise ValueError(f'{name}: {receipt} does not match merged receipt')
        if weights and read(receipt)['bridge']['readout']['sha256'] != weights:
            raise ValueError(f'{name}: {receipt} used different weights')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', required=True, type=Path)
    parser.add_argument('--artifact', required=True, type=Path)
    args = parser.parse_args()
    run, model = args.runs, args.artifact
    weights = read(model / 'DONE.json')['weights_sha256']
    if sha256(model / 'readout.pt') != weights:
        raise ValueError('weights do not match the fit receipt')
    width = internal(run, 'unified-width-dev-v1', weights)
    selected = 8 if width['pass'] else 4
    selection = read(run / 'unified-strength-selection-v1.json')
    if (selected != selection['width'] or weights != selection['weights_sha256']
            or sha256(run / 'unified-width-dev-v1.json') != selection['width_receipt_sha256']):
        raise ValueError('width choice does not reproduce')
    name = f'unified-t9-dev-{selected}-v1'
    self_result = internal(run, name, weights)
    execution = read(run / f'{name}.execution.json')
    self_config = ROOT / f'experiments/{name}.json'
    if (execution['elapsed_seconds'] > read(self_config)['compute_budget_seconds']
            or execution['config_sha256'] != sha256(self_config)
            or execution['weights_sha256'] != weights or execution['rc']):
        raise ValueError('internal execution violates the declaration')
    control = external(run, 'jsettlers-unified-dev-t9-v1')
    candidate = external(run, f'jsettlers-unified-dev-{selected}-v1', weights)
    if control['source_revision'] != candidate['source_revision'] or control['source_revision'] != execution['source_revision']:
        raise ValueError('self-play and external receipts used different revisions')
    computed = pair(candidate, control, .05, expect_games=1024, point_bar=.02)
    sealed = read(run / 'unified-jsettlers-paired-v1.json')
    if any(sealed[key] != value for key, value in computed.items()):
        raise ValueError('external paired summary does not reproduce')
    print(json.dumps({
        'weights_sha256': weights, 'width_selected': selected,
        'width_lift': width['panels']['self_t9']['paired_win_lift'], 'width_pass': width['pass'],
        'self_lift': self_result['panels']['self_t9']['paired_win_lift'], 'self_pass': self_result['pass'],
        'external_lift': computed.get('mean_diff'), 'external_ci95': computed.get('ci95'),
        'external_pass': computed['dev_pass'], 'pass': self_result['pass'] and computed['dev_pass'],
    }, indent=2))


if __name__ == '__main__':
    main()
