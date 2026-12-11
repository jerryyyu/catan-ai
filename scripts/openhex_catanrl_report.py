"""Report the declared external-field diagnostic from a complete, verified arena receipt."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from random import Random
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from scripts.artifact_guard import publish, refuse_existing, sha256  # noqa: E402
from tools.openhex.arena import external_poll_summary, load_config, verify_inventory  # noqa: E402


DECLARATION = ROOT / 'experiments/openhex-catanrl-calibration-v1.json'


def report(path: Path) -> dict:
    config, config_sha = load_config(DECLARATION)
    receipt_sha = sha256(path)
    receipt = json.loads(path.read_text())
    if sha256(path) != receipt_sha:
        raise ValueError('arena receipt changed while it was being read')
    if (receipt.get('config') != config or receipt.get('config_sha256') != config_sha
            or receipt.get('matchup') != config['matchups'][0] or receipt.get('shard') != [0, 1]):
        raise ValueError('receipt does not cover the declared external field')
    if receipt['engine_backend'] != 'cython' or receipt['source']['dirty'] or not receipt.get('catanrl'):
        raise ValueError('requires a clean Cython run with the upstream identity')
    rows = verify_inventory(receipt)
    blocks = defaultdict(list)
    for row in rows:
        field = row['candidate_builds_and_trades']
        blocks[row['seed']].append((int(row['candidate_won']), field['settlements'], field['completed_trades']))
    means = [tuple(map(mean, zip(*block))) for block in blocks.values()]
    rng = Random(134)
    draws = [tuple(map(mean, zip(*rng.choices(means, k=len(means))))) for _ in range(10000)]
    behavior = {}
    for name, values, samples in zip(('t9_win_share', 't9_new_settlements', 't9_domestic_trades'),
                                      zip(*means), zip(*draws)):
        ordered = sorted(samples)
        behavior[name] = {'mean': mean(values), 'seed_bootstrap_95': [ordered[249], ordered[9749]]}
    polls = external_poll_summary(rows)
    bar = config['acceptance']
    checks = {
        key: receipt[key] <= bar['max_' + key]
        for key in ('rejected_actions', 'bridge_errors', 'unhealthy')
    }
    checks['truncations'] = receipt['truncated'] <= bar['max_truncations']
    checks['external_poll_p95'] = (
        polls['poll_ms']['p95'] is not None and polls['poll_ms']['p95'] <= bar['external_poll_p95_ms']
    )
    checks['wall_budget'] = receipt['workers'] == 8 and receipt['elapsed_s'] <= bar['budget_wall_seconds_at_8_workers']
    return {'receipt_sha256': receipt_sha, 'games': len(rows), 't9_wins': receipt['candidate']['wins'],
            'checks': checks, 'offline_readiness': 'PASS' if all(checks.values()) else 'HOLD',
            'ladder_calibration': 'unverified: mixed ladder field differs from offline field',
            'external_poll_ms': polls, 'elapsed_s': receipt['elapsed_s'], 'behavior': behavior}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receipt', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    refuse_existing(args.out)
    result = report(args.receipt)
    data = json.dumps(result, indent=2) + '\n'
    publish(args.out, lambda tmp: tmp.write_text(data))
    print(data, end='')
    return int(result['offline_readiness'] != 'PASS')


if __name__ == '__main__':
    sys.exit(main())
