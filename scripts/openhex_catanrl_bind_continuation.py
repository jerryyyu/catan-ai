"""Bind the draft 400k declaration to a passing Ultra qualification."""

import argparse
from hashlib import sha256 as digest
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from scripts.artifact_guard import publish, refuse_existing, sha256  # noqa: E402
from scripts.openhex_catanrl_selfplay_perf import compare  # noqa: E402


def bind(draft, reference_config, candidate_config, qualification, out):
    refuse_existing(out)
    config = json.loads(draft.read_bytes())
    candidate = json.loads(candidate_config.read_bytes())
    if (config['status'] != 'draft' or not config['qualification'].get('require_performance_target')
            or config['performance_receipt_sha256'] != 'UNBOUND'
            or config['qualification_receipt_sha256'] != 'UNBOUND'
            or (config['variant'], config['graph_kernel'], config['workers'])
            != (candidate['variant'], candidate['graph_kernel'], candidate['workers'])):
        raise ValueError('the continuation differs from the staged qualification candidate')

    reference_run = qualification / 'ref'
    candidate_run = qualification / 'candidate'
    perf_path = qualification / 'perf.json'
    perf_bytes = perf_path.read_bytes()
    perf = compare(reference_config, reference_run, candidate_config, candidate_run)
    if (json.loads(perf_bytes) != perf or not perf['target_met'] or perf['workers'] != config['workers']
            or perf['identical_games'] != candidate['seeds'][1]):
        raise ValueError('a verified, passing full-width Ultra qualification is required')

    receipt = candidate_run / 'shard-00000.receipt.json'
    if (sha256(receipt) != perf['candidate']['receipt_sha256']
            or perf_path.read_bytes() != perf_bytes):
        raise ValueError('qualification evidence changed during binding')
    config.update(status='ready', performance_receipt_sha256=digest(perf_bytes).hexdigest(),
                  qualification_receipt_sha256=perf['candidate']['receipt_sha256'])
    publish(out, lambda path: path.write_text(json.dumps(config, indent=2) + '\n'))
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qualification', type=Path, required=True,
                        help='directory with ref/, candidate/ and perf.json')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    experiments = ROOT / 'experiments'
    stem = 'openhex-catanrl-ultra-native-graph'
    bind(experiments / 'openhex-catanrl-selfplay-400k-continuation-v1.json',
         experiments / f'{stem}-ref.json', experiments / f'{stem}-candidate.json',
         args.qualification, args.out)
    print(f'Bound continuation declaration at {args.out}')


if __name__ == '__main__':
    main()
