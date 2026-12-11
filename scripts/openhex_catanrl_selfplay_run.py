"""Run sequential self-play shards until the declared completed-game target."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from catan_ai.engine import BACKEND  # noqa: E402
from scripts.artifact_guard import sha256  # noqa: E402
from scripts.openhex_catanrl_corpus import seal, verify_shard  # noqa: E402
from scripts.openhex_catanrl_selfplay import generate_shard  # noqa: E402
from tools.openhex.arena import resolve_workers, source_revision  # noqa: E402
from tools.openhex.catanrl import identity  # noqa: E402


def check_qualification(cfg, perf_path, qualification_path):
    """Bind the selected binary to the measured full-critic parity trial."""
    if (sha256(perf_path) != cfg['performance_receipt_sha256']
            or sha256(qualification_path) != cfg['qualification_receipt_sha256']):
        raise ValueError('the performance or qualification receipt differs from the production declaration')
    perf = json.loads(perf_path.read_text())
    qualified = json.loads(qualification_path.read_text())
    if cfg['qualification'].get('require_performance_target') and not perf.get('target_met'):
        raise ValueError('the candidate did not meet the declared throughput target')
    if (not perf['eligible_for_rollout'] or perf['identical_games'] != perf['games_per_arm']
            or perf['candidate']['receipt_sha256'] != cfg['qualification_receipt_sha256']
            or qualified['comparator'] != identity(ROOT / 'runs/external/catanrl', cfg['variant'])
            or resolve_workers(cfg['workers']) != perf['workers']):
        raise ValueError('production differs from the qualified variant or worker count')
    return qualified['comparator']


def run(config_path, out, corpus, perf_path, qualification_path):
    digest = sha256(config_path)
    cfg = json.loads(config_path.read_text())
    source = source_revision()
    if cfg['status'] != 'ready' or BACKEND != 'cython' or source['dirty']:
        raise ValueError('a ready declaration and clean Cython producer are required')
    comparator = check_qualification(cfg, perf_path, qualification_path)
    attempts = cfg['seeds'][1]
    size = cfg['shard_games']
    completed = 0
    for shard in range((attempts + size - 1) // size):
        if sha256(config_path) != digest or source_revision() != source:
            raise ValueError('producer or declaration changed before the next shard')
        stem = out / f'shard-{shard:05d}'
        if not stem.with_suffix('.receipt.json').exists():
            generate_shard(config_path, out, shard)
        receipt, eligible, _ = verify_shard(out, shard, cfg, digest)
        if receipt['source'] != source or receipt['comparator'] != comparator:
            raise ValueError('a shard belongs to a different producer')
        if any(any(game['rejected']) for game in receipt['games']):
            raise ValueError('production encountered a rejected action, preserving the failed shard')
        completed += len(eligible)
        print(json.dumps({'shard': shard, 'completed': completed, 'target': cfg['completed_games_target']}),
              flush=True)
        if completed >= cfg['completed_games_target']:
            return seal(out, config_path, corpus)
    raise ValueError('completed-game target could not be reached within the declared attempts')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('config', 'out', 'corpus', 'perf', 'qualification'):
        parser.add_argument(f'--{argument}', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.config, args.out, args.corpus, args.perf, args.qualification)
    print(json.dumps({'completed': result['selected'], 'split': result['split']}, indent=2))


if __name__ == '__main__':
    main()
