"""Compare exact game traces and throughput for two sealed self-play arms."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.artifact_guard import publish, refuse_existing  # noqa: E402
from scripts.openhex_catanrl_corpus import verify_shard  # noqa: E402


def load(config, directory):
    raw = config.read_bytes()
    cfg = json.loads(raw)
    if cfg['shard_games'] != cfg['seeds'][1]:
        raise ValueError('performance comparison expects one complete shard per arm')
    receipt, _, digest = verify_shard(directory, 0, cfg, hashlib.sha256(raw).hexdigest())
    return cfg, receipt, digest


def replay_payloads(directory, variant):
    with gzip.open(directory / 'shard-00000.jsonl.gz', 'rb') as stream:
        for line in stream:
            game = json.loads(line)
            for player in game['players']:
                if player.pop('name') != f'catanrl-4p-greedy-v2-{variant}':
                    raise ValueError('replay unexpectedly names a different self-play policy')
            yield game


def compare(reference_config, reference_dir, candidate_config, candidate_dir):
    base_cfg, base, base_sha = load(reference_config, reference_dir)
    cand_cfg, cand, cand_sha = load(candidate_config, candidate_dir)
    fields = ('source', 'openhex', 'engine_backend', 'workers')
    cfg_fields = ('seeds', 'max_actions', 'audit_games_per_shard')
    if any(base[k] != cand[k] for k in fields) or any(base_cfg[k] != cand_cfg[k] for k in cfg_fields):
        raise ValueError('performance arms differ in producer, engine, worker count or seed block')
    for config, arm in ((base_cfg, base), (cand_cfg, cand)):
        if config.get('local_critic_sha256') != arm['comparator'].get('local_critic_sha256'):
            raise ValueError('performance arm local critic differs from its declaration')
        if config.get('graph_kernel') != arm['comparator'].get('graph_kernel'):
            raise ValueError('performance arm graph kernel differs from its declaration')
        if config.get('residual_kernel') != arm['comparator'].get('residual_kernel'):
            raise ValueError('performance arm residual kernel differs from its declaration')
    if cand_cfg.get('residual_kernel') and base_cfg.get('graph_kernel') != cand_cfg.get('graph_kernel'):
        raise ValueError('a residual comparison must use the same graph kernel in both arms')
    variant_fields = {'variant', 'graph_kernel', 'residual_kernel', 'local_critic_sha256'}
    if ({k: v for k, v in base['comparator'].items() if k not in variant_fields}
            != {k: v for k, v in cand['comparator'].items() if k not in variant_fields}):
        raise ValueError('performance arms differ in weights or native engine')
    keys = ('seed', 'healthy', 'truncated', 'rejected', 'crash', 'winner_position', 'action_trace_sha256')
    if 'graph_kernel' in cand_cfg:
        keys += ('native_fallbacks',)
    equal = sum(all(a[k] == b[k] for k in keys) for a, b in zip(base['games'], cand['games'], strict=True))
    games = len(base['games'])
    spec = cand_cfg['comparison']
    fraction = equal / games
    complete = min(base['completed_games'], cand['completed_games'])
    rejected = sum(sum(g['rejected']) for arm in (base, cand) for g in arm['games'])
    healthy = (complete / games >= cand_cfg['qualification']['minimum_completed_fraction']
               and rejected <= cand_cfg['qualification']['max_rejected_actions'])
    maximum_truncated = cand_cfg['qualification'].get('max_truncated_games')
    if maximum_truncated is not None:
        healthy = healthy and max(base['truncated_games'], cand['truncated_games']) <= maximum_truncated
    parity = all(fraction >= spec[key] for key in ('required_equal_action_traces', 'required_equal_outcomes'))
    if (cand_cfg.get('residual_kernel') or spec.get('required_equal_replays')) and parity and healthy:
        parity = (base['completed_games'] == cand['completed_games']
                  and all(a == b for a, b in zip(replay_payloads(reference_dir, base_cfg['variant']),
                                                replay_payloads(candidate_dir, cand_cfg['variant']), strict=True)))
    rates = [arm['completed_games'] * 60 / arm['elapsed_s'] for arm in (base, cand)]
    ratio = rates[1] / rates[0] if rates[0] else None
    return {'kind': 'catanrl-selfplay-perf-v1', 'workers': base['workers'], 'games_per_arm': games,
            'identical_games': equal, 'health_passed': healthy, 'parity_passed': parity,
            'reference': {'receipt_sha256': base_sha, 'games_per_minute': rates[0],
                          'poll_p95_ms': base['external_poll_ms']['poll_ms']['p95']},
            'candidate': {'receipt_sha256': cand_sha, 'games_per_minute': rates[1],
                          'poll_p95_ms': cand['external_poll_ms']['poll_ms']['p95']},
            'throughput_ratio': ratio, 'eligible_for_rollout': bool(healthy and parity and ratio and ratio > 1),
            'target_met': bool(healthy and parity and ratio and ratio >= spec['target_games_per_minute_ratio'])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', nargs=2, type=Path, required=True, metavar=('CONFIG', 'RUN'))
    parser.add_argument('--candidate', nargs=2, type=Path, required=True, metavar=('CONFIG', 'RUN'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    refuse_existing(args.out)
    receipt = compare(*args.reference, *args.candidate)
    raw = json.dumps(receipt, indent=2) + '\n'
    publish(args.out, lambda path: path.write_text(raw))
    print(raw, end='')
    return int(not receipt['eligible_for_rollout'])


if __name__ == '__main__':
    sys.exit(main())
