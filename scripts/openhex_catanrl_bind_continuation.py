"""Select the fastest passing Ultra arm and bind the draft 400k declaration."""

import argparse
from hashlib import sha256 as digest
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from scripts.artifact_guard import publish, refuse_existing, sha256  # noqa: E402
from scripts.openhex_catanrl_selfplay_perf import compare  # noqa: E402

ARMS = {'ref': 'openhex-v1-tight-batch', 'graph': 'openhex-v1-native-graph', 'fused': 'openhex-v1-fused-residual'}
KERNEL_PINS = ('local_critic_sha256', 'graph_kernel', 'residual_kernel')


def checked_comparison(declarations, receipts, evidence, reference, candidate, path):
    raw = path.read_bytes()
    perf = compare(declarations[reference], receipts[reference].parent,
                   declarations[candidate], receipts[candidate].parent)
    if (json.loads(raw) != perf or perf['reference']['receipt_sha256'] != evidence[receipts[reference]]
            or perf['candidate']['receipt_sha256'] != evidence[receipts[candidate]]):
        raise ValueError('comparison does not match the sealed qualification receipts')
    evidence[path] = digest(raw).hexdigest()
    return perf


def compose_comparisons(graph, residual, target, edges):
    games = graph['games_per_arm']
    parity = all(perf['parity_passed'] and perf['identical_games'] == games for perf in (graph, residual))
    healthy = graph['health_passed'] and residual['health_passed']
    baseline = graph['reference']['games_per_minute']
    ratio = residual['candidate']['games_per_minute'] / baseline if baseline else None
    return {**residual, 'reference': graph['reference'], 'throughput_ratio': ratio, 'health_passed': healthy,
            'parity_passed': parity, 'identical_games': games if parity else 0,
            'eligible_for_rollout': bool(healthy and parity and ratio and ratio > 1),
            'target_met': bool(healthy and parity and ratio and ratio >= target), 'verified_edges': edges}


def bind(draft, declarations, qualification, out):
    refuse_existing(out)
    config = json.loads(draft.read_bytes())
    if (config['status'] != 'draft' or not config['qualification'].get('require_performance_target')
            or any(config[key] != 'UNBOUND' for key in
                   ('variant', 'qualification_receipt_sha256', 'performance_receipt_sha256'))):
        raise ValueError('the continuation requires an unbound draft')

    if set(declarations) != set(ARMS):
        raise ValueError('all Ultra arms must be declared')
    configs = {arm: json.loads(declarations[arm].read_bytes()) for arm in ARMS}
    for arm, candidate in configs.items():
        if (candidate['variant'] != ARMS[arm] or candidate['workers'] != config['workers']
                or candidate['seeds'] != configs['ref']['seeds']):
            raise ValueError('the continuation qualification requires its declared variants, workers and seeds')
        if arm != 'ref' and not candidate['comparison'].get('required_equal_replays'):
            raise ValueError('three-arm qualification requires exact normalized replays')

    receipts = {arm: qualification / arm / 'shard-00000.receipt.json' for arm in ARMS}
    evidence = {path: sha256(path) for path in receipts.values()}
    graph_path = qualification / 'perf-graph.json'
    residual_path = qualification / 'perf-fused-vs-graph.json'
    graph = checked_comparison(declarations, receipts, evidence, 'ref', 'graph', graph_path)
    residual = checked_comparison(declarations, receipts, evidence, 'graph', 'fused', residual_path)
    games = configs['ref']['seeds'][1]
    if (graph['workers'] != config['workers'] or residual['workers'] != config['workers']
            or graph['games_per_arm'] != games or residual['games_per_arm'] != games
            or graph['candidate'] != residual['reference']):
        raise ValueError('comparisons must share the exact full-width graph arm')

    fused = compose_comparisons(
        graph, residual, configs['fused']['comparison']['target_games_per_minute_ratio'],
        {'baseline_to_graph': evidence[graph_path], 'graph_to_fused': evidence[residual_path]},
    )
    passing = {arm: perf['candidate']['games_per_minute']
               for arm, perf in (('graph', graph), ('fused', fused))
               if perf['target_met'] and perf['identical_games'] == games}
    if not passing:
        raise ValueError('no accelerated variant passed Ultra qualification')
    if any(sha256(path) != expected for path, expected in evidence.items()):
        raise ValueError('qualification evidence changed during binding')

    arm = max(passing, key=passing.__getitem__)
    perf_path = graph_path
    if arm == 'fused':
        perf_path = qualification / 'perf-fused.json'
        raw = (json.dumps(fused, indent=2) + '\n').encode()
        if perf_path.is_symlink():
            raise ValueError('composed performance receipt must be a regular file')
        if perf_path.is_file():
            if perf_path.read_bytes() != raw:
                raise ValueError('existing composed performance receipt differs')
        else:
            publish(perf_path, lambda path: path.write_bytes(raw))
        evidence[perf_path] = digest(raw).hexdigest()

    winner = configs[arm]
    config.update({key: winner[key] for key in KERNEL_PINS if key in winner})
    config.update(status='ready', variant=winner['variant'], qualification_arm=arm,
                  performance_receipt_sha256=evidence[perf_path],
                  qualification_receipt_sha256=evidence[receipts[arm]])
    publish(out, lambda path: path.write_text(json.dumps(config, indent=2) + '\n'))
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qualification', type=Path, required=True,
                        help='directory with ref/, graph/, fused/, perf-graph.json and perf-fused-vs-graph.json')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    experiments = ROOT / 'experiments'
    declarations = {arm: experiments / f'openhex-catanrl-ultra-v1-{arm}.json' for arm in ARMS}
    config = bind(experiments / 'openhex-catanrl-selfplay-400k-continuation-v1.json',
                  declarations, args.qualification, args.out)
    print(f'Bound {config["variant"]} continuation declaration at {args.out}')


if __name__ == '__main__':
    main()
