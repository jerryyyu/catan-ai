"""Seal a deterministic train/held-out inventory from catanrl self-play shards."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.artifact_guard import publish, refuse_existing, sha256  # noqa: E402


def check_game(game, replay):
    seed = game['seed']
    players = replay['players']
    if (replay['seed'] != seed or replay['gameId'] != f'catanrl-selfplay-v1-{seed}'
            or replay['status'] != 'completed' or replay['mode'] != '4p'
            or len(players) != 4 or {p['seat'] for p in players} != set(range(4))
            or [p['color'] for p in players] != replay['turnOrder']
            or len({p['botId'] for p in players}) != 4):
        raise ValueError(f'seed {seed}: unexpected replay identity')
    winner = [p for p in players if p['botId'] == replay['winnerBotId']]
    winning = [p['seat'] for p in winner]
    log = replay['actionLog']
    trace = hashlib.sha256(json.dumps(log, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if (winning != [game['winner_position']] or len(log) != game['actions']
            or not all(a['success'] for a in log) or trace != game['action_trace_sha256']
            or not replay['events'] or replay['events'][-1]['type'] != 'gameWon'
            or replay['events'][-1].get('player') != winner[0]['color']):
        raise ValueError(f'seed {seed}: replay disagrees with the game receipt')


def verify_shard(root, shard, cfg, cfg_sha):
    basename = f'shard-{shard:05d}'
    data = root / f'{basename}.jsonl.gz'
    receipt_path = root / f'{basename}.receipt.json'
    raw_receipt = receipt_path.read_bytes()
    receipt = json.loads(raw_receipt)
    first, count = cfg['seeds']
    size = cfg['shard_games']
    start = shard * size
    expected = list(range(first + start, first + min(start + size, count)))
    games = receipt['games']
    if (receipt['kind'] != 'openhex-catanrl-selfplay-shard-v1' or receipt['shard'] != shard
            or receipt['config_sha256'] != cfg_sha or receipt['config'] != cfg
            or receipt['engine_backend'] != 'cython' or receipt['source']['dirty']
            or [g['seed'] for g in games] != expected or sha256(data) != receipt['data_sha256']):
        raise ValueError(f'{basename}: unexpected receipt or shard inventory')
    completed = []
    with gzip.open(data, 'rb') as stream:
        for index, game in enumerate(games):
            healthy = (game['healthy'] and not game['truncated'] and not game['crash']
                       and not any(game['rejected']) and game['winner_position'] in range(4))
            if game['exported'] != healthy:
                raise ValueError(f'{basename}: inconsistent eligibility for seed {game["seed"]}')
            if healthy:
                if index < cfg['audit_games_per_shard'] and game.get('audited_value_rows', 0) < 1:
                    raise ValueError(f'{basename}: declared replay audit is missing for seed {game["seed"]}')
                raw = stream.readline()
                if not raw:
                    raise ValueError(f'{basename}: missing replay for seed {game["seed"]}')
                replay = json.loads(raw)
                check_game(game, replay)
                completed.append({'seed': game['seed'], 'id': replay['gameId'], 'shard': shard,
                                  'line': len(completed), 'sha256': hashlib.sha256(raw).hexdigest()})
        if stream.readline():
            raise ValueError(f'{basename}: extra replay data')
    if (receipt['completed_games'] != len(completed)
            or receipt['unhealthy_games'] != sum(not g['healthy'] for g in games)
            or receipt['truncated_games'] != sum(g['truncated'] for g in games)
            or sha256(data) != receipt['data_sha256'] or receipt_path.read_bytes() != raw_receipt):
        raise ValueError(f'{basename}: mismatched or changed sealed artifact')
    return receipt, completed, hashlib.sha256(raw_receipt).hexdigest()


MILESTONE_SPLIT = (95_000, 5_000)


def corpus_usage(manifest):
    """Carry the role of the held-out games through the exporter receipts."""
    early = manifest.get('selection_kind') == 'early-training-prefix'
    usage = {'selection_kind': 'early-training-prefix' if early else 'full-corpus',
             'test_role': 'milestone-validation' if early else 'final-test'}
    if early:
        usage['exclude_from_later_training'] = {
            'producer_config_sha256': manifest['config_sha256'],
            'selection_index_sha256': manifest['index_sha256'],
            'completed_game_interval': manifest['split']['test'],
        }
    return usage


def seal(root, cfg_path, out, *, snapshot=None):
    raw_config = cfg_path.read_bytes()
    cfg = json.loads(raw_config)
    cfg_sha = hashlib.sha256(raw_config).hexdigest()
    target = cfg['completed_games_target']
    train = cfg['selection']['train_completed_games']
    test = cfg['selection']['held_out_completed_games']
    if cfg['kind'] != 'openhex-catanrl-selfplay' or min(train, test) < 1 or train + test != target:
        raise ValueError('invalid corpus split declaration')
    if snapshot is not None:
        snapshot_train, snapshot_test = snapshot
        if min(snapshot_train, snapshot_test) < 1 or snapshot_train + snapshot_test > train:
            raise ValueError('the early snapshot must fit within the original training block')
        train, test = snapshot
        target = train + test
    first, count = cfg['seeds']
    size = cfg['shard_games']
    if count < cfg['completed_games_target'] or size < 1 or first < 0:
        raise ValueError('invalid attempt inventory')
    index_path = out / 'games.jsonl'
    manifest_path = out / 'DONE.json'
    refuse_existing(index_path, manifest_path)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {'kind': 'openhex-catanrl-corpus-v1', 'config': cfg, 'config_sha256': cfg_sha,
                'split': {'train': [0, train], 'test': [train, test]}, 'shards': []}

    def write_index(path):
        identity = None
        selected = attempts = completed = rejected = 0
        with path.open('wb') as stream:
            for shard in range((count + size - 1) // size):
                if snapshot is not None and not (root / f'shard-{shard:05d}.receipt.json').exists():
                    raise ValueError(f'early snapshot is waiting for sealed games ({selected:,}/{target:,} available)')
                receipt, eligible, receipt_sha = verify_shard(root, shard, cfg, cfg_sha)
                pin = {k: receipt[k] for k in ('source', 'comparator', 'openhex', 'engine_backend')}
                if identity is not None and pin != identity:
                    raise ValueError('shards were produced under different identities')
                identity = pin
                attempts += len(receipt['games'])
                completed += len(eligible)
                rejected += sum(sum(g['rejected']) for g in receipt['games'])
                manifest['shards'].append({'shard': shard, 'attempts': len(receipt['games']),
                                           'completed': len(eligible), 'receipt_sha256': receipt_sha,
                                           'data_sha256': receipt['data_sha256']})
                for game in eligible[:target - selected]:
                    game.update(index=selected, split='train' if selected < train else 'test')
                    stream.write(json.dumps(game, separators=(',', ':')).encode() + b'\n')
                    selected += 1
                if selected == target:
                    break
        quality = cfg['qualification']
        if (selected != target or completed / attempts < quality['minimum_completed_fraction']
                or rejected > quality['max_rejected_actions']):
            raise ValueError('the corpus missed its declared game-count or quality bar')
        manifest.update(identity=identity, attempts=attempts, completed=completed, selected=selected,
                        rejected_actions=rejected)

    publish(index_path, write_index)
    if snapshot is not None:
        manifest['selection_kind'] = 'early-training-prefix'
    manifest['index_sha256'] = sha256(index_path)
    manifest['usage'] = corpus_usage(manifest)
    publish(manifest_path, lambda path: path.write_text(json.dumps(manifest, indent=2) + '\n'))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--shards', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--early-snapshot', type=int, nargs=2, metavar=('TRAIN_GAMES', 'VALIDATION_GAMES'),
                        help='seal a snapshot inside the producer training split using its original receipts')
    args = parser.parse_args()
    report = seal(args.shards, args.config, args.out, snapshot=args.early_snapshot)
    print(json.dumps({'attempts': report['attempts'], 'selected': report['selected'],
                      'split': report['split'], 'index_sha256': report['index_sha256']}, indent=2))


if __name__ == '__main__':
    main()
