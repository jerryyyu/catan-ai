"""Seal a deterministic train/held-out inventory from catanrl self-play shards."""

import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from scripts.artifact_guard import sha256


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
