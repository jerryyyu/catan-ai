from copy import deepcopy
import gzip
import hashlib
import json

import pytest

from scripts.openhex_catanrl_corpus import seal


def fixture(tmp_path):
    cfg = {'kind': 'openhex-catanrl-selfplay', 'seeds': [91, 4], 'shard_games': 2, 'audit_games_per_shard': 1,
           'completed_games_target': 3, 'selection': {'train_completed_games': 2, 'held_out_completed_games': 1},
           'qualification': {'minimum_completed_fraction': .75, 'max_rejected_actions': 0}}
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(cfg))
    players = [{'seat': i, 'color': color, 'botId': str(i)} for i, color in enumerate(('red', 'blue', 'orange', 'white'))]
    action_log = [{'success': True, 'action': {'type': 'buildCity'}}]
    trace = hashlib.sha256(json.dumps(action_log, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    game = {'winner_position': 1, 'actions': 1, 'healthy': True, 'truncated': False, 'crash': None, 'rejected': [0] * 4,
            'exported': True, 'action_trace_sha256': trace, 'audited_value_rows': 4}
    for shard, seeds in enumerate(((91, 92), (93, 94))):
        data_path = tmp_path / f'shard-{shard:05d}.jsonl.gz'
        rows, records = [], []
        for seed in seeds:
            record = dict(game, seed=seed)
            if seed == 92:
                record.update(winner_position=None, truncated=True, exported=False)
            else:
                rows.append({'gameId': f'catanrl-selfplay-v1-{seed}', 'seed': seed, 'mode': '4p', 'status': 'completed',
                             'turnOrder': [p['color'] for p in players], 'players': players, 'winnerBotId': '1',
                             'actionLog': action_log, 'events': [{'type': 'gameWon', 'player': 'blue'}]})
            records.append(record)
        data_path.write_bytes(gzip.compress(''.join(json.dumps(r) + '\n' for r in rows).encode()))
        receipt = {'kind': 'openhex-catanrl-selfplay-shard-v1', 'shard': shard, 'config': cfg,
                   'config_sha256': hashlib.sha256(config.read_bytes()).hexdigest(), 'engine_backend': 'cython',
                   'source': {'head': 'a' * 40, 'dirty': False}, 'openhex': {}, 'comparator': {},
                   'games': deepcopy(records), 'completed_games': len(rows), 'unhealthy_games': 0,
                   'truncated_games': 2 - len(rows), 'data_sha256': hashlib.sha256(data_path.read_bytes()).hexdigest()}
        (tmp_path / f'shard-{shard:05d}.receipt.json').write_text(json.dumps(receipt))
    return config


def test_seal_uses_first_completed_games_and_separates_holdout(tmp_path):
    config = fixture(tmp_path)
    out = tmp_path / 'corpus'
    manifest = seal(tmp_path, config, out)
    assert manifest['selected'] == 3
    assert manifest['attempts'] == 4
    assert manifest['split'] == {'train': [0, 2], 'test': [2, 1]}
    rows = [json.loads(line) for line in (out / 'games.jsonl').read_text().splitlines()]
    assert [(r['seed'], r['index'], r['split']) for r in rows] == [(91, 0, 'train'), (93, 1, 'train'), (94, 2, 'test')]
    with pytest.raises(FileExistsError):
        seal(tmp_path, config, out)


def test_seal_rejects_changed_replay_before_publishing(tmp_path):
    config = fixture(tmp_path)
    (tmp_path / 'shard-00001.jsonl.gz').write_bytes(b'altered')
    out = tmp_path / 'corpus'
    with pytest.raises(ValueError, match='unexpected receipt or shard inventory'):
        seal(tmp_path, config, out)
    assert not (out / 'DONE.json').exists()
    assert not (out / 'games.jsonl').exists()


def test_early_snapshot_keeps_producer_pin_and_final_holdout(tmp_path):
    config = fixture(tmp_path)
    out = tmp_path / 'early'
    manifest = seal(tmp_path, config, out, snapshot=(1, 1))
    assert manifest['selection_kind'] == 'early-training-prefix'
    assert manifest['usage'] == {
        'selection_kind': 'early-training-prefix',
        'test_role': 'milestone-validation',
        'exclude_from_later_training': {
            'producer_config_sha256': manifest['config_sha256'],
            'selection_index_sha256': manifest['index_sha256'],
            'completed_game_interval': [1, 1],
        },
    }
    assert manifest['config'] == json.loads(config.read_text())
    assert manifest['config_sha256'] == hashlib.sha256(config.read_bytes()).hexdigest()
    assert manifest['split'] == {'train': [0, 1], 'test': [1, 1]}
    rows = [json.loads(line) for line in (out / 'games.jsonl').read_text().splitlines()]
    assert [(row['seed'], row['split']) for row in rows] == [(91, 'train'), (93, 'test')]
    full = seal(tmp_path, config, tmp_path / 'full')
    assert full['split']['test'] == [2, 1]
    assert full['usage'] == {'selection_kind': 'full-corpus', 'test_role': 'final-test'}
    with pytest.raises(ValueError, match='original training block'):
        seal(tmp_path, config, tmp_path / 'overlap', snapshot=(2, 1))


def test_early_snapshot_waits_without_publishing(tmp_path):
    config = fixture(tmp_path)
    (tmp_path / 'shard-00001.receipt.json').unlink()
    out = tmp_path / 'early'
    with pytest.raises(ValueError, match='1/2 available'):
        seal(tmp_path, config, out, snapshot=(1, 1))
    assert not (out / 'DONE.json').exists()
    assert not (out / 'games.jsonl').exists()
