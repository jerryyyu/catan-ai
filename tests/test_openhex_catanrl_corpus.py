from copy import deepcopy
import gzip
import hashlib
import json

import pytest

from scripts.openhex_catanrl_combined import certify, certify_original
from scripts.openhex_catanrl_corpus import seal


def fixture(tmp_path, *, first=91, comparator=None, games=3):
    cfg = {'kind': 'openhex-catanrl-selfplay', 'status': 'ready', 'seeds': [first, games + 1],
           'shard_games': 2, 'audit_games_per_shard': 1, 'completed_games_target': games,
           'selection': {'train_completed_games': games - 1, 'held_out_completed_games': 1},
           'qualification': {'minimum_completed_fraction': .75, 'max_rejected_actions': 0}}
    comparator = comparator or {}
    cfg.update({key: comparator[key] for key in ('graph_kernel', 'residual_kernel', 'local_critic_sha256')
                if key in comparator})
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(cfg))
    players = [{'seat': i, 'color': color, 'botId': str(i)} for i, color in enumerate(('red', 'blue', 'orange', 'white'))]
    action_log = [{'success': True, 'action': {'type': 'buildCity'}}]
    trace = hashlib.sha256(json.dumps(action_log, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    game = {'winner_position': 1, 'actions': 1, 'healthy': True, 'truncated': False, 'crash': None, 'rejected': [0] * 4,
            'exported': True, 'action_trace_sha256': trace, 'audited_value_rows': 4}
    for shard, start in enumerate(range(first, first + games + 1, 2)):
        seeds = range(start, min(start + 2, first + games + 1))
        data_path = tmp_path / f'shard-{shard:05d}.jsonl.gz'
        rows, records = [], []
        for seed in seeds:
            record = dict(game, seed=seed)
            if seed == first + 1:
                record.update(winner_position=None, truncated=True, exported=False)
            else:
                rows.append({'gameId': f'catanrl-selfplay-v1-{seed}', 'seed': seed, 'mode': '4p', 'status': 'completed',
                             'turnOrder': [p['color'] for p in players], 'players': players, 'winnerBotId': '1',
                             'actionLog': action_log, 'events': [{'type': 'gameWon', 'player': 'blue'}]})
            records.append(record)
        data_path.write_bytes(gzip.compress(''.join(json.dumps(r) + '\n' for r in rows).encode()))
        receipt = {'kind': 'openhex-catanrl-selfplay-shard-v1', 'shard': shard, 'config': cfg,
                   'config_sha256': hashlib.sha256(config.read_bytes()).hexdigest(), 'engine_backend': 'cython',
                   'source': {'head': 'a' * 40, 'dirty': False}, 'openhex': {}, 'comparator': comparator,
                   'games': deepcopy(records), 'completed_games': len(rows), 'unhealthy_games': 0,
                   'truncated_games': len(seeds) - len(rows),
                   'data_sha256': hashlib.sha256(data_path.read_bytes()).hexdigest()}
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


def handoff_source(folder, seed, early, fused=False):
    folder.mkdir()
    name = ('openhex-v1-fused-residual' if fused else
            'openhex-v1-tight-batch' if early else 'openhex-v1-native-graph')
    comparator = {'variant': name, 'native_sha256': 'a' * 64, 'checkpoint_sha256': 'b' * 64}
    if not early:
        comparator['graph_kernel'] = {'binary_sha256': 'c' * 64}
        comparator['local_critic_sha256'] = 'd' * 64
    if fused:
        comparator['residual_kernel'] = {'binary_sha256': 'e' * 64}
    cfg = fixture(folder, first=seed, comparator=comparator, games=4 if early else 3)
    corpus = folder / 'corpus'
    seal(folder, cfg, corpus, snapshot=(2, 1) if early else None)
    return corpus, folder, cfg


@pytest.mark.parametrize('fused', [False, True])
def test_combined_corpus_preserves_original_inventories(tmp_path, fused):
    prefix = handoff_source(tmp_path / 'prefix', 91, True)
    continuation = handoff_source(tmp_path / 'rest', 98, False, fused=fused)
    inputs = [part[0] / 'DONE.json' for part in (prefix, continuation)]
    before = [file.read_bytes() for file in inputs]
    report = certify(prefix, continuation, tmp_path / 'COMBINED.json', expected=((2, 1), (2, 1)))
    assert report['selected'] == 6
    assert report['counts'] == {'train': 4, 'milestone_validation': 1, 'final_test': 1}
    assert report['parts'][0]['roles'] == {'train': [0, 2], 'milestone_validation': [2, 1]}
    assert report['parts'][1]['roles'] == {'train': [0, 2], 'final_test': [2, 1]}
    prefix_manifest = json.loads(before[0])
    assert prefix_manifest['usage']['exclude_from_later_training'] == {
        'producer_config_sha256': prefix_manifest['config_sha256'],
        'selection_index_sha256': prefix_manifest['index_sha256'],
        'completed_game_interval': [2, 1],
    }
    assert before == [file.read_bytes() for file in inputs]


def test_combined_corpus_rejects_overlap_and_tampering(tmp_path):
    prefix = handoff_source(tmp_path / 'prefix', 91, True)
    overlap = handoff_source(tmp_path / 'overlap', 94, False)
    valid = handoff_source(tmp_path / 'valid', 99, False)
    output = tmp_path / 'COMBINED.json'
    with pytest.raises(ValueError, match='overlaps'):
        certify(prefix, overlap, output, expected=((2, 1), (2, 1)))
    (valid[1] / 'shard-00000.jsonl.gz').write_bytes(b'altered')
    with pytest.raises(ValueError, match='unexpected receipt or shard inventory'):
        certify(prefix, valid, output, expected=((2, 1), (2, 1)))
    assert not output.exists()


def test_original_corpus_keeps_milestone_validation_out_of_training(tmp_path, monkeypatch):
    from scripts import openhex_catanrl_value_rows as exporter

    config = fixture(tmp_path, games=4, comparator={'variant': 'openhex-v1-tight-batch'})
    full = tmp_path / 'corpus'
    manifest = seal(tmp_path, config, full)
    prefix = tmp_path / 'prefix'
    prefix_manifest = seal(tmp_path, config, prefix, snapshot=(1, 1))
    lines = (full / 'games.jsonl').read_bytes().splitlines(keepends=True)
    early = (prefix / 'games.jsonl').read_bytes()
    receipt = tmp_path / 'SPLITS.json'
    report = certify_original((prefix, tmp_path, config), (full, tmp_path, config), receipt,
                              expected=((1, 1), (1, 1)))
    assert report['counts'] == {'train': 2, 'milestone_validation': 1, 'final_test': 1}
    assert report['roles'] == {'train': [[0, 1], [2, 1]], 'milestone_validation': [1, 1], 'final_test': [3, 1]}
    assert (full / 'games.jsonl').read_bytes() == b''.join(lines)

    monkeypatch.setattr(exporter, 'MILESTONE_SPLIT', (1, 1))
    manifest_digest = hashlib.sha256((full / 'DONE.json').read_bytes()).hexdigest()
    assert exporter.original_export_split(manifest, manifest_digest, receipt.read_bytes()) == {
        'train': [0, 2], 'test': [2, 1],
    }
    selected = [row for row, _ in exporter.omit_milestone(exporter.jobs(full, tmp_path, manifest))]
    assert [(game['seed'], game['index'], game['split']) for game in selected] == [
        (91, 0, 'train'), (94, 1, 'train'), (95, 2, 'test'),
    ]
    shifted = dict(report, roles={**report['roles'], 'milestone_validation': [2, 1]})
    with pytest.raises(ValueError, match='does not match'):
        exporter.original_export_split(manifest, manifest_digest, json.dumps(shifted).encode())

    monkeypatch.setattr(exporter, 'ORIGINAL_PRODUCER', config)
    monkeypatch.setattr(exporter, 'BACKEND', 'cython')
    monkeypatch.setattr(exporter, 'source_revision', lambda: {'dirty': False})
    monkeypatch.setattr(exporter, 'verify', lambda: manifest['identity']['openhex'])
    with pytest.raises(ValueError, match='requires --original-splits'):
        exporter.convert(full, tmp_path, tmp_path / 'unprotected', workers=1, shard_games=1)
    assert not (tmp_path / 'unprotected').exists()

    monkeypatch.setattr(exporter, 'ORIGINAL_RESERVED_SEEDS', tuple(manifest['config']['seeds']))
    checked_config = config.read_bytes()
    config.write_bytes(checked_config + b'\n')
    with pytest.raises(ValueError, match='overlaps the reserved original producer seeds'):
        exporter.convert(full, tmp_path, tmp_path / 'changed-config', workers=1, shard_games=1)
    assert not (tmp_path / 'changed-config').exists()
    config.write_bytes(checked_config)

    swapped = early.replace(b'"seed":93', b'"seed":94')
    (prefix / 'games.jsonl').write_bytes(swapped)
    prefix_manifest['index_sha256'] = hashlib.sha256(swapped).hexdigest()
    (prefix / 'DONE.json').write_text(json.dumps(prefix_manifest))
    with pytest.raises(ValueError, match='selection differs'):
        certify_original((prefix, tmp_path, config), (full, tmp_path, config),
                         tmp_path / 'BAD.json', expected=((1, 1), (1, 1)))
    assert not (tmp_path / 'BAD.json').exists()


def test_milestone_waits_for_a_sealed_prefix(tmp_path):
    config = fixture(tmp_path, games=4)
    (tmp_path / 'shard-00001.receipt.json').unlink()
    milestone = tmp_path / 'milestone'
    with pytest.raises(ValueError, match='waiting for sealed games'):
        seal(tmp_path, config, milestone, snapshot=(2, 1))
    assert not (milestone / 'DONE.json').exists()
    assert not (milestone / 'games.jsonl').exists()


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
