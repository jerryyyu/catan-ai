import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts import joint_search_twin_reader as r  # noqa: E402
from catan_ai.hybrid_serving import PRIMARY, RELEASES, PICKER  # noqa: E402


def shard(path):
    games, rows, infos = [], [], []
    identity = dict(joint_sha256=RELEASES[PRIMARY][1], net_dtypes=dict(setup_net='float32', value_net='float32'))
    for seed in [172, 173]:
        game = dict(seed=seed, policy=PRIMARY, bot_identity=identity, winner=0, turns=42,
                    players=[f'{PRIMARY}-{i}' for i in range(4)], explored=0,
                    format='catan-action-record-v2', actions=[[0, dict(type='roll'), {}]])
        games.append(game)
        rows.append(dict(seed=seed, kind='searched'))
        infos.append(dict(seed=seed, winner=0, turns=42, decisions=1, searched=1,
                          game_id=f'{seed}:r0', truncated=False, trace_sha256=r.trace(game)))
    sidecar = b''.join(json.dumps(row).encode()+b'\n' for row in rows)
    replay = gzip.compress(b''.join(json.dumps(game).encode()+b'\n' for game in games))
    (path/'sidecar.jsonl').write_bytes(sidecar)
    (path/'replay.actions.jsonl.gz').write_bytes(replay)
    return dict(policy=PRIMARY, bot_identity=identity, games=infos, seed_split={'train': [172, 2]},
                feature_convention='test', join_key=['game_id', 'decision_index', 'seat'],
                tiles_dtype='float32', tiles_accel=True, revision=dict(head='a'*40, dirty=False),
                schema='catan-s0-search-sidecar-v1', backend='cython', picker=PICKER, rotation=0, truncated=0,
                sidecar=dict(rows=2, path='sidecar.jsonl', sha256=sha256(sidecar).hexdigest()),
                replay=dict(path='replay.actions.jsonl.gz', sha256=sha256(replay).hexdigest()))


def test_index_random_access_and_mutation(tmp_path):
    meta = shard(tmp_path)
    cache, index = io.BytesIO(), {}
    r.index_shard(tmp_path, meta, [172, 173], cache, index)
    reader = r.Reader(cache, index, None)
    game, rows = reader(173)
    assert rows[0]['seed'] == game['seed'] == 173
    with pytest.raises(KeyError):
        reader(173)
    (tmp_path/'sidecar.jsonl').write_bytes(b'x')
    with pytest.raises(ValueError, match='changed'):
        reader(172)


def test_trace_and_duplicate_seed_rejected(tmp_path):
    meta = shard(tmp_path)
    with pytest.raises(ValueError, match='replay'):
        r.index_shard(tmp_path, meta, [172, 173], io.BytesIO(), {173: None})
    meta['games'][0]['trace_sha256'] = '0'*64
    with pytest.raises(ValueError, match='replay'):
        r.index_shard(tmp_path, meta, [172, 173], io.BytesIO(), {})


def test_sealed_reader_checks_splits_and_consumption(tmp_path, monkeypatch):
    meta = shard(tmp_path)
    raw = json.dumps(meta).encode()
    (tmp_path/'manifest.json').write_bytes(raw)
    monkeypatch.setitem(sys.modules, 'scripts.s0_recorder', SimpleNamespace(FEATURE_CONVENTION='test', obs_digest=str))
    monkeypatch.setattr(r, 'splits', lambda *args: None)

    def opened(role='train', dev=range(0)):
        return r.sealed_reader([(tmp_path, sha256(raw).hexdigest(), role, 172, 2)], range(172, 174), dev,
                               producer='a'*40, identity=meta['bot_identity'], scratch=tmp_path)

    with opened() as load:
        assert [load(s)[0]['seed'] for s in (173, 172)] == [173, 172]
    with pytest.raises(ValueError, match='incomplete'):
        with opened() as load:
            load(172)
    with pytest.raises(ValueError, match='split'):
        with opened('dev'):
            pass
    with pytest.raises(ValueError, match='missing'):
        with opened(dev=range(1)):
            pass


def test_bind_compressed_input_during_indexing(tmp_path):
    meta = shard(tmp_path)
    meta['replay']['sha256'] = '0'*64
    with pytest.raises(ValueError, match='replay digest'):
        r.index_shard(tmp_path, meta, [172, 173], io.BytesIO(), {})
