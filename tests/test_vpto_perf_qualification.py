import os

import pytest

from scripts import vpto_perf_qualification as q

POLICY = q.arena.FAST_V3_MODULE + q.arena.FAST_V3_FACTORY + ':checkpoints/value-t16v3'


@pytest.fixture
def config(monkeypatch):
    monkeypatch.setenv('CATAN_TILES_ACCEL', '1')
    monkeypatch.setattr(q, '_check_runtime', lambda: None)
    monkeypatch.setattr(q.arena, '_accel_binary', dict)
    monkeypatch.setattr(q.arena, '_accel_binary_v3', lambda seats: {})
    monkeypatch.setattr(q.arena, '_attested', lambda spec: spec)
    from catan_ai import arena_tiles
    monkeypatch.setattr(arena_tiles, 'identity', lambda spec: spec)
    monkeypatch.delenv(arena_tiles.ENV, raising=False)
    # Ensure teardown restores an absent variable even when bind_tiles writes it.
    monkeypatch.setenv(arena_tiles.ENV, 'float32')
    return dict(role='dev', tiles_dtype='float32', tiles_accel=True,
                tiles_qualification=dict(seed=19, games=3), matchups=[dict(candidate=POLICY, opponents=[])])


def test_exact_record_and_refusal(config, monkeypatch):
    from catan_ai import arena_tiles
    from concurrent.futures import ThreadPoolExecutor
    monkeypatch.setattr(q, 'ProcessPoolExecutor', lambda max_workers, mp_context: ThreadPoolExecutor(max_workers))
    bad = set()

    def traces(policy, seed, games, dtype):
        assert policy == POLICY and arena_tiles.ENV not in os.environ
        return [str(i) + ('x' if (i, dtype) in bad else '') for i in range(seed, seed + games)]

    monkeypatch.setattr(q.arena, '_traces', traces)
    assert q.bind_tiles(config, workers=1) == q.bind_tiles(config, workers=2)
    bad.add((20, 'float32'))
    with pytest.raises(q.arena.AdmissionRefused, match=r'seeds \[20\]'):
        q.bind_tiles(config, workers=2)
    assert arena_tiles.ENV not in os.environ


@pytest.mark.parametrize('n', [0, -2, True, 1.5])
def test_invalid_budget(n):
    with pytest.raises(ValueError):
        q.bind_tiles({}, workers=n)


def test_thread_guard(monkeypatch):
    from catan_ai import engine
    monkeypatch.setattr(engine, 'BACKEND', 'cython')
    monkeypatch.setenv('CATAN_TILES_ACCEL', '1')
    for name in q.THREADS:
        monkeypatch.setenv(name, '1')
    q._check_runtime()
    monkeypatch.setenv('VECLIB_MAXIMUM_THREADS', '2')
    with pytest.raises(q.arena.AdmissionRefused, match='VECLIB'):
        q._check_runtime()


def test_spawn_fails_closed(config, monkeypatch):
    # Spawned interpreters must independently validate the runtime.
    monkeypatch.setenv('OMP_NUM_THREADS', '2')
    with pytest.raises(q.arena.AdmissionRefused, match='Cython|OMP_NUM_THREADS'):
        q.bind_tiles(config, workers=2)


@pytest.mark.skipif(os.getenv('CATAN_TEST_V3_QUALIFICATION') != '1', reason='opt-in offline Cython replay')
@pytest.mark.parametrize('seat', ['r19_fast', 'r19_record'])
def test_native_qualification_replay(seat, monkeypatch):
    """Replay only the designated qualification block. No generator, arena matches or result writes."""
    import json
    import time
    from catan_ai import arena_tiles

    q._check_runtime()
    monkeypatch.setenv(arena_tiles.ENV, 'float32')
    cfg = json.loads((q.arena.ROOT / 'experiments/value-data-r19-500k.json').read_text())
    policy = cfg['seat_options'][seat]
    declaration = {'role': 'dev', **{k: cfg[k] for k in q.arena.TILES_FIELDS},
                   'matchups': [{'candidate': policy, 'opponents': []}]}
    records = []
    for workers in (1, 2):
        start = time.monotonic()
        record = q.bind_tiles(declaration, workers=workers)
        print(json.dumps(dict(seat=seat, workers=workers, seconds=time.monotonic() - start, record=record)), flush=True)
        assert record['identities'][policy] == dict(tiles_dtype='float32', setup_dtype='float32',
                                                   tiles_kernel='accelerate', setup_kernel='accelerate')
        assert record['qualification'][policy]['games'] == 8
        assert record['qualification'][policy]['pass']
        records.append(record)
    assert records[0] == records[1]
