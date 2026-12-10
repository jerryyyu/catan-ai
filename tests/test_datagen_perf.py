"""Parity and regression tests for single-pass direct shard generation and persistent worker pools."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

from catan_ai.experiments import source_files
from catan_ai.parameter_planner import DEFAULT

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
import _worker_env  # noqa: E402
import direct_shards  # noqa: E402
import rank_data  # noqa: E402
import reencode_v2  # noqa: E402
import setup_data  # noqa: E402
import train_value_v2  # noqa: E402


@pytest.fixture(autouse=True)
def _temp_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / 'model.json'
    path.write_text(json.dumps({'schema': 1, 'weights': DEFAULT, 'source': source_files()}))
    monkeypatch.setenv('CATAN_PARAMETER_MODEL', str(path))


@pytest.mark.parametrize('point', ['end_turn', 'roll'])
def test_direct_shards_matches_rank_data_plus_reencode_v2_bit_for_bit(tmp_path, point):
    policy = 'planner_offer_accept'
    seeds = [100, 101, 102, 103]
    stride = 3
    max_turns = 1000

    # Reference 2-pass: rank_data -> reencode_v2
    rank_root = tmp_path / 'rank_root'
    games_dir = rank_root / 'games'
    games_dir.mkdir(parents=True)
    rank_cfg = {
        'policy': policy,
        'max_turns': max_turns,
        'seeds': [100, 4],
        'decision_rate': 0.0,
        'candidates': 4,
        'playouts': 0,
        'value_points': ['roll', 'end_turn'],
        'split': {'train': [100, 2], 'test': [102, 2]},
    }
    identity = rank_data.bind_manifest(rank_root, rank_data.run_identity(rank_cfg))
    for s in seeds:
        rank_data.run_game((s, rank_cfg, str(games_dir / f'{s}.json'), identity['identity_sha256']))

    ref_out = tmp_path / 'ref_shards'
    ref_out.mkdir()
    ref_results_train = [
        reencode_v2.replay((s, str(games_dir / f'{s}.json'), identity['identity_sha256'], point, stride, max_turns, policy))
        for s in [100, 101]
    ]
    ref_results_test = [
        reencode_v2.replay((s, str(games_dir / f'{s}.json'), identity['identity_sha256'], point, stride, max_turns, policy))
        for s in [102, 103]
    ]
    reencode_v2.write_shard(ref_out, 'train', 0, [100, 101], ref_results_train)
    reencode_v2.write_shard(ref_out, 'test', 0, [102, 103], ref_results_test)
    ref_done_cfg = {'point': point, 'stride': stride, 'max_turns': max_turns, 'shard_games': 2,
                    'split': {'train': [100, 2], 'test': [102, 2]}}
    (ref_out / 'DONE.json').write_text(json.dumps({'config': ref_done_cfg}))

    # Single-pass direct_shards
    cfg_path = tmp_path / 'direct_cfg.json'
    cfg_path.write_text(json.dumps(rank_cfg))
    direct_out = tmp_path / 'direct_shards'
    direct_shards.main([
        '--config', str(cfg_path),
        '--output', str(direct_out),
        '--point', point,
        '--stride', str(stride),
        '--shard-games', '2',
        '--workers', '1',
    ])

    for split in ('train', 'test'):
        ref = train_value_v2.shards(ref_out, split)
        got = train_value_v2.shards(direct_out, split)
        assert len(got['y']) > 0
        for key in train_value_v2.ARRAYS:
            assert np.array_equal(got[key], ref[key]), f'{point}/{split}/{key} mismatch'


def test_direct_shards_setup_mode_matches_setup_data(tmp_path):
    policy = 'planner_offer_accept'
    rank_root = tmp_path / 'rank_root'
    games_dir = rank_root / 'games'
    games_dir.mkdir(parents=True)
    rank_cfg = {
        'policy': policy, 'max_turns': 1000, 'seeds': [110, 2],
        'decision_rate': 0.0, 'candidates': 4, 'playouts': 0,
        'value_points': ['roll', 'end_turn'], 'split': {'train': [110, 2]},
    }
    identity = rank_data.bind_manifest(rank_root, rank_data.run_identity(rank_cfg))
    for s in (110, 111):
        rank_data.run_game((s, rank_cfg, str(games_dir / f'{s}.json'), identity['identity_sha256']))

    ref_rows = [
        setup_data.setup_rows(s, str(games_dir / f'{s}.json'), identity['identity_sha256'], policy, 1000)[0]
        for s in (110, 111)
    ]
    cfg_path = tmp_path / 'setup_cfg.json'
    cfg_path.write_text(json.dumps(rank_cfg))
    out = tmp_path / 'direct_setup'
    direct_shards.main([
        '--config', str(cfg_path), '--output', str(out),
        '--point', 'setup', '--stride', '1', '--shard-games', '2', '--workers', '1',
    ])
    got = train_value_v2.shards(out, 'train')
    ref_x = np.asarray([r[0] for rows in ref_rows for r in rows], dtype=np.float16)
    ref_y = np.asarray([r[1] for rows in ref_rows for r in rows], dtype=np.uint8)
    assert np.array_equal(got['x'], ref_x)
    assert np.array_equal(got['y'], ref_y)


def test_direct_shards_handles_truncation_and_rejects_overlapping_splits(tmp_path):
    bad_cfg = {'policy': 'tactical', 'max_turns': 100, 'point': 'end_turn',
               'split': {'train': [10, 5], 'test': [14, 3]}}
    with pytest.raises(ValueError, match='overlap'):
        direct_shards.build_effective_config(bad_cfg)

    trunc_cfg = {'policy': 'planner_offer_accept', 'max_turns': 1, 'point': 'end_turn', 'stride': 1,
                 'shard_games': 2, 'split': {'train': [200, 2]}}
    cfg_path = tmp_path / 'trunc.json'
    cfg_path.write_text(json.dumps(trunc_cfg))
    out = tmp_path / 'trunc_out'
    direct_shards.main(['--config', str(cfg_path), '--output', str(out), '--workers', '1'])
    done = json.loads((out / 'DONE.json').read_text())
    assert done['truncated_games'] == [200, 201]
    assert 'direct_shards.py' in done['provenance']['scripts_sha256']
    loaded = train_value_v2.shards(out, 'train')
    assert len(loaded['y']) == 0


def test_worker_pool_pins_and_restores_blas_env(monkeypatch):
    monkeypatch.delenv('VECLIB_MAXIMUM_THREADS', raising=False)
    monkeypatch.setenv('OPENBLAS_NUM_THREADS', '4')
    observed = {}

    class _FakePool:
        def __init__(self, n):
            observed['n'] = n
            observed['veclib'] = os.environ.get('VECLIB_MAXIMUM_THREADS')
            observed['openblas'] = os.environ.get('OPENBLAS_NUM_THREADS')

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(_worker_env, 'Pool', _FakePool)
    with _worker_env.worker_pool(4) as pool:
        assert isinstance(pool, _FakePool)
    assert observed == {'n': 4, 'veclib': '1', 'openblas': '4'}
    assert 'VECLIB_MAXIMUM_THREADS' not in os.environ
    assert os.environ['OPENBLAS_NUM_THREADS'] == '4'


def test_reencode_v2_reuses_single_pool_across_multiple_shards(tmp_path, monkeypatch):
    policy = 'planner_offer_accept'
    rank_root = tmp_path / 'runs' / 'r1'
    games_dir = rank_root / 'games'
    games_dir.mkdir(parents=True)
    rank_cfg = {
        'policy': policy, 'max_turns': 1000, 'seeds': [300, 4],
        'decision_rate': 0.0, 'candidates': 4, 'playouts': 0,
        'value_points': ['end_turn'], 'split': {'train': [300, 2], 'test': [302, 2]},
    }
    identity = rank_data.bind_manifest(rank_root, rank_data.run_identity(rank_cfg))
    for s in range(300, 304):
        rank_data.run_game((s, rank_cfg, str(games_dir / f'{s}.json'), identity['identity_sha256']))

    re_cfg = {
        'roots': [{'root': 'r1', 'identity_sha256': identity['identity_sha256']}],
        'point': 'end_turn', 'stride': 2, 'max_turns': 1000, 'shard_games': 1,
        'split': {'train': [300, 2], 'test': [302, 2]},
    }
    cfg_path = tmp_path / 're.json'
    cfg_path.write_text(json.dumps(re_cfg))
    out = tmp_path / 'out'

    pool_creations = []

    class _CountingPool:
        def __init__(self, n):
            pool_creations.append(n)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def map(self, fn, jobs, chunksize=1):
            return [fn(j) for j in jobs]

    monkeypatch.setattr(_worker_env, 'Pool', _CountingPool)
    monkeypatch.setattr(sys, 'argv', [
        'reencode_v2.py', '--config', str(cfg_path), '--runs', str(tmp_path / 'runs'),
        '--output', str(out), '--workers', '2',
    ])
    reencode_v2.main()
    # 4 shards across 2 splits, yet only ONE Pool created.
    assert pool_creations == [2]
    assert len(train_value_v2.shards(out, 'train')['y']) > 0
    assert len(train_value_v2.shards(out, 'test')['y']) > 0


def test_direct_shards_retains_and_hash_binds_per_game_outcomes(tmp_path):
    # Stride larger than typical turn count still records every game's winner and turns in outcomes.
    cfg = {
        'policy': 'planner_offer_accept', 'max_turns': 1000, 'point': 'end_turn',
        'stride': 10000, 'shard_games': 2, 'split': {'train': [120, 2]},
    }
    cfg_path = tmp_path / 'outcomes_cfg.json'
    cfg_path.write_text(json.dumps(cfg))
    out = tmp_path / 'outcomes_out'
    direct_shards.main(['--config', str(cfg_path), '--output', str(out), '--workers', '1'])

    done = json.loads((out / 'DONE.json').read_text())
    sidecar = json.loads((out / 'train-0000.json').read_text())
    assert set(sidecar['outcomes']) == {'120', '121'}
    for rec in sidecar['outcomes'].values():
        assert rec['winner'] in (0, 1, 2, 3)
        assert rec['turns'] > 0
        assert rec['truncated'] is False
        assert isinstance(rec['rows'], int)
    assert sidecar['outcomes_sha256'] == rank_data.canonical_sha(sidecar['outcomes'])
    assert done['shard_outcomes_sha256']['train-0000'] == sidecar['outcomes_sha256']
    train_value_v2.shards(out, 'train')

    # Tampering with a sealed sidecar's winner (leaving NPZ and DONE.json intact) must fail closed.
    sidecar_path = out / 'train-0000.json'
    orig_text = sidecar_path.read_text()

    bad_winner = json.loads(orig_text)
    bad_winner['outcomes']['120']['winner'] = (bad_winner['outcomes']['120']['winner'] + 1) % 4
    sidecar_path.write_text(json.dumps(bad_winner))
    with pytest.raises(ValueError, match='outcomes hash differs from sidecar'):
        train_value_v2.shards(out, 'train')

    # Even recomputing sidecar outcomes_sha256 contradicts DONE.json's shard_outcomes_sha256.
    bad_winner['outcomes_sha256'] = rank_data.canonical_sha(bad_winner['outcomes'])
    sidecar_path.write_text(json.dumps(bad_winner))
    with pytest.raises(ValueError, match='contradicts sealed DONE.json'):
        train_value_v2.shards(out, 'train')

    # Tampering with sidecar bot_identity contradicts DONE.json's bot_identity.
    bad_bot = json.loads(orig_text)
    bad_bot['bot_identity'] = {**bad_bot['bot_identity'], 'checkpoint_sha256': '0' * 64}
    sidecar_path.write_text(json.dumps(bad_bot))
    with pytest.raises(ValueError, match='bot_identity contradicts sealed DONE.json'):
        train_value_v2.shards(out, 'train')

    # Stripping outcomes or bot_identity from a direct-shard sidecar fails closed.
    stripped = json.loads(orig_text)
    stripped.pop('outcomes')
    sidecar_path.write_text(json.dumps(stripped))
    with pytest.raises(ValueError, match='direct-shard outcomes metadata'):
        train_value_v2.shards(out, 'train')

    stripped_bot = json.loads(orig_text)
    stripped_bot.pop('bot_identity')
    sidecar_path.write_text(json.dumps(stripped_bot))
    with pytest.raises(ValueError, match='bot_identity seal'):
        train_value_v2.shards(out, 'train')

    # Restoring the sealed sidecar succeeds again.
    sidecar_path.write_text(orig_text)
    train_value_v2.shards(out, 'train')

    # Backward compatibility: a legacy DONE.json + sidecar without direct-shard metadata still passes.
    legacy_done = {'config': done['config'], 'shards': done['shards']}
    legacy_sidecar = json.loads(orig_text)
    for key in ('outcomes', 'outcomes_sha256', 'bot_identity'):
        legacy_sidecar.pop(key, None)
    (out / 'DONE.json').write_text(json.dumps(legacy_done))
    sidecar_path.write_text(json.dumps(legacy_sidecar))
    train_value_v2.shards(out, 'train')


def test_direct_shards_rejects_checkpoint_swap_after_parent_probe(tmp_path, monkeypatch):
    from catan_ai import tiles_value as tv
    if not (tv.TILES_V1.with_suffix('.npz').exists()
            and (ROOT / 'checkpoints' / 'value_tiles_va_t9.npz').exists()):
        pytest.skip('local tiles and T9 weights required for bundle-swap regression')

    # Copy Tiles bundle into an isolated stem, then swap it for T9 right after the parent probe.
    import shutil
    active = tmp_path / 'active_tiles'
    shutil.copy(tv.TILES_V1.with_suffix('.meta.json'), f'{active}.meta.json')
    shutil.copy(tv.TILES_V1.with_suffix('.npz'), f'{active}.npz')
    monkeypatch.setattr(tv, 'TILES_V1', active)

    t9_meta = (ROOT / 'checkpoints' / 'value_tiles_va_t9.meta.json').read_bytes()
    t9_npz = (ROOT / 'checkpoints' / 'value_tiles_va_t9.npz').read_bytes()

    orig_bot_id = direct_shards._bot_identity
    swapped = {'done': False}

    def probe_then_swap(policy, tiles_dtype=None):
        res = orig_bot_id(policy, tiles_dtype)
        if not swapped['done']:
            swapped['done'] = True
            Path(f'{active}.meta.json').write_bytes(t9_meta)
            Path(f'{active}.npz').write_bytes(t9_npz)
        return res

    # Run in-process via fake pool so monkeypatched TILES_V1 is visible to play_direct.
    class _InProcessPool:
        def __init__(self, n):
            self.n = n

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def map(self, fn, jobs, chunksize=1):
            return [fn(j) for j in jobs]

    monkeypatch.setattr(direct_shards, '_bot_identity', probe_then_swap)
    monkeypatch.setattr(_worker_env, 'Pool', _InProcessPool)

    cfg = {
        'policy': 'planner_pv2_tiles', 'max_turns': 10, 'point': 'end_turn',
        'stride': 4, 'shard_games': 1, 'split': {'train': [400, 1]},
    }
    cfg_path = tmp_path / 'swap.json'
    cfg_path.write_text(json.dumps(cfg))
    out = tmp_path / 'swap_out'
    with pytest.raises(ValueError, match='differs from declared'):
        direct_shards.main(['--config', str(cfg_path), '--output', str(out), '--workers', '1'])
    assert swapped['done'] is True
    assert not (out / 'train-0000.npz').exists()
    assert not (out / 'DONE.json').exists()


def test_shards_decodes_same_bytes_that_were_hashed_under_replacement(tmp_path, monkeypatch):
    cfg = {
        'policy': 'planner_offer_accept', 'max_turns': 1000, 'point': 'end_turn',
        'stride': 8, 'shard_games': 2, 'split': {'train': [140, 2]},
    }
    cfg_path = tmp_path / 'atomic_cfg.json'
    cfg_path.write_text(json.dumps(cfg))
    out = tmp_path / 'atomic_out'
    direct_shards.main(['--config', str(cfg_path), '--output', str(out), '--workers', '1'])

    baseline = train_value_v2.shards(out, 'train')
    npz_path = out / 'train-0000.npz'
    with np.load(npz_path) as z:
        flipped = {k: z[k].copy() for k in train_value_v2.ARRAYS}
    flipped['y'] = 1.0 - flipped['y']
    tampered_path = tmp_path / 'tampered.npz'
    np.savez(tampered_path, **flipped)
    tampered_bytes = tampered_path.read_bytes()

    # Simulate an adversary swapping train-0000.npz on disk immediately after read_bytes() captures it.
    orig_read_bytes = Path.read_bytes
    swapped = {'count': 0}

    def read_bytes_then_swap(self):
        data = orig_read_bytes(self)
        if self == npz_path and swapped['count'] == 0:
            swapped['count'] += 1
            self.write_bytes(tampered_bytes)
        return data

    monkeypatch.setattr(Path, 'read_bytes', read_bytes_then_swap)
    loaded = train_value_v2.shards(out, 'train')
    assert swapped['count'] == 1
    assert loaded['arrays_sha256'] == baseline['arrays_sha256']
    assert np.array_equal(loaded['y'], baseline['y'])

    # A subsequent load seeing the swapped file on disk must fail closed on SHA-256 mismatch.
    with pytest.raises(ValueError, match='NPZ bytes differ from the recorded SHA-256'):
        train_value_v2.shards(out, 'train')


def test_direct_shards_explicit_float32_spawned_workers_and_two_pass_parity(tmp_path):
    from catan_ai import tiles_value as tv
    if not (ROOT / 'checkpoints' / 'value_tiles_va_t9.npz').exists():
        pytest.skip('local T9 weights required for float32 spawned-worker regression')

    # Invalid tiles_dtype must be rejected before creating the output directory.
    bad_cfg = {
        'policy': 'planner_pv2_tiles_va_t9', 'max_turns': 10, 'point': 'end_turn',
        'stride': 4, 'shard_games': 1, 'split': {'train': [500, 1]}, 'tiles_dtype': 'float16',
    }
    bad_path = tmp_path / 'bad_dtype.json'
    bad_path.write_text(json.dumps(bad_cfg))
    bad_out = tmp_path / 'bad_out'
    with pytest.raises(ValueError, match='unsupported TilesValueNet dtype'):
        direct_shards.main(['--config', str(bad_path), '--output', str(bad_out), '--workers', '1'])
    assert not bad_out.exists()

    # Explicit float32 through spawned worker pool (--workers 2) matches post-#87 two-pass path bit-for-bit.
    seeds = [510, 511]
    direct_cfg = {
        'policy': 'planner_pv2_tiles_va_t9', 'max_turns': 400, 'point': 'end_turn',
        'stride': 4, 'shard_games': 2, 'split': {'train': [seeds[0], len(seeds)]},
        'tiles_dtype': 'float32',
    }
    direct_cfg_path = tmp_path / 'f32_direct.json'
    direct_cfg_path.write_text(json.dumps(direct_cfg))
    direct_out = tmp_path / 'f32_direct_out'
    direct_shards.main(['--config', str(direct_cfg_path), '--output', str(direct_out), '--workers', '2'])

    done = json.loads((direct_out / 'DONE.json').read_text())
    sidecar = json.loads((direct_out / 'train-0000.json').read_text())
    assert done['config']['tiles_dtype'] == 'float32'
    assert done['tiles_dtype'] == 'float32'
    assert done['bot_identity']['tiles_dtype'] == 'float32'
    assert sidecar['bot_identity']['tiles_dtype'] == 'float32'
    got = train_value_v2.shards(direct_out, 'train')
    assert len(got['y']) > 0

    # Compare against the two-pass rank_data + reencode_v2 path under the same tiles_dtype=float32 declaration.
    rank_cfg = {
        'policy': 'planner_pv2_tiles_va_t9', 'max_turns': 400, 'seeds': [seeds[0], len(seeds)],
        'decision_rate': 0.0, 'candidates': 4, 'playouts': 0, 'value_points': ['end_turn'],
        'split': {'train': [seeds[0], len(seeds)]}, 'tiles_dtype': 'float32',
    }
    rank_root = tmp_path / 'f32_rank'
    ident = rank_data.bind_manifest(rank_root, rank_data.run_identity(rank_cfg))
    assert ident['tiles_dtype'] == 'float32'
    games_dir = rank_root / 'games'
    games_dir.mkdir(parents=True, exist_ok=True)
    for s in seeds:
        rank_data.run_game((s, rank_cfg, str(games_dir / f'{s}.json'), ident['identity_sha256']))
    ref_results = [
        reencode_v2.replay((s, str(games_dir / f'{s}.json'), ident['identity_sha256'],
                            'end_turn', 4, 400, 'planner_pv2_tiles_va_t9', 'float32'))
        for s in seeds
    ]
    ref_out = tmp_path / 'f32_ref_out'
    ref_out.mkdir()
    reencode_v2.write_shard(ref_out, 'train', 0, seeds, ref_results)
    (ref_out / 'DONE.json').write_text(json.dumps({'config': {'split': {'train': [seeds[0], len(seeds)]}, 'shard_games': 2}}))
    ref = train_value_v2.shards(ref_out, 'train')
    for k in train_value_v2.ARRAYS:
        assert np.array_equal(got[k], ref[k]), f'float32 array {k} diverged between direct_shards and two-pass'
    assert tv.current_tiles_dtype() == 'float64'

