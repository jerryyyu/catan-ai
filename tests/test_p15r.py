"""P15r: P15's recipe plus strong-bot OpenHex replay setup rows (experiments/p15r.json)."""
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
CFG = json.loads((ROOT / 'experiments' / 'p15r.json').read_text())
P15 = json.loads((ROOT / 'experiments' / 'p15.json').read_text())
BOTS = [{'name': n} for n in ('daddy-o-0.9', 'catanrl-4p-greedy-v2', 'puffer-4p-v5s', 'catanai-r14')]
SPLIT = {'train': [100, 6], 'test': [106, 2]}


def test_p15r_is_the_p15_arm_plus_one_replay_root():
    arm, base = CFG['arms']['p15r'], P15['arms']['p15']
    assert list(CFG['arms']) == ['p15r']
    assert arm['data'] == base['data'] + ['replay_setup']
    assert arm['weight'] == {**base['weight'], 'replay_setup': 16.0}
    assert set(arm) == {'purpose', 'data', 'weight'}
    assert CFG['common'] == P15['common'] and CFG['selection'] == P15['selection']
    assert CFG['reference'] == P15['reference']
    for name in base['data']:
        assert CFG['roots'][name] == P15['roots'][name]
    for key in ('placement', 'noninferior_roots', 'gain_roots', 'gain_lcb_gt', 'lower_percentile'):
        assert CFG['gate'][key] == P15['gate'][key]


def test_replay_root_is_pinned_and_its_data_keys_match_the_sealed_config():
    pytest.importorskip('numpy')
    from train_value_v2 import DATA_KEYS
    root = CFG['roots']['replay_setup']
    decl = json.loads((ROOT / 'experiments' / root['declaration']).read_text())
    assert root['pin']['done_sha256'] == decl['done_sha256'] == \
        '16db0b1969917737c00ecb81e4a200df9e5faa07e7f9638f968a40654727a368'
    assert all(k in decl for k in DATA_KEYS)
    (lo, n), (tlo, tn) = decl['split']['train'], decl['split']['test']
    assert lo + n == tlo  # adjacent, disjoint seed blocks
    rows = root['rows']
    assert len(rows['bot_weight']) == 11 and set(rows['bot_weight'].values()) == {1.0}
    assert not any(b.startswith('catanai-') for b in rows['bot_weight'])
    assert len(rows['exclude_games']) == 40 and all(lo <= g < tlo + tn for g in rows['exclude_games'])
    rep = CFG['gate']['replay_reported']
    assert len(rep['unused_73_idx']) == 73 and set(rep['clean_40_idx']) <= set(rep['unused_73_idx'])
    assert not set(rep['clean_40_idx']) & (set(rep['goodsettler_test_idx']) | set(rows['exclude_games']))
    assert all(tlo <= g < tlo + tn for g in rep['unused_73_idx'])


def _write_root(base, rows_by_game, bots=BOTS, split=SPLIT, shard_games=3):
    """A sealed replay-format root: {game: [(bot, y), ...]} with x/y/game/leaf/shared/bot arrays."""
    np = pytest.importorskip('numpy')
    from train_value_v2 import expected_shards
    path = base / 'runs' / 'replay'
    path.mkdir(parents=True)
    config = {'roots': [{'games': 8}], 'point': 'setup', 'stride': 1, 'max_turns': None,
              'shard_games': shard_games, 'split': split}
    shards = {}
    for name in split:
        for stem, (a, b) in expected_shards(config, name).items():
            rows = [(g, bot, y) for g in range(a, b + 1) for bot, y in rows_by_game.get(g, [])]
            k = len(rows)
            arrays = {'x': np.arange(k * 3, dtype=np.float16).reshape(k, 3),
                      'y': np.array([r[2] for r in rows], np.uint8), 'game': np.array([r[0] for r in rows], np.int32),
                      'leaf': np.zeros(k, np.float32), 'shared': np.zeros(k, np.float32),
                      'bot': np.array([r[1] for r in rows], np.int16)}
            buf = io.BytesIO()
            np.savez(buf, **arrays)
            raw = buf.getvalue()
            (path / f'{stem}.npz').write_bytes(raw)
            digest = hashlib.sha256(raw).hexdigest()
            shards[stem] = digest
            meta = {'split': name, 'seeds': [a, b], 'rows': k, 'npz_sha256': digest,
                    'source_sha256': {str(s): '0' * 64 for s in range(a, b + 1)}}
            if k:
                meta['row_games'] = [int(min(r[0] for r in rows)), int(max(r[0] for r in rows))]
            (path / f'{stem}.json').write_text(json.dumps(meta))
    (path / 'DONE.json').write_text(json.dumps({'config': config, 'bots': bots, 'shards': shards}))
    exp = base / 'experiments'
    exp.mkdir()
    (exp / 'replay.json').write_text(json.dumps(config))
    done_sha = hashlib.sha256((path / 'DONE.json').read_bytes()).hexdigest()
    return path, done_sha


def _cfg(done_sha, bot_weight=None, exclude=(), pin=True):
    root = {'shards': 'replay', 'declaration': 'replay.json', 'validation_games': 0,
            'rows': {'bot_weight': bot_weight or {'daddy-o-0.9': 1.0, 'puffer-4p-v5s': 2.0},
                     'exclude_games': list(exclude)}}
    if pin:
        root['pin'] = {'done_sha256': done_sha}
    return {'roots': {'replay_setup': root}, 'common': {'validation_games': 1}, 'selection': []}


GAMES = {100: [(0, 1), (1, 0)], 101: [(2, 1), (3, 0)], 103: [(0, 0), (2, 0)], 105: [(1, 1), (0, 1)],
         106: [(0, 1), (2, 0)], 107: [(0, 0)]}


@pytest.fixture
def replay(tmp_path, monkeypatch):
    import value_arms as va
    monkeypatch.setattr(va, 'ROOT', tmp_path)
    path, done_sha = _write_root(tmp_path, GAMES)
    return va, tmp_path / 'runs', path, done_sha


def test_check_roots_refuses_a_root_whose_done_differs_from_the_pin(replay):
    va, runs, path, done_sha = replay
    assert va.check_roots(_cfg(done_sha), runs, ['replay_setup'])['replay_setup'][1] == SPLIT
    with pytest.raises(ValueError, match='done_sha256'):
        va.check_roots(_cfg('f' * 64), runs, ['replay_setup'])
    with pytest.raises(ValueError, match='done_sha256 pin'):
        va.check_roots(_cfg(done_sha, pin=False), runs, ['replay_setup'])
    done = json.loads((path / 'DONE.json').read_text())
    (path / 'DONE.json').write_text(json.dumps({**done, 'bots': list(reversed(BOTS))}))  # re-indexed bots
    with pytest.raises(ValueError, match='done_sha256'):
        va.check_roots(_cfg(done_sha), runs, ['replay_setup'])


def test_row_weights_are_bot_multipliers_and_drop_unnamed_bots_and_excluded_games(replay):
    np = pytest.importorskip('numpy')
    va, runs, path, done_sha = replay
    cfg = _cfg(done_sha, exclude=[105])
    w = va.row_weights(cfg, 'replay_setup', path)
    # train rows in stored order: games 100 (bots 0,1), 101 (2,3), 103 (0,2), 105 (1,0; excluded)
    assert w.tolist() == [1.0, 0.0, 2.0, 0.0, 1.0, 2.0, 0.0, 0.0]
    roots = va.check_roots(cfg, runs, ['replay_setup'])
    spec = {'data': ['replay_setup'], 'weight': {'replay_setup': 16.0}}
    (x, y, phase, weight, val, select), ident = va.load_bounded(cfg, spec, roots, 0)
    assert weight.tolist() == [16.0, 32.0, 16.0, 32.0] and y.tolist() == [1, 1, 0, 0]
    assert ident['replay_setup']['rows_kept'] == 4 and not val.any()
    (xs, ys, _, ws, _, _), _ = va.load(cfg, spec, roots, max_rows=100, seed=0)  # smoke path, same rows
    assert sorted(ws.tolist()) == sorted(weight.tolist()) and len(ys) == 4
    np.testing.assert_array_equal(np.sort(xs[:, 0]), np.sort(x[:, 0]))


def test_row_weights_refuse_unknown_bots_and_non_positive_weights(replay):
    va, _, path, done_sha = replay
    with pytest.raises(ValueError, match='exactly once'):
        va.row_weights(_cfg(done_sha, bot_weight={'not-a-bot': 1.0}), 'replay_setup', path)
    with pytest.raises(ValueError, match='positive'):
        va.row_weights(_cfg(done_sha, bot_weight={'daddy-o-0.9': 0.0}), 'replay_setup', path)


def test_split_is_by_game_and_no_test_game_reaches_training(replay):
    va, runs, path, done_sha = replay
    cfg = _cfg(done_sha, bot_weight={b['name']: 1.0 for b in BOTS})
    roots = va.check_roots(cfg, runs, ['replay_setup'])
    spec = {'data': ['replay_setup']}
    (x, y, *_), _ = va.load_bounded(cfg, spec, roots, 0)
    from train_value_v2 import shards
    games = shards(path, 'train')['game']
    lo, n = SPLIT['train']
    assert len(y) == 8 and games.min() >= lo and games.max() < lo + n
    assert not set(games.tolist()) & set(shards(path, 'test')['game'].tolist())


def test_a_train_shard_holding_a_test_game_is_refused(tmp_path, monkeypatch):
    import value_arms as va
    monkeypatch.setattr(va, 'ROOT', tmp_path)
    path, done_sha = _write_root(tmp_path, {100: [(0, 1)], 106: [(0, 1)]}, split={'train': [100, 7], 'test': [106, 2]})
    with pytest.raises(ValueError, match='overlap'):
        va.row_weights(_cfg(done_sha), 'replay_setup', path)


def test_declared_strong_bots_follow_the_train_split_rule_on_the_real_root():
    """Local only: recompute >= 100 train seats and train seat win rate >= .30 from the sealed train shards."""
    pytest.importorskip('numpy')
    path = Path(os.environ.get('P15R_REPLAY_ROOT', ROOT / 'runs' / 'openhex-replay-full-setup'))
    if not (path / 'DONE.json').exists():
        pytest.skip('replay setup root not present (third-party data stays local)')
    from train_value_v2 import iter_shards
    names = [b['name'] for b in json.loads((path / 'DONE.json').read_text())['bots']]
    seat = {}
    for a in iter_shards(path, 'train', {}, ('bot', 'seat')):
        for g, s, b, y in zip(a['game'].tolist(), a['seat'].tolist(), a['bot'].tolist(), a['y'].tolist()):
            seat[(g, s)] = (b, y)
    agg = {}
    for b, y in seat.values():
        n, w = agg.get(b, (0, 0))
        agg[b] = (n + 1, w + y)
    strong = {names[b] for b, (n, w) in agg.items() if n >= 100 and w / n >= 0.30 and not names[b].startswith('catanai-')}
    assert strong == set(CFG['roots']['replay_setup']['rows']['bot_weight'])
    assert {k: v['train_seats'] for k, v in CFG['strong_bots_train_split'].items()} == \
        {names[b]: agg[b][0] for b in agg if names[b] in strong}
