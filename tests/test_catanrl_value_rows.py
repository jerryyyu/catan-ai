import json
from pathlib import Path

import numpy as np
import pytest

from scripts import catanrl_value_rows as cvr
from tools.openhex.client import REFERENCE

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / 'fixtures/openhex/archive/replays'
FAITHFUL = ('33530b7f8a7a4ab4', '4663555a74684eee')
needs_openhex = pytest.mark.skipif(not (REFERENCE / 'openhex/engine.py').exists(), reason='requires pinned OpenHex')


def catanrl_like(game_id, seed):
    """A fixture replay relabelled as a catanrl corpus game (seat bot ids, a seed)."""
    replay = json.loads((FIXTURES / f'{game_id}.json').read_text())
    replay['seed'] = seed
    for seat, player in enumerate(replay['players']):
        bot = f'greedy-seat-{seat}'
        if player['botId'] == replay['winnerBotId']:
            replay['winnerBotId'] = bot
        player['botId'] = bot
    return replay


@needs_openhex
@pytest.mark.parametrize('game_id', FAITHFUL)
def test_native_replay_reproduces_the_reference_game(game_id):
    from tools.openhex.client import reference  # noqa: F401 (the pinned engine imports)
    from scripts.openhex_replay_rows import fold
    replay = catanrl_like(game_id, 7)
    snapshots, final = fold(replay)
    game, seats = cvr.native_replay(replay)
    assert seats.color(game.winner) == final.winner.value
    assert game.turn == len(snapshots)  # one native end_turn per logged turnEnded
    assert game.players[game.winner].points >= 10


@needs_openhex
def test_unreplayable_game_fails_closed():
    replay = json.loads((FIXTURES / '0c893bdc1be24398.json').read_text())
    with pytest.raises(cvr.NativeReplayError, match='playerLeft'):
        cvr.native_replay(replay)


@needs_openhex
def test_tampered_log_is_refused():
    replay = catanrl_like(FAITHFUL[0], 7)
    stolen = next(e for e in replay['events'] if e['type'] == 'resourceStolen')
    victim_hand_free = {'wood', 'brick', 'sheep', 'wheat', 'ore'} - {stolen['resource']}
    stolen['resource'] = sorted(victim_hand_free)[0]
    with pytest.raises(ValueError):
        cvr.native_replay(replay)


@needs_openhex
@pytest.mark.parametrize('seed', [9, 10, 11])
def test_rows_mirror_direct_shards_end_turn_stride(seed):
    world_of, stub = cvr.policy_world('planner_pv2_tiles_p1et_t12dev_explore')
    replay = catanrl_like(FAITHFUL[1], seed)
    rows, stats = cvr.game_rows(replay, 3, world_of, stub)
    offset = seed % 3
    assert stats['rows'] == len(rows) == len([k for k in range(stats['end_turns']) if k % 3 == offset])
    assert all(x.shape == (1324,) and x.dtype == np.float16 for _, _, _, x, _ in rows)
    winner_bot = replay['winnerBotId']
    assert all(y == int(bot == winner_bot) for _, _, bot, _, y in rows)
    turns = [turn for turn, *_ in rows]
    assert turns == sorted(turns) and len(set(turns)) == len(turns)


@needs_openhex
def test_rows_see_only_the_actor_view():
    """Boundary: rows are unchanged when an opponent's hidden cards are scrambled at the moment of the row."""
    from catan_ai.encoding import encode
    from catan_ai.engine import Resource
    from catan_ai.observation import Observation
    world_of, stub = cvr.policy_world('planner_pv2_tiles_p1et_t12dev_explore')
    replay = catanrl_like(FAITHFUL[0], 3)
    checked = []

    def on_end_turn(game, seat):
        if len(checked) >= 6 or game.turn < 8:
            return
        x = encode(Observation.for_policy(game, seat, stub), world_of(Observation.for_policy(game, seat, stub)))
        other = (seat + 1) % 4
        saved_hand = dict(game.players[other].resources)
        saved_dev = list(game.players[other].development)
        total = sum(saved_hand.values())
        game.players[other].resources = {r: 0 for r in Resource}
        game.players[other].resources[Resource.ORE] = total
        game.players[other].development = [('victory_point', -1)] * len(saved_dev)
        try:
            view = Observation.for_policy(game, seat, stub)
            assert np.array_equal(np.asarray(encode(view, world_of(view))), np.asarray(x))
        finally:
            game.players[other].resources = saved_hand
            game.players[other].development = saved_dev
        checked.append(seat)

    cvr.native_replay(replay, on_end_turn)
    assert len(checked) == 6


@needs_openhex
def test_shard_is_a_train_value_v2_root(tmp_path):
    from scripts.train_value_v2 import iter_shards
    import hashlib
    items = []
    for k, game_id in enumerate(FAITHFUL):
        replay = catanrl_like(game_id, 20 + k)
        raw = json.dumps(replay).encode()
        items.append((500 + k, {'id': game_id, 'seed': 20 + k, 'sha256': hashlib.sha256(raw).hexdigest()}, raw))
    stem, digest, rows, _ = cvr.convert_shard(tmp_path, 'train', 0, (500, 501), items, 3,
                                              'planner_pv2_tiles_p1et_t12dev_explore')
    done = {'config': {'split': {'train': [500, 2]}, 'shard_games': 2}, 'shards': {stem: digest}}
    (tmp_path / 'DONE.json').write_text(json.dumps(done))
    info = {}
    arrays, = list(iter_shards(tmp_path, 'train', info))
    assert len(arrays['y']) == rows > 0 and set(arrays['game']) == {500, 501}
    assert np.isnan(arrays['leaf']).all() and arrays['x'].shape[1] == 1324


def test_world_binding_is_declared_only_for_the_t14_policy():
    with pytest.raises(ValueError):
        cvr.policy_world('planner_pv2_tiles_va_t9')


def test_data_declaration_keeps_catanrl_dev_and_test_out_of_training():
    cfg = cvr.load_config(ROOT / 'experiments/value-data-catanrl-tiles.json')
    assert cfg['status'] == 'ready'
    (lo, n), (t_lo, t_n) = cfg['split']['train'], cfg['split']['test']
    corpus, = cfg['roots']
    c_train, c_test = corpus['corpus_split']['train'], corpus['corpus_split']['test']
    assert t_lo == lo + n and n <= c_train[1] and t_n == c_test[1]  # train budget inside corpus train; its test intact
    assert cfg['stride'] == 3 and cfg['point'] == 'end_turn'


def test_t15c_is_t15s_plus_catanrl():
    import scripts.value_arms as va
    t15 = json.loads((ROOT / 'experiments/value-t15.json').read_text())
    t15c = json.loads((ROOT / 'experiments/value-t15c.json').read_text())
    common, spec = va.arm_spec(t15c, 't15c')
    s_common, s_spec = va.arm_spec(t15, 't15s')
    assert common == s_common and 'init_from' not in spec
    assert spec['data'] == s_spec['data'] + ['catanrl'] and t15c['selection'] == t15['selection']
    assert {k: t15c['roots'][k] for k in t15['roots']} == t15['roots']
    assert t15c['reference'] == t15['reference']
    gate = t15c['gate']
    assert gate['tests'] == t15['gate']['tests'] and gate['all_arms'] == t15['gate']['all_arms']
    assert set(gate['control']['tests']) == set(t15['gate']['tests']) and gate['control']['arm'] == 't15s'
    assert gate['reported_tests'] == ['catanrl'] and 'catanrl' not in gate['tests']
    data = json.loads((ROOT / 'experiments' / t15c['roots']['catanrl']['declaration']).read_text())
    assert data['producer'] == 'scripts/catanrl_value_rows.py'


def test_gate_control_checks():
    from scripts.value_arms_gate import verdict
    gate = json.loads((ROOT / 'experiments/value-t15c.json').read_text())['gate']
    good = {'lcb_1pct': 0.001}
    parts = {root: good for root in gate['tests']}
    parts['control'] = {root: good for root in gate['control']['tests']}
    xe = {'eligible_for_next_gate': True, 'pick_minus_served': 0.0}
    checks, passed = verdict('t15c', gate, parts, xe, xe, [])
    assert passed and all(f'control_{r}_auc' in checks for r in gate['control']['tests'])
    parts['control']['t13'] = {'lcb_1pct': -0.006}
    checks, passed = verdict('t15c', gate, parts, xe, xe, [])
    assert passed is False and checks['control_t13_auc'] is False
    del parts['control']
    assert verdict('t15c', gate, parts, xe, xe, [])[1] is None


def test_producer_refuses_a_predeclared_declaration(tmp_path):
    cfg = {**cvr.load_config(ROOT / 'experiments/value-data-catanrl-tiles.json'), 'status': 'predeclared'}
    with pytest.raises(ValueError, match='ready'):
        cvr.run(cfg, tmp_path, tmp_path, tmp_path / 'out', 1)
    assert not (tmp_path / 'out').exists()


@needs_openhex
def test_extra_old_copy_of_a_fresh_development_card_is_refused():
    """Codex HOLD on #401: OpenHex devCards already count cards bought this turn, so a native hand holding an
    extra old copy of a fresh card must not pass the comparison (fixture 33530b7f8a7a4ab4, event 23)."""
    from collections import Counter
    replay = catanrl_like(FAITHFUL[0], 7)
    seen = []

    def on_compared(table, state_json, j):
        if j != 23:
            return
        p = next(p for p in state_json['players'] if table.seat(p['color']) == 0)
        assert p['devCards'] == p['devCardsBoughtThisTurn'] == {'roadBuilding': 1}
        assert Counter(c for c, _ in table.game.players[0].development) == {'road_building': 1}
        table.game.players[0].development.append(('road_building', -1))
        with pytest.raises(cvr.NativeReplayError, match='seat 0 development'):
            table.compare(state_json)
        table.game.players[0].development.pop()
        table.compare(state_json)
        seen.append(j)

    cvr.native_replay(replay, on_compared=on_compared)
    assert seen == [23]


def _fake_corpus(tmp_path, monkeypatch, n_train=10, n_test=3):
    """A manifest-only corpus: ``jobs`` is replaced by its seed-ordered (record, raw) stream."""
    import scripts.openhex_catanrl_value_rows as ocv
    manifest = {'kind': 'openhex-catanrl-corpus-v1', 'index_sha256': 'i', 'split': {'train': [0, n_train],
                'test': [n_train, n_test]}, 'identity': {'openhex': {'commit': 'c'}}}
    (tmp_path / 'DONE.json').write_text(json.dumps(manifest))
    records = [({'split': 'train', 'index': i}, b'') for i in range(n_train)]
    records += [({'split': 'test', 'index': n_train + j}, b'') for j in range(n_test)]
    monkeypatch.setattr(ocv, 'jobs', lambda corpus, shards, manifest: iter(records))
    from scripts.artifact_guard import sha256
    return {'corpus_done_sha256': sha256(tmp_path / 'DONE.json'), 'index_sha256': 'i',
            'corpus_split': manifest['split'], 'openhex_commit': 'c'}


def test_selection_reads_a_disjoint_corpus_train_range(tmp_path, monkeypatch):
    """value-data-catanrl-tiles-all.json: corpus_train [first, count] maps train index first+i to lo+i, no test rows;
    without corpus_train the first budget games and the corpus test are selected exactly as before."""
    pin = _fake_corpus(tmp_path, monkeypatch)
    base = {'roots': [pin], 'split': {'train': [500, 4], 'test': [504, 3]}}
    assert [(g, r['index']) for g, r, _ in cvr.selected(base, tmp_path, tmp_path)] == \
        [(500, 0), (501, 1), (502, 2), (503, 3), (504, 10), (505, 11), (506, 12)]
    rest = {'roots': [{**pin, 'corpus_train': [4, 6]}], 'split': {'train': [900, 6]}}
    assert [(g, r['index']) for g, r, _ in cvr.selected(rest, tmp_path, tmp_path)] == \
        [(900 + i, 4 + i) for i in range(6)]
    for bad in ([4, 7], [5, 6], [-1, 6]):   # past the corpus train games, or not the declared budget
        with pytest.raises(ValueError, match='corpus train range'):
            list(cvr.selected({**rest, 'roots': [{**pin, 'corpus_train': bad}]}, tmp_path, tmp_path))


def test_rest_declaration_covers_the_unused_corpus_train_games():
    """The -all root reads corpus train games 200,000-379,999 (the 200k root's unused reserve), under game ids
    disjoint from the 200k root's train and test ids, with every other data key as the 200k root."""
    base = cvr.load_config(ROOT / 'experiments/value-data-catanrl-tiles.json')
    rest = cvr.load_config(ROOT / 'experiments/value-data-catanrl-tiles-all.json')
    corpus, = base['roots']
    r_corpus, = rest['roots']
    assert {k: v for k, v in r_corpus.items() if k != 'corpus_train'} == corpus
    first, count = r_corpus['corpus_train']
    assert first == base['split']['train'][1] and first + count == corpus['corpus_split']['train'][1]
    assert list(rest['split']) == ['train'] and rest['split']['train'][1] == count
    lo = rest['split']['train'][0]
    used = [range(a, a + n) for a, n in base['split'].values()]
    assert all(lo + count <= u.start or lo >= u.stop for u in used)
    for key in ('point', 'stride', 'max_turns', 'shard_games', 'world_policy', 'producer'):
        assert rest[key] == base[key]
    assert rest['status'] == 'ready'  # Jerry approved 2026-12-14
