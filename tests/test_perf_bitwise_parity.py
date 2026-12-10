"""Parity and regression tests for bitwise-identical perf and JSettlers streaming."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys

import pytest

from catan_ai.encoding import CARDS, encode, encode_world, encode_world_purchase_variants
from catan_ai.engine import Game, Resource
from catan_ai.observation import Observation
from catan_ai.parameter_planner import DEFAULT
from catan_ai.experiments import source_files
from catan_ai import tiles_value as tv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
import jsettlers_smoke as smoke  # noqa: E402


def _midgame(seed=777):
    from catan_ai.bots import make_policy
    game = Game.new(list('abcd'), seed)
    bots = [make_policy('tactical', seed * 13 + s + 1) for s in range(4)]
    for _ in range(180):
        if game.winner is not None:
            break
        seat = game.current
        view = Observation.for_policy(game, seat, bots[seat])
        game.apply(seat, bots[seat].choose(view, seat))
    return game


def test_game_clone_matches_deepcopy_state():
    game = _midgame(777)
    ref = deepcopy(game, {id(game.board): game.board})
    cloned = game.clone(copy_rng=True, copy_events=True)
    assert cloned.board is game.board
    assert cloned.rng is not game.rng and cloned.rng.getstate() == ref.rng.getstate()
    assert cloned.turn == ref.turn and cloned.phase == ref.phase and cloned.robber_tile == ref.robber_tile
    assert cloned.road_lengths == ref.road_lengths and cloned.deck == ref.deck
    assert len(cloned.events) == len(ref.events)
    for cp, rp in zip(cloned.players, ref.players):
        assert cp.resources == rp.resources and cp.roads == rp.roads
        assert cp.settlements == rp.settlements and cp.cities == rp.cities
        assert cp.development == rp.development and cp.knights == rp.knights
    # Mutating cloned player containers never mutates the original.
    cloned.players[0].resources[Resource.ORE] += 5
    cloned.players[0].roads.add((0, 1))
    assert game.players[0].resources[Resource.ORE] == ref.players[0].resources[Resource.ORE]
    assert (0, 1) not in game.players[0].roads or (0, 1) in ref.players[0].roads

    # Partial copy_seats shares untouched seats and clones only requested seats.
    partial = game.clone(copy_seats=(1,))
    assert partial.players[0] is game.players[0]
    assert partial.players[1] is not game.players[1]


def test_encode_world_and_purchase_variants_match_reference_encode():
    game = _midgame(779)
    for seat in range(4):
        obs = Observation.from_game(game, seat, include_events=False)
        assert encode_world(game, seat) == encode(obs, game)
        variants = encode_world_purchase_variants(game, seat, CARDS)
        for card, got in zip(CARDS, variants):
            copy_game = deepcopy(game, {id(game.board): game.board})
            copy_game.players[seat].development.append((card, game.turn))
            want = encode(Observation.from_game(copy_game, seat, include_events=False), copy_game)
            assert got == want


def test_jsettlers_streaming_board_ids_and_server_games(tmp_path):
    bridge_log = tmp_path / 'bridge.jsonl'
    b1 = {'hexes': [1, 2], 'ports': [3]}
    b2 = {'hexes': [4, 5], 'ports': [6]}
    rows = [
        {'request': {'kind': 'decide', 'game': '~botsOnly~1', 'board': b1}},
        {'request': {'kind': 'decide', 'game': '~botsOnly~1', 'board': {'hexes': [99], 'ports': []}}},
        'not valid json',
        {'request': {'kind': 'health'}},
        {'request': {'kind': 'decide', 'game': '~botsOnly~2', 'board': b2}},
    ]
    with bridge_log.open('w') as f:
        for r in rows:
            f.write((r if isinstance(r, str) else json.dumps(r)) + '\n')
    ids = smoke.board_ids(bridge_log)
    assert set(ids) == {'~botsOnly~1', '~botsOnly~2'}
    assert ids['~botsOnly~1'] != ids['~botsOnly~2']

    server_log = tmp_path / 'server.log'
    server_log.write_text(
        'catanai-config seed=42\n'
        'catanai-robot name=robot 1 strategy=SMART\n'
        '*** robot 1 joined the game ~botsOnly~1 at 00:00\n'
        'catanai-seed game=~botsOnly~1 game_seed=100\n'
        'catanai-dice game=~botsOnly~1 roll=1 turn=1 pn=0 dice=7\n'
    )
    sg = smoke.server_games(server_log)
    assert sg['_config'] == {'seed': '42'}
    assert sg['~botsOnly~1']['game_seed_logged'] == 100
    assert sg['~botsOnly~1']['dice'] == ['1:1:0:7']
    assert sg['~botsOnly~1']['robot_strategies'] == {'robot 1': 'SMART'}


@pytest.mark.skipif(not tv.TILES_V1.with_suffix('.npz').exists(), reason='local tiles weights missing')
def test_load_tiles_value_net_caches_and_detects_tampering(tmp_path, monkeypatch):
    path = tmp_path / 'model.json'
    path.write_text(json.dumps({'schema': 1, 'weights': DEFAULT, 'source': source_files()}))
    monkeypatch.setenv('CATAN_PARAMETER_MODEL', str(path))

    stem = tmp_path / 'value_tiles_v1'
    shutil.copy(tv.TILES_V1.with_suffix('.meta.json'), f'{stem}.meta.json')
    shutil.copy(tv.TILES_V1.with_suffix('.npz'), f'{stem}.npz')
    net1 = tv.load_tiles_value_net(stem)
    net2 = tv.load_tiles_value_net(stem)
    assert net1 is net2

    raw = bytearray(Path(f'{stem}.npz').read_bytes())
    raw[len(raw) // 2] ^= 1
    Path(f'{stem}.npz').write_bytes(bytes(raw))
    with pytest.raises(ValueError, match='do not match their metadata'):
        tv.load_tiles_value_net(stem)


@pytest.mark.skipif(not tv.TILES_V1.with_suffix('.npz').exists(), reason='local tiles weights missing')
def test_load_tiles_value_net_atomic_across_bundle_replacement_and_rollback(tmp_path, monkeypatch):
    # Prepare two valid bundles: A (value_tiles_v1) and B (t9 if present, else a distinct valid export).
    stem_a = tv.TILES_V1
    meta_a_bytes = Path(f'{stem_a}.meta.json').read_bytes()
    npz_a_bytes = Path(f'{stem_a}.npz').read_bytes()
    meta_a = json.loads(meta_a_bytes)

    t9_stem = ROOT / 'checkpoints' / 'value_tiles_va_t9'
    if t9_stem.with_suffix('.npz').exists() and t9_stem.with_suffix('.meta.json').exists():
        meta_b_bytes = Path(f'{t9_stem}.meta.json').read_bytes()
        npz_b_bytes = Path(f'{t9_stem}.npz').read_bytes()
    else:
        meta_b = dict(meta_a, tag='replacement-bundle-b')
        meta_b_bytes = json.dumps(meta_b).encode('utf-8')
        npz_b_bytes = npz_a_bytes
    meta_b_parsed = json.loads(meta_b_bytes)

    target = tmp_path / 'active_tiles'
    meta_path = Path(f'{target}.meta.json')
    npz_path = Path(f'{target}.npz')
    meta_path.write_bytes(meta_a_bytes)
    npz_path.write_bytes(npz_a_bytes)

    # Simulate a concurrent replacement to bundle B immediately after the initial NPZ byte read on a cache miss.
    orig_read_bytes = Path.read_bytes
    swapped = {'done': False}

    def racy_read_bytes(self):
        data = orig_read_bytes(self)
        if not swapped['done'] and self.resolve() == npz_path.resolve():
            swapped['done'] = True
            meta_path.write_bytes(meta_b_bytes)
            npz_path.write_bytes(npz_b_bytes)
        return data

    monkeypatch.setattr(Path, 'read_bytes', racy_read_bytes)
    net_a = tv.load_tiles_value_net(target)
    assert swapped['done'] is True
    assert net_a.meta == meta_a

    # While bundle B is on disk, lookup returns bundle B (not A).
    monkeypatch.setattr(Path, 'read_bytes', orig_read_bytes)
    net_b = tv.load_tiles_value_net(target)
    assert net_b.meta == meta_b_parsed
    assert net_b is not net_a

    # After rollback to bundle A, lookup must return bundle A (never B cached under A's key).
    meta_path.write_bytes(meta_a_bytes)
    npz_path.write_bytes(npz_a_bytes)
    net_a_after = tv.load_tiles_value_net(target)
    assert net_a_after is net_a
    assert net_a_after.meta == meta_a
