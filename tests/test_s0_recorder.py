"""Distillation S0 recorder: trace identity, join integrity and the private-information boundary."""
import gzip
import json
import functools
import random
import sys
from copy import deepcopy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from catan_ai.engine import RESOURCES, Game  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from scripts import s0_recorder as s0  # noqa: E402
from scripts.direct_shards import _verified_record  # noqa: E402

SEEDS = (31200100, 31200101, 31200102, 31200103)  # inside no declared block; tests only


def _cheap_game(seed, steps=None):
    """A seeded random-legal game: (game, moves, sidecar rows) with forced/skipped rows only."""
    rng = random.Random(seed)
    players = [f'r-{i}' for i in range(4)]
    game = Game.new(players, seed)
    moves, rows = [], []
    while game.winner is None and game.turn < 400 and (steps is None or len(moves) < steps):
        seat = game.current
        view = Observation.from_game(game, seat)
        menu = [dict(a) for a in view.actions]
        legal = [a for a in menu if a['type'] != 'offer_trade'] or menu
        action = rng.choice(legal)
        rows.append({'schema': s0.SCHEMA, 'game_id': f'{seed}:r0', 'seed': seed, 'rotation': 0,
                     'decision_index': len(moves), 'seat': seat, 'turn': game.turn, 'phase': game.phase,
                     'legal_actions': menu, 'action': action, 'menu_size': len(menu), 'submitted': menu.index(action),
                     'obs_sha256': s0.obs_digest(view), 'kind': 'forced' if len(menu) == 1 else 'skipped',
                     'source': 'single_legal_action' if len(menu) == 1 else 'served', **s0.unsearched()})
        moves.append([seat, action, {}])
        game.apply(seat, action)
    return game, moves, rows, players


def _write(tmp_path, records, rows):
    replay, sidecar = tmp_path / 'replay.actions.jsonl.gz', tmp_path / 'sidecar.jsonl'
    with gzip.open(replay, 'wt') as stream:
        stream.write(''.join(r + '\n' for r in records))
    sidecar.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return replay, sidecar


@pytest.fixture
def cheap_run(tmp_path):
    game, moves, rows, players = _cheap_game(31200200, steps=300)
    record = _verified_record(31200200, players, game, moves, 'random', {})
    return tmp_path, [record], rows


def test_join_integrity_and_drift_fails_closed(cheap_run):
    tmp_path, records, rows = cheap_run
    assert any(r['kind'] == 'forced' for r in rows) and any(r['kind'] == 'skipped' for r in rows)
    assert s0.verify_join(*_write(tmp_path, records, rows)) == len(rows)
    corrupted = deepcopy(rows)
    corrupted[40]['decision_index'] += 1
    with pytest.raises(ValueError):
        s0.verify_join(*_write(tmp_path, records, corrupted))
    forced = next(i for i, r in enumerate(rows) if r['kind'] == 'forced')
    with pytest.raises(ValueError, match='no sidecar row'):
        s0.verify_join(*_write(tmp_path, records, rows[:forced] + rows[forced + 1:]))
    shifted = deepcopy(rows)
    shifted[50]['submitted'] = (shifted[50]['submitted'] + 1) % max(2, shifted[50]['menu_size'])
    with pytest.raises(ValueError):
        s0.verify_join(*_write(tmp_path, records, shifted))
    extra = rows + [dict(rows[0], game_id='1:r0')]
    with pytest.raises(ValueError, match='join no replay'):
        s0.verify_join(*_write(tmp_path, records, extra))


def _perturb_private(game, seat):
    """Change only what ``seat`` cannot see: opponents' hand composition and dev card types, and the deck order."""
    other = deepcopy(game)
    rng = random.Random(7)
    for i, p in enumerate(other.players):
        if i == seat:
            continue
        total = sum(p.resources.values())
        hand = {r: 0 for r in RESOURCES}
        for _ in range(total):
            hand[rng.choice(RESOURCES)] += 1
        p.resources = hand
        p.development = [('victory_point' if card != 'victory_point' else 'knight', turn) for card, turn in p.development]
    other.deck = list(reversed(other.deck))
    rng.shuffle(other.deck)
    return other


def test_obs_digest_reads_only_the_public_actor_observation():
    game, *_ = _cheap_game(31200201, steps=250)
    seat = game.current
    digest = s0.obs_digest(Observation.from_game(game, seat))
    other = _perturb_private(game, seat)
    assert other.deck != game.deck or not game.deck
    assert s0.obs_digest(Observation.from_game(other, seat)) == digest
    own = deepcopy(game)
    hand = own.players[seat].resources
    if sum(hand.values()):
        give = next(r for r in RESOURCES if hand[r])
        hand[give] -= 1
        hand[next(r for r in RESOURCES if r != give)] += 1
        assert s0.obs_digest(Observation.from_game(own, seat)) != digest
    with pytest.raises(TypeError):
        s0.obs_digest(game)


def _release13():
    pytest.importorskip('torch')
    from catan_ai import hybrid_serving as hs
    try:
        hs.resolve(hs.PRIMARY)
    except ValueError:
        pytest.skip('Release 13 exports not installed')
    sys.path.insert(0, str(ROOT))


@functools.lru_cache(maxsize=1)
def _recorded(seed):
    moves, trace, rows, game, _ = s0.play(seed, record=True)
    return moves, trace, rows, game


@pytest.mark.parametrize('seed', SEEDS)
def test_recorded_trace_equals_unrecorded_release13(seed, tmp_path):
    _release13()
    moves, trace, rows, game = _recorded(seed)
    assert trace == s0.trace_sha(seed)
    assert len(rows) == len(moves) and [r['decision_index'] for r in rows] == list(range(len(moves)))
    searched = [r for r in rows if r['kind'] == 'searched']
    assert searched and any(r['kind'] == 'forced' for r in rows)
    for r in searched:
        if not r['overridden']:
            assert r['submitted'] == r['first_moves'][r['chosen']]
        for p in r['plans']:
            if all(isinstance(p[k], float) for k in ('raw', 'final')):
                assert p['final'] == pytest.approx(p['raw'] + p['road_bias'] - p['penalty'], abs=1e-9)
                assert 0 <= p['penalty'] <= 0.15 and p['log_prior'] <= 0
    record = _verified_record(seed, [f'{s0.POLICY}-{i}' for i in range(4)], game, moves, s0.POLICY, {})
    assert s0.verify_join(*_write(tmp_path, [record], rows)) == len(rows)


def test_search_record_ignores_private_information():
    _release13()
    game = Game.new([f'{s0.POLICY}-{i}' for i in range(4)], SEEDS[0])
    driver = s0.make_bots(SEEDS[0], record=True)
    while True:  # play to the first searched decision after the opening
        seat = game.current
        view = Observation.from_game(game, seat)
        action = driver[seat].choose(view, seat)
        if game.turn >= 20 and driver[seat].last_capture['picks']:
            break
        game.apply(seat, action)
    other = _perturb_private(game, seat)
    records = []
    for state in (game, other):  # fresh, identically seeded recorders on the true and the perturbed game
        bot = s0.make_bots(SEEDS[0], record=True)[seat]
        obs = Observation.from_game(state, seat)
        chosen = bot.choose(obs, seat)
        records.append((chosen, s0.obs_digest(obs), s0.search_record(bot.last_capture, obs, chosen, bot.cfg)))
    assert records[0] == records[1] and records[0][2][0] == 'searched'


def test_rows_round_trip_through_the_s1_targets():
    """Feed recorded Release 13 rows to #324's ``joint_search_twin.targets`` (skips until it is on the tree)."""
    _release13()
    twin = pytest.importorskip('scripts.joint_search_twin')
    *_, rows, _ = _recorded(SEEDS[0])
    built = 0
    for r in rows:
        if r['submitted'] is None:  # an offer the menu does not enumerate: never a plain searched target
            assert r['kind'] != 'searched' or r['overridden']
            continue
        if not all(isinstance(x, float) for x in r['scores']):
            assert 'inf' in r['scores']  # an immediate win; the join decides how to treat it
            continue
        out = twin.targets(r['menu_size'], r['submitted'], r['first_moves'], r['scores'], r['chosen'],
                           temperature=1.0, overridden=r['overridden'])
        if r['kind'] != 'searched':
            assert out is None
        elif out is not None:
            built += 1
            assert out.menu_size == r['menu_size'] and r['submitted'] in out.support
            assert out.hard[out.support.index(r['submitted'])] == 1.0 and abs(sum(out.soft) - 1) < 1e-9
    assert built > 0


# ------------------------------------------------------------------------------------------------ bulk declaration
BULK = json.loads((ROOT / 'experiments' / 's0-bulk.json').read_text())


def test_bulk_shards_tile_exact_disjoint_blocks():
    """Every train/DEV seed lands in exactly one bounded shard; the reserve and fixture are never produced."""
    split, size = BULK['split'], BULK['shard_games']
    assert split['train'][1] == 18432 and split['dev'][1] == 2048 and size == 64
    covered = {}
    for role in BULK['shard_roles']:
        index, seeds = 0, []
        while True:
            try:
                got, start, count = s0.shard_range(BULK, (role, index))
            except ValueError:
                break
            assert got == role and 0 < count <= size
            seeds.extend(range(start, start + count))
            index += 1
        assert index == BULK['shards'][role]
        assert seeds == list(range(split[role][0], split[role][0] + split[role][1]))
        covered[role] = set(seeds)
    blocks = [set(range(s, s + c)) for s, c in split.values()] + [set(range(31200000, 31200006))]
    assert sum(map(len, blocks)) == len(set().union(*blocks))
    with pytest.raises(ValueError):
        s0.shard_range(BULK, ('reserve', 0))
    for bad in (('train', -1), ('dev', 32), ('train', True), ('fixture', 0)):
        with pytest.raises(ValueError):
            s0.shard_range(BULK, bad)
    with pytest.raises(ValueError, match='--shard'):
        s0.shard_range(BULK)


def test_bulk_blocks_pass_the_s1_splits_check():
    """#332's exact-count, fixture-disjoint, no-leakage check (skips until it is on the tree)."""
    split = BULK['split']
    fit = pytest.importorskip('scripts.joint_search_twin_fit')
    fit.splits(range(split['train'][0], split['train'][0] + 18432), range(split['dev'][0], split['dev'][0] + 2048))


def test_shard_range_keeps_the_fixture_form_and_short_last_shard():
    fixture = json.loads((ROOT / 'experiments' / 's0-recorder-fixture.json').read_text())
    assert s0.shard_range(fixture) == ('fixture', 31200000, 6)
    cfg = {'split': {'train': [100, 10]}, 'shard_roles': ['train'], 'shard_games': 4}
    assert [s0.shard_range(cfg, ('train', i)) for i in range(3)] == [('train', 100, 4), ('train', 104, 4),
                                                                      ('train', 108, 2)]


def test_bulk_pins_dtype_kernel_and_truncation():
    assert BULK['status'] == 'ready' and BULK['tiles_dtypes'] == ['float32']
    assert BULK['tiles_accel'] is True and BULK['fail_on_truncation'] is True and BULK['rotation'] == 0
    assert BULK['afterstates'] is True and '--afterstates' in BULK['launch']['command']
    s0.check_pins(BULK, 'float32', {'CATAN_TILES_ACCEL': '1'}, afterstates=True)
    for dtype, env in (('float64', {'CATAN_TILES_ACCEL': '1'}), ('float32', {}), ('float32', {'CATAN_TILES_ACCEL': '0'})):
        with pytest.raises(ValueError):
            s0.check_pins(BULK, dtype, env, afterstates=True)
    with pytest.raises(ValueError):
        s0.check_pins(BULK, 'float32', {'CATAN_TILES_ACCEL': '1'})  # bulk pins the afterstate capture
    fixture = json.loads((ROOT / 'experiments' / 's0-recorder-fixture.json').read_text())
    s0.check_pins(fixture, 'float64', {})  # the fixture pins no kernel and no afterstates
    with pytest.raises(ValueError):
        s0.check_pins(fixture, 'float64', {}, afterstates=True)


def test_afterstates_change_no_trace_and_tile_every_contested_plan():
    _release13()
    import numpy as np
    seed = SEEDS[0]
    moves, trace, rows, _ = _recorded(seed)
    kept = []
    moves2, trace2, rows2, _game, bots = s0.play(seed, record=True, afterstates=kept)
    assert (moves2, trace2, rows2) == (moves, trace, rows)
    by = {}
    for g, d, plan, w, x in kept:
        assert g == seed and len(x) == 1324
        by.setdefault((d, plan), []).append(w)
    contested = [r for r in rows if r['kind'] == 'searched' and len(set(r['first_moves'])) > 1]
    assert contested and {d for d, _ in by} == {r['decision_index'] for r in contested}
    for r in contested:
        for i, p in enumerate(r['plans']):
            w = by.get((r['decision_index'], i), [])
            assert (not w) == (p['raw'] == 'inf') and (not w or 0 < sum(w) <= 1 + 1e-9)
            if w == [1.0]:  # a plain plan: its row reproduces the recorded T12s logit
                x = next(x for g, d, q, _, x in kept if (d, q) == (r['decision_index'], i))
                assert bots[0]._logits([np.asarray(x)])[0] == pytest.approx(p['raw'], abs=1e-9)
