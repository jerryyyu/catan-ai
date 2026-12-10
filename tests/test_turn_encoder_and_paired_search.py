"""Parity and invariant tests for TurnRootEncoder, sample_joint_hands, adaptive_refine, and BFS pruning."""
import json
import random

import pytest

from catan_ai.bots import make_policy
from catan_ai.encoding import CARDS, RESOURCES, encode_world, encode_world_purchase_variants
from catan_ai.engine import Game, Resource
from catan_ai.experiments import source_files
from catan_ai.observation import Observation
from catan_ai.paired_search import adaptive_refine, is_dominated_turn_step, sample_joint_hands
from catan_ai.parameter_planner import DEFAULT
from catan_ai.pv_search import afterstate_encoding, afterstate_variants, candidate_sequences
from catan_ai.turn_encoder import TurnRootEncoder


@pytest.fixture(autouse=True)
def _temp_parameter_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / 'planner_parameter.json'
    path.write_text(json.dumps({'schema': 1, 'weights': DEFAULT, 'source': source_files()}))
    monkeypatch.setenv('CATAN_PARAMETER_MODEL', str(path))


def test_turn_root_encoder_matches_encode_world_bitwise_on_real_turns():
    for seed in (17, 41):
        game = Game.new(['a', 'b', 'c', 'd'], seed)
        bots = [make_policy('planner_offer_accept', seed * 11 + s + 1) for s in range(4)]
        checked = 0
        for _ in range(260):
            if game.winner is not None:
                break
            seat = game.current
            view = Observation.for_policy(game, seat, bots[seat])
            if game.phase == 'actions' and checked < 18:
                root_world = bots[seat]._world(view)
                root_enc = TurnRootEncoder(root_world, seat)
                assert root_enc.encode_afterstate(root_world) == encode_world(root_world, seat)
                for seq in candidate_sequences(bots[seat], view, seat, 4):
                    ref = afterstate_encoding(bots[seat], view, seat, seq)
                    got = afterstate_encoding(bots[seat], view, seat, seq, _root_world=root_world, _root_encoder=root_enc)
                    assert got == ref
                    ref_v = afterstate_variants(bots[seat], view, seat, seq)
                    got_v = afterstate_variants(bots[seat], view, seat, seq, _root_world=root_world, _root_encoder=root_enc)
                    assert got_v == ref_v
                checked += 1
            game.apply(seat, bots[seat].choose(view, seat))
        assert checked >= 10


def test_turn_root_encoder_handles_opponent_road_split_and_purchase_variants():
    g = Game.new(['a', 'b', 'c', 'd'], 99)
    # Construct a 6-edge chain for seat 0 whose midpoint can be settled by seat 1.
    chain_verts = None
    for start in range(len(g.board.vertices)):
        path = [start]
        ok = True
        for _ in range(6):
            nxt = next((n for n in g.board.neighbors[path[-1]] if n not in path), None)
            if nxt is None:
                ok = False
                break
            path.append(nxt)
        if ok and any(n not in path for n in g.board.neighbors[path[3]]):
            chain_verts = path
            break
    assert chain_verts is not None
    g.phase = 'actions'
    g.current = 1
    g.players[0].roads = {tuple(sorted((chain_verts[i], chain_verts[i + 1]))) for i in range(6)}
    g._update_longest_road()
    mid = chain_verts[3]
    adj = next(n for n in g.board.neighbors[mid] if n not in chain_verts)
    g.players[1].roads.add(tuple(sorted((mid, adj))))
    for r in RESOURCES:
        g.players[1].resources[r] = 3

    enc = TurnRootEncoder(g, 1)
    after = g.clone()
    after.apply(1, {'type': 'build_settlement', 'vertex': mid})
    assert after.road_lengths[0] == 3
    assert enc.encode_afterstate(after) == encode_world(after, 1)
    assert enc.encode_purchase_variants(after, CARDS) == encode_world_purchase_variants(after, 1, CARDS)


def test_sample_joint_hands_respects_exact_counts_and_tight_supply():
    rng = random.Random(123)
    # Tight supply: total opponent cards == total remaining supply (15 cards across 3 seats).
    supply = {
        Resource.BRICK: 3,
        Resource.LUMBER: 4,
        Resource.WOOL: 2,
        Resource.GRAIN: 3,
        Resource.ORE: 3,
    }
    counts = [4, 5, 6, 4]  # seat 0 is me; opponents need 5 + 6 + 4 = 15 == sum(supply)
    estimates = [
        {r: 1.0 for r in RESOURCES},
        {Resource.BRICK: 5.0, Resource.LUMBER: 0.0, Resource.WOOL: 0.0, Resource.GRAIN: 0.0, Resource.ORE: 0.0},
        {Resource.BRICK: 5.0, Resource.LUMBER: 1.0, Resource.WOOL: 0.0, Resource.GRAIN: 0.0, Resource.ORE: 0.0},
        {Resource.BRICK: 0.5, Resource.LUMBER: 0.5, Resource.WOOL: 2.0, Resource.GRAIN: 1.0, Resource.ORE: 1.0},
    ]
    for _ in range(50):
        hands = sample_joint_hands(rng, estimates, counts, seat=0, supply=supply)
        assert set(hands) == {1, 2, 3}
        for s in (1, 2, 3):
            assert sum(hands[s].values()) == counts[s]
        for r in RESOURCES:
            assert sum(hands[s][r] for s in (1, 2, 3)) <= supply[r]

    # Exceeding total supply raises ValueError cleanly.
    with pytest.raises(ValueError, match='exceeds remaining supply'):
        sample_joint_hands(rng, estimates, [0, 10, 10, 10], seat=0, supply=supply)


def test_adaptive_refine_stops_early_and_focuses_on_contenders():
    # Case 1: clear winner -> stops immediately after base batch.
    def eval_clear(pool, offset, n_w):
        return {c: [0.9 if c == 2 else 0.1 for _ in range(n_w)] for c in pool}

    res1 = adaptive_refine([0, 1, 2, 3], eval_clear, base_worlds=16, batch_worlds=16, max_worlds=128)
    assert res1['choice'] == 2
    assert res1['stopped_early'] is True
    assert res1['rounds'] == 1
    assert all(w == 16 for w in res1['worlds_evaluated'].values())

    # Case 2: two close contenders (0 and 1) plus two weak actions (2 and 3).
    # Weak actions are dropped after base batch; extra worlds go only to contenders.
    def eval_close(pool, offset, n_w):
        out = {}
        for c in pool:
            vals = []
            for w in range(offset, offset + n_w):
                shared_noise = 0.25 if (w % 2 == 0) else -0.25
                if c == 0:
                    vals.append(0.50 + shared_noise + (0.24 if w % 2 == 0 else -0.18))
                elif c == 1:
                    vals.append(0.50 + shared_noise)
                else:
                    vals.append(0.10 + shared_noise)
            out[c] = vals
        return out

    res2 = adaptive_refine([0, 1, 2, 3], eval_close, base_worlds=16, batch_worlds=16, max_worlds=96)
    assert res2['choice'] == 0
    assert res2['worlds_evaluated'][2] == 16
    assert res2['worlds_evaluated'][3] == 16
    assert res2['worlds_evaluated'][0] > 16
    assert res2['worlds_evaluated'][0] == res2['worlds_evaluated'][1]


def test_is_dominated_turn_step_prunes_bank_trade_cycles():
    seq = [{'type': 'bank_trade', 'give': 'brick', 'receive': 'ore'}]
    # Immediate reverse trade ore->brick is dominated.
    assert is_dominated_turn_step(seq, {'type': 'bank_trade', 'give': 'ore', 'receive': 'brick'}) is True
    # Selling ore (which we just bought from bank) is dominated.
    assert is_dominated_turn_step(seq, {'type': 'bank_trade', 'give': 'ore', 'receive': 'grain'}) is True
    # Buying brick (which we just sold to bank) is dominated.
    assert is_dominated_turn_step(seq, {'type': 'bank_trade', 'give': 'wool', 'receive': 'brick'}) is True
    # Unrelated bank trade wool->grain or repeating brick->ore is NOT dominated.
    assert is_dominated_turn_step(seq, {'type': 'bank_trade', 'give': 'wool', 'receive': 'grain'}) is False
    assert is_dominated_turn_step(seq, {'type': 'bank_trade', 'give': 'brick', 'receive': 'ore'}) is False
    assert is_dominated_turn_step(seq, {'type': 'build_city', 'vertex': 5}) is False
