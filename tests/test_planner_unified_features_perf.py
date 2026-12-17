"""Bitwise parity and edge-case tests for unified_history, unified_graph_features, pv_search, and unified_planner."""
from __future__ import annotations

import hashlib
import json
import random

import numpy as np
import pytest

from catan_ai.bots import make_policy
from catan_ai.engine import RESOURCES, Game, Resource, longest_road
from catan_ai.experiments import source_files
from catan_ai.observation import Observation
from catan_ai.parameter_planner import DEFAULT
from catan_ai.pv_search import _is_legal_action, _replay, served_sequences
from catan_ai.tactical import public_projection
from catan_ai.unified_graph_features import (
    ACTION_TYPES,
    CARDS,
    EDGE_START,
    FEATURES,
    GLOBAL,
    PHASES,
    PLAYER_START,
    PLAYERS,
    RESOURCE_ID,
    VERTEX_START,
    dynamic_features,
    graph_features,
    legal_action_features,
    static_features,
)
from catan_ai.unified_history import HISTORY, VOCAB, history_ids
from catan_ai.unified_planner import AcceptanceOfferPlanner, SharedScorePlanner


@pytest.fixture(autouse=True)
def _temp_parameter_checkpoint(tmp_path, monkeypatch):
    """Bind a valid parameter checkpoint for the active backend (matches CI under Cython)."""
    path = tmp_path / 'planner_parameter.json'
    path.write_text(json.dumps({'schema': 1, 'weights': DEFAULT, 'source': source_files(include_tiles_binary=False)}))
    monkeypatch.setenv('CATAN_PARAMETER_MODEL', str(path))


def _ref_history_ids(events, seat):
    tokens = []
    for event in events[-HISTORY:]:
        action = event['action']
        if action['type'] == 'discard':
            action = {'type': 'discard'}
        key = json.dumps(
            [(event['seat'] - seat) % 4, action, event.get('rolled')],
            sort_keys=True,
            separators=(',', ':'),
        )
        digest = hashlib.blake2s(key.encode(), digest_size=4).digest()
        tokens.append(1 + int.from_bytes(digest, 'little') % (VOCAB - 1))
    return [0] * (HISTORY - len(tokens)) + tokens


def _ref_graph_features(view):
    rows = [[0.0] * FEATURES for _ in range(GLOBAL + 1)]
    static_features(view.board, rows)
    for index in range(len(view.board.tiles)):
        rows[index][7] = index == view.robber_tile
    edge_ids = {edge: index for index, edge in enumerate(view.board.edges)}
    for offset in range(PLAYERS):
        player = view.players[(view.seat + offset) % PLAYERS]
        for buildings, kind in ((player.settlements, 4), (player.cities, 5)):
            for vertex in buildings:
                row = rows[VERTEX_START + vertex]
                row[offset] = row[kind] = 1
        for edge in player.roads:
            rows[EDGE_START + edge_ids[edge]][offset] = 1
        row = rows[PLAYER_START + offset]
        row[offset] = 1
        row[4:8] = [
            player.resource_count / 20,
            player.development_count / 8,
            player.public_points / 10,
            player.knights / 5,
        ]
        if offset == 0:
            row[8:13] = [player.resources[resource] / 10 for resource in RESOURCES]
            row[13:18] = [player.development.count(card) / 5 for card in CARDS]
    row = rows[GLOBAL]
    if view.phase == 'finished':
        row[34] = 1
    else:
        row[PHASES.index(view.phase)] = 1
    row[9:14] = [
        view.turn / 100,
        (view.rolled or 0) / 12,
        view.setup_index / 8,
        float(view.played_development),
        view.free_roads / 2,
    ]
    row[14:18] = [
        float(view.trade_offer is not None),
        sum(view.discard_remaining.values()) / 20,
        float(view.longest_road_holder == view.seat),
        float(view.largest_army_holder == view.seat),
    ]
    row[18:23] = [view.rates[resource] / 4 for resource in RESOURCES]
    if view.trade_offer is not None:
        offer = view.trade_offer
        row[23:28] = [offer['give'].get(resource.value, 0) / 5 for resource in RESOURCES]
        row[28:33] = [offer['receive'].get(resource.value, 0) / 5 for resource in RESOURCES]
        row[33] = (offer['owner'] - view.seat) % PLAYERS / (PLAYERS - 1)
    return rows


def _ref_legal_action_features(view):
    edge_ids = {edge: index for index, edge in enumerate(view.board.edges)}
    features = []
    for action in view.actions:
        kind = action['type']
        node = GLOBAL
        if 'vertex' in action:
            node = VERTEX_START + action['vertex']
        elif 'edge' in action:
            node = EDGE_START + edge_ids[tuple(action['edge'])]
        elif 'tile' in action:
            node = action['tile']
        elif 'victim' in action:
            node = PLAYER_START + (action['victim'] - view.seat) % PLAYERS
        if kind == 'bank_trade':
            resources = [action['give'], action['receive']]
        elif 'resource' in action:
            resources = [action['resource']]
        else:
            resources = action.get('resources', ())
        first, second = ([RESOURCE_ID[resource] for resource in resources] + [0, 0])[:2]
        card = 1 + CARDS.index(action['card']) if 'card' in action else 0
        features.append((node, ACTION_TYPES.index(kind), first, second, card))
    return features


def test_history_ids_exact_parity_and_type_separation():
    # Real game trace across all 4 seats
    game = Game.new(['a', 'b', 'c', 'd'], seed=77)
    bots = [make_policy('planner_offer_accept', 770 + i) for i in range(4)]
    steps = 0
    while game.winner is None and steps < 250:
        seat = game.current
        view = Observation.from_game(game, seat)
        for s in range(4):
            assert history_ids(view.events, s) == _ref_history_ids(view.events, s)
        game.apply(seat, bots[seat].choose(view, seat))
        steps += 1

    # Adversarial type separation: bool vs int, float vs int, -0.0 vs 0.0, discards, nested dicts
    tricky = [
        {'seat': 0, 'action': {'type': 'roll'}, 'rolled': True},
        {'seat': 0, 'action': {'type': 'roll'}, 'rolled': 1},
        {'seat': 0, 'action': {'type': 'roll'}, 'rolled': 1.0},
        {'seat': 0, 'action': {'type': 'roll'}, 'rolled': False},
        {'seat': 0, 'action': {'type': 'roll'}, 'rolled': 0},
        {'seat': 0, 'action': {'type': 'roll'}, 'rolled': -0.0},
        {'seat': 1, 'action': {'type': 'discard', 'resource': 'ore'}},
        {'seat': 1, 'action': {'type': 'discard', 'resource': 'brick'}},
        {'seat': 2, 'action': {'type': 'build_settlement', 'vertex': True}},
        {'seat': 2, 'action': {'type': 'build_settlement', 'vertex': 1}},
        {'seat': 2, 'action': {'type': 'build_settlement', 'vertex': 1.0}},
        {'seat': 3, 'action': {'type': 'offer_trade', 'give': {'ore': 1}, 'receive': {'brick': 2}, 'recipient': 0}},
        {'seat': 3, 'action': {'type': 'offer_trade', 'give': {'ore': True}, 'receive': {'brick': 2}, 'recipient': 0}},
    ]
    for seat in range(4):
        assert history_ids(tricky, seat) == _ref_history_ids(tricky, seat)
    # Repeat to hit cache
    for seat in range(4):
        assert history_ids(tricky, seat) == _ref_history_ids(tricky, seat)
    # Ensure bool True and int 1 actually stayed distinct
    assert history_ids([tricky[0]], 0)[-1] != history_ids([tricky[1]], 0)[-1]
    assert history_ids([tricky[1]], 0)[-1] != history_ids([tricky[2]], 0)[-1]
    assert history_ids([tricky[6]], 0)[-1] == history_ids([tricky[7]], 0)[-1]


def test_graph_features_and_legal_action_features_exact_parity_and_isolation():
    game = Game.new(['a', 'b', 'c', 'd'], seed=88)
    bots = [make_policy('planner_offer_accept', 880 + i) for i in range(4)]
    steps = 0
    while game.winner is None and steps < 250:
        seat = game.current
        view = Observation.from_game(game, seat)
        got_g = graph_features(view)
        ref_g = _ref_graph_features(view)
        assert got_g == ref_g
        assert legal_action_features(view) == _ref_legal_action_features(view)
        # Mutate returned rows to confirm cached static template is never corrupted
        got_g[0][0] = 999.0
        got_g[GLOBAL][0] = 999.0
        assert graph_features(view) == ref_g
        # Verify numpy array target compatibility for dynamic_features (BoardEncoder path)
        arr = np.zeros((GLOBAL + 1, FEATURES), dtype=np.float32)
        static_features(view.board, arr)
        if view.robber_tile is not None and 0 <= view.robber_tile < len(view.board.tiles):
            arr[view.robber_tile, 7] = 1
        edge_ids = {e: i for i, e in enumerate(view.board.edges)}
        dynamic_features(view, arr, edge_ids)
        np.testing.assert_allclose(arr, np.asarray(ref_g, dtype=np.float32), atol=0.0, rtol=0.0)
        game.apply(seat, bots[seat].choose(view, seat))
        steps += 1


def test_pv_search_is_legal_action_and_served_sequences_exact_parity():
    game = Game.new(['a', 'b', 'c', 'd'], seed=99)
    bots = [make_policy('planner_offer_accept', 990 + i) for i in range(4)]
    planner = make_policy('planner_offer_accept', 1234)
    checked_actions = 0
    for _ in range(300):
        if game.winner is not None:
            break
        seat = game.current
        view = Observation.from_game(game, seat)
        legal = game.legal_actions(seat)
        for act in legal:
            assert _is_legal_action(game, seat, act) is True
            checked_actions += 1
        # Also test FrozenDict / FrozenList actions directly from Observation.actions
        for act in view.actions:
            assert _is_legal_action(game, seat, act) == (act in legal)
        # Test adversarial illegal probes against legal_actions(seat)
        probes = [
            {'type': 'end_turn'},
            {'type': 'end_turn', 'extra': 1},
            {'type': 'build_city', 'vertex': 0},
            {'type': 'build_city', 'vertex': 999},
            {'type': 'build_settlement', 'vertex': 0},
            {'type': 'build_settlement', 'vertex': -1},
            {'type': 'build_road', 'edge': [0, 1]},
            {'type': 'build_road', 'edge': [1, 0]},
            {'type': 'build_road', 'edge': (0, 1)},
            {'type': 'bank_trade', 'give': 'brick', 'receive': 'ore'},
            {'type': 'bank_trade', 'give': 'brick', 'receive': 'brick'},
            {'type': 'bank_trade', 'give': 'unknown', 'receive': 'ore'},
            {'type': 'play_development', 'card': 'knight'},
            {'type': 'nonexistent'},
        ]
        for probe in probes:
            assert _is_legal_action(game, seat, probe) == (probe in legal), (game.phase, seat, probe)
        # Wrong seat must always be False
        if legal:
            assert _is_legal_action(game, (seat + 1) % 4, legal[0]) is False
        # Verify served_sequences + _replay match direct reference
        if view.phase == 'actions':
            planner._served_tree = None
            seqs = served_sequences(planner, view, seat)
            root = public_projection(view)
            for _, seq in seqs[:6]:
                w1 = root.clone()
                r1 = _replay(w1, seat, seq)
                w2 = root.clone()
                # Reference replay using full legal_actions(seat)
                bought = False
                ok = True
                for act in seq:
                    if act['type'] == 'buy_development':
                        if w2.phase != 'actions' or not w2.players[seat].can_afford('development'):
                            ok = False
                            break
                        w2.players[seat].pay('development')
                        bought = True
                        break
                    if act not in w2.legal_actions(seat):
                        ok = False
                        break
                    w2.apply_trusted(seat, act)
                if not ok:
                    assert r1 is None
                else:
                    assert r1 is not None and r1[1] == bought
        game.apply(seat, bots[seat].choose(view, seat))
    assert checked_actions > 200


def test_eval_plan_node_longest_road_flip_and_race_value_exact_parity():
    planner = SharedScorePlanner(random.Random(42))
    # Play a real game and check _make_plan_node/_eval_plan_node and _race_value against uncached references
    game = Game.new(['a', 'b', 'c', 'd'], seed=105)
    bots = [SharedScorePlanner(random.Random(1050 + i)) for i in range(4)]

    def ref_race_value(g, seat):
        player, points = g.players[seat], planner.weights[0]
        bonus = 0.0
        if g.longest_road_holder != seat and len(player.roads) < 15:
            occupied = g.occupied()
            lengths = [
                longest_road(p.roads, {v for v, owner in occupied.items() if owner != s})
                for s, p in enumerate(g.players)
            ]
            holder = g.longest_road_holder
            gap = (5 if holder is None else lengths[holder] + 1) - lengths[seat]
            if 1 <= gap <= 3:
                bonus += 2 * points * 0.5 ** gap
        if g.largest_army_holder != seat:
            holder = g.largest_army_holder
            gap = (3 if holder is None else g.players[holder].knights + 1) - player.knights
            held = sum(card == 'knight' and turn >= 0 for card, turn in player.development)
            if 1 <= gap <= 3:
                bonus += 2 * points * 0.5 ** max(gap - held, 0) * 0.75
        return bonus

    def ref_plan_value(g, seat):
        # Uncached brute-force reference matching original _plan_value semantics
        parts, const_val = planner._seat_hand_parts(g, seat)
        p0 = g.players[seat]
        res = p0.resources
        rb, rl, rw, rg, ro = (res[Resource.BRICK], res[Resource.LUMBER], res[Resource.WOOL],
                              res[Resource.GRAIN], res[Resource.ORE])
        start = g.clone()
        start.phase, start.current, start.rolled = 'actions', seat, 6
        start.players[seat].resources = {r: 10 for r in RESOURCES}

        def eval_rec(st, sp, sc, b, lu, w, gr, o, depth):
            best = planner._eval_hand_parts_tuple(sp, sc, b, lu, w, gr, o)
            if st.winner is not None:
                return best
            if st.deck and w >= 1 and gr >= 1 and o >= 1:
                v = planner._eval_hand_parts_tuple(sp, sc, b, lu, w - 1, gr - 1, o - 1) + planner.purchase_value
                if v > best:
                    best = v
            if b >= 1 and lu >= 1:
                for edge in st._legal_roads(seat):
                    ch = st.clone()
                    ch.apply_trusted(seat, {'type': 'build_road', 'edge': list(edge)})
                    rp, rc = planner._seat_hand_parts(ch, seat)
                    v = planner._eval_hand_parts_tuple(rp, rc, b - 1, lu - 1, w, gr, o)
                    if v > best:
                        best = v
            if b >= 1 and lu >= 1 and w >= 1 and gr >= 1:
                for vertex in st._legal_settlements(seat):
                    ch = st.clone()
                    ch.apply_trusted(seat, {'type': 'build_settlement', 'vertex': vertex})
                    cp, cc = planner._seat_hand_parts(ch, seat)
                    v = (eval_rec(ch, cp, cc, b - 1, lu - 1, w - 1, gr - 1, o, 1)
                         if depth == 0 else planner._eval_hand_parts_tuple(cp, cc, b - 1, lu - 1, w - 1, gr - 1, o))
                    if v > best:
                        best = v
            if gr >= 2 and o >= 3 and len(st.players[seat].cities) < 4:
                for vertex in tuple(sorted(st.players[seat].settlements)):
                    ch = st.clone()
                    ch.apply_trusted(seat, {'type': 'build_city', 'vertex': vertex})
                    cp, cc = planner._seat_hand_parts(ch, seat)
                    v = (eval_rec(ch, cp, cc, b, lu, w, gr - 2, o - 3, 1)
                         if depth == 0 else planner._eval_hand_parts_tuple(cp, cc, b, lu, w, gr - 2, o - 3))
                    if v > best:
                        best = v
            return best

        return eval_rec(start, parts, const_val, rb, rl, rw, rg, ro, 0)

    checked_nodes = 0
    for step in range(260):
        if game.winner is not None:
            break
        seat = game.current
        if step % 15 == 0 and game.phase == 'actions':
            planner._scoring = True
            try:
                for s in range(4):
                    assert planner._race_value(game, s) == ref_race_value(game, s)
                node = planner._make_plan_node(game, seat)
                roads_before = set(node.state.players[seat].roads)
                setts_before = set(node.state.players[seat].settlements)
                cits_before = set(node.state.players[seat].cities)
                # Test rich hands that trigger road, settlement, city, depth-1 city, and LR flips
                for hand_tuple in (
                    (2, 2, 1, 1, 0),
                    (1, 1, 1, 3, 3),
                    (2, 2, 1, 4, 6),
                    (0, 0, 0, 4, 6),
                ):
                    probe = game.clone()
                    for r, amt in zip(RESOURCES, hand_tuple):
                        probe.players[seat].resources[r] = amt
                    got = planner._plan_value(probe, seat, _plan_node=node)
                    want = ref_plan_value(probe, seat)
                    assert got == want, f'step={step} hand={hand_tuple} got={got!r} want={want!r}'
                    checked_nodes += 1
                # Confirm node.state was never left mutated
                assert node.state.players[seat].roads == roads_before
                assert node.state.players[seat].settlements == setts_before
                assert node.state.players[seat].cities == cits_before
            finally:
                planner._scoring = False
        view = Observation.from_game(game, seat)
        game.apply(seat, bots[seat].choose(view, seat))
    assert checked_nodes >= 20


def test_eval_plan_node_reconciles_inconsistent_openhex_longest_road_holder():
    """An unreconciled longest_road_holder (as on OpenHex states) must match clone+apply_trusted bit-for-bit."""
    base = Game.new(['a', 'b', 'c', 'd'], seed=314)
    # Place initial settlements/roads to reach actions phase
    rng = random.Random(314)
    while base.phase != 'actions':
        s = base.current
        acts = base.legal_actions(s)
        base.apply(s, rng.choice(acts))

    # Build a 5-road chain for seat 1 and a 6-road chain for seat 2 directly on the board
    def _build_chain(game, seat, target_len):
        p = game.players[seat]
        for _ in range(target_len):
            legal = game._legal_roads(seat)
            if not legal:
                break
            p.roads.add(legal[0])

    _build_chain(base, 1, 5)
    _build_chain(base, 2, 6)
    base.players[0].resources[Resource.BRICK] = 2
    base.players[0].resources[Resource.LUMBER] = 2
    assert base._legal_roads(0)

    def _ref_road_plan_value(planner, g, seat):
        parts, const_val = planner._seat_hand_parts(g, seat)
        res = g.players[seat].resources
        rb, rl, rw, rg, ro = (
            res[Resource.BRICK], res[Resource.LUMBER], res[Resource.WOOL],
            res[Resource.GRAIN], res[Resource.ORE],
        )
        best = planner._eval_hand_parts_tuple(parts, const_val, rb, rl, rw, rg, ro)
        start = g.clone()
        start.phase, start.current, start.rolled = 'actions', seat, 6
        start.players[seat].resources = {r: 10 for r in RESOURCES}
        for edge in start._legal_roads(seat):
            ch = start.clone()
            ch.apply_trusted(seat, {'type': 'build_road', 'edge': list(edge)})
            rp, rc = planner._seat_hand_parts(ch, seat)
            v = planner._eval_hand_parts_tuple(rp, rc, rb - 1, rl - 1, rw, rg, ro)
            if v > best:
                best = v
        return best

    # Four inconsistent states that OpenHex server snapshots can present:
    # (1) seat 0 marked holder despite < 5 roads, (2) holder None despite >= 5 road on opp,
    # (3) holder seat 1 despite seat 2 having strictly longer road, (4) mismatched award flag.
    scenarios = [
        (0, [True, False, False, False]),
        (None, [False, False, False, False]),
        (1, [False, True, False, False]),
        (2, [True, False, False, False]),
    ]
    for planner_cls in (AcceptanceOfferPlanner, SharedScorePlanner):
        planner = planner_cls(random.Random(7))
        for holder, awards in scenarios:
            g = base.clone()
            g.longest_road_holder = holder
            for s, flag in enumerate(awards):
                g.players[s].longest_road_award = flag
            # Simulate OpenHex snapshot where _road_lengths_synced is unset
            g.__dict__.pop('_road_lengths_synced', None)
            planner._scoring = True
            try:
                node = planner._make_plan_node(g, 0)
                got = planner._plan_value(g, 0, _plan_node=node)
                want = _ref_road_plan_value(planner, g, 0)
                assert got == want, f'{planner_cls.__name__} holder={holder} awards={awards}: {got!r} != {want!r}'
            finally:
                planner._scoring = False
