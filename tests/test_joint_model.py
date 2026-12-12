from copy import deepcopy
from dataclasses import replace

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from catan_ai.engine import Game, Resource  # noqa: E402
from scripts.joint_inputs import joint_inputs  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from catan_ai.unified_graph_features import topology  # noqa: E402


def test_boundary():
    game = Game.new(list('abcd'), 3)
    opponent = (game.current + 1) % 4
    other = deepcopy(game)
    for state, resource, card in [(game, Resource.ORE, 'knight'), (other, Resource.BRICK, 'victory_point')]:
        state.players[opponent].resources[resource] = 2
        state.players[opponent].development.append((card, 0))
    assert joint_inputs(Observation.from_game(game, game.current)) == joint_inputs(
        Observation.from_game(other, other.current))


def test_joint_gradients_and_masks():
    pytest.importorskip('torch')
    from scripts.joint_model import JointModel, collate_joint, joint_losses

    game = Game.new(list('abcd'), 3)
    setup = Observation.from_game(game, game.current)
    view = replace(setup, phase='actions')
    offer = dict(type='offer_trade', give={'brick': 1}, receive={'ore': 1})
    moves = [dict(type='end_turn'), offer, dict(offer, receive={'ore': 2})]
    partners = [dict(type='settle', partner=p) for p in (None, (view.seat + 1) % 4, (view.seat + 2) % 4)]
    rows = [
        (joint_inputs(setup), dict(policy=2, value=0)),
        (joint_inputs(view, candidates=moves), dict(policy=1, value=3)),
        (joint_inputs(view, candidates=partners, settlement_offer=offer), dict(policy=2)),
        (joint_inputs(view, candidates=[dict(type='accept_trade'), dict(type='reject_trade')]), dict(policy=0)),
        (joint_inputs(view, candidates=[]), dict(placement_value=1, belief=[[0, 0, 1, 0, 1]] * 3)),
    ]
    model = JointModel(topology(game.board), width=16)
    x, y = collate_joint(rows)
    out = model(**x)
    assert not out['policy'].softmax(-1)[1, 3:].any()
    sum(joint_losses(out, y).values()).backward()
    assert model.policy[-1].weight.grad.abs().sum(1).gt(0).all()
    for head in [model.value, model.placement_value, model.belief[-1], model.bundle]:
        assert head.weight.grad.isfinite().all() and head.weight.grad.abs().sum() > 0
    x, y = collate_joint([rows[-1]])
    assert joint_losses(model(**x), y)['policy'].item() == 0
    with pytest.raises(ValueError, match='outside'):
        collate_joint([(rows[-1][0], dict(policy=0))])


def test_native_replay_rejects_false_terminal():
    from scripts.joint_native import native_rows

    game = Game.new(list('abcd'), 3)
    moves = []
    for _ in range(16):
        seat = game.current
        action = game.legal_actions(seat)[0]
        moves.append([seat, action, {}])
        game.apply(seat, action)
    moves[0][2] = {'explore': True}
    record = dict(players=list('abcd'), seed=3, actions=moves, turns=game.turn, winner=1)
    with pytest.raises(ValueError, match='outcome'):
        native_rows(record)


@pytest.mark.parametrize('version', [1, 2])
def test_replayed_labels_and_hidden_boundary(version):
    import random
    from catan_ai.bots import HeuristicBot
    from catan_ai.engine import RESOURCES
    from scripts.joint_native import actor_view, native_rows

    rng = random.Random(172)
    bot = HeuristicBot(rng)
    game = Game.new(list('abcd'), 172)
    moves, checks = [], []
    seen = set()
    while game.winner is None:
        assert len(moves) < 2000
        seat = game.current
        obs = Observation.from_game(game, seat)
        action = bot.choose(obs, seat)
        buildable = game.phase == 'actions' and any(
            a['type'] in ('build_city', 'build_settlement') for a in obs.actions)
        flags = {}
        if buildable and 'explore' not in seen:
            action = {'type': 'end_turn'}
            flags = {'explore': True}
            seen.add('explore')
        if buildable and action['type'] in ('build_city', 'build_settlement'):
            seen.add('build')
        if action['type'] == 'offer_trade':
            seen.add('offer')
        masked = (buildable if version == 1 else bool(flags)) or action['type'] == 'offer_trade'
        target = -100 if masked or len(obs.actions) < 2 else obs.actions.index(action)
        moves.append([seat, action] if version == 1 else [seat, action, flags])
        hands = [[game.players[(seat+i)%4].resources[r] for r in RESOURCES] for i in (1, 2, 3)]
        # Reassign hidden cards while preserving hand sizes and bank inventory.
        shadow = game.clone(copy_events=True)
        shadow.deck.reverse()
        peers = [p for i, p in enumerate(shadow.players) if i != seat]
        cards = [r for p in peers for r, n in p.resources.items() for _ in range(n)]
        rng.shuffle(cards)
        for peer in peers:
            size = sum(peer.resources.values())
            peer.resources = {r: cards[:size].count(r) for r in RESOURCES}
            del cards[:size]
            peer.development = [('victory_point', -1)] * len(peer.development)
        assert joint_inputs(actor_view(shadow, seat)) == joint_inputs(obs)
        checks.append((joint_inputs(obs), target, hands, seat, game.phase == 'setup_settlement'))
        game.apply(seat, action)
    assert seen == {'explore', 'build', 'offer'}
    rows = iter(native_rows(dict(seed=172, players=list('abcd'), actions=moves,
                                 winner=game.winner, turns=game.turn)))
    for expected, target, hands, seat, placement in checks:
        x, y = next(rows)
        assert x == expected
        assert y == dict(policy=target, value=(game.winner-seat)%4, belief=hands)
        if placement:
            assert next(rows)[1] == dict(placement_value=(game.winner-seat)%4)
    assert next(rows, None) is None
