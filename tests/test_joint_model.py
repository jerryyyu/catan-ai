from copy import deepcopy
from dataclasses import replace

import pytest

from catan_ai.engine import Game, Resource
from scripts.joint_inputs import joint_inputs
from catan_ai.observation import Observation
from catan_ai.unified_graph_features import topology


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
    torch = pytest.importorskip('torch')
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
