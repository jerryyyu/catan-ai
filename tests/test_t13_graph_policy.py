"""Boundary, replay, and batching checks for the graph policy prototype."""

from copy import deepcopy
from pathlib import Path
import sys

import pytest

torch = pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from catan_ai.engine import Game, Resource  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from catan_ai.unified_graph import (  # noqa: E402
    GraphPolicyValue, collate_decisions, decision_inputs, graph_features, policy_value_loss, topology,
)


def test_graph_inputs_ignore_hidden_opponent_hand():
    game = Game.new(list('abcd'), 10)
    seat = game.current
    other = (seat + 1) % 4
    alternative = deepcopy(game)
    game.players[other].resources[Resource.BRICK] = 2
    alternative.players[other].resources[Resource.ORE] = 2
    game.players[other].development.append(('knight', 0))
    alternative.players[other].development.append(('victory_point', 0))
    a = Observation.from_game(game, seat)
    b = Observation.from_game(alternative, seat)
    assert decision_inputs(a, a.events) == decision_inputs(b, b.events)


def test_masked_policy_value_forward_and_backward():
    game = Game.new(list('abcd'), 10)
    view = Observation.from_game(game, game.current)
    features = decision_inputs(view, ())
    assert len(features['actions']) == len(set(features['actions'])) == len(view.actions)
    batch = collate_decisions([
        {'inputs': features, 'policy_target': 0, 'value_target': 1},
        {'inputs': dict(features, actions=features['actions'][:1]), 'policy_target': -100, 'value_target': 2},
    ])
    assert topology(game.board) == topology(Game.new(list('abcd'), 99).board)
    model = GraphPolicyValue(topology(game.board), width=16)
    policy, value = model(*(batch[key] for key in ('graph', 'history', 'actions', 'legal_mask')))
    assert value.shape == (2, 4)
    assert not policy.softmax(-1)[1, 1:].any()
    losses = policy_value_loss(policy, value, batch['policy_target'], batch['value_target'])
    assert all(torch.isfinite(loss) for loss in losses)
    sum(losses).backward()
    assert model.policy[-1].weight.grad is not None
    assert model.value.weight.grad is not None


def test_graph_encodes_terminal_plan_afterstate():
    game = Game.new(list('abcd'), 10)
    game.phase = 'finished'
    game.winner = game.current
    graph = graph_features(Observation.from_game(game, game.current))
    assert graph[-1][34] == 1
    assert sum(graph[-1][:9]) == 0


def test_paired_auc_weights_games_and_counts_ties():
    import numpy as np
    scripts = str(Path(__file__).resolve().parents[1] / 'scripts')
    sys.path.insert(0, scripts)
    try:
        import gate_t13_graph
    finally:
        sys.path.remove(scripts)

    auc = gate_t13_graph.weighted_auc(np.array([0.1, 0.5, 0.5, 0.9]), np.array([0, 1, 0, 1]),
                                     np.array([0, 0, 1, 1]))
    assert auc(np.array([1, 1])) == pytest.approx(0.875)
    assert auc(np.array([2, 1])) == pytest.approx(8 / 9)


def test_screen_prefers_graph_only_after_its_recall_and_latency_gates():
    scripts = str(Path(__file__).resolve().parents[1] / 'scripts')
    sys.path.insert(0, scripts)
    try:
        from screen_t13_graph import selection
    finally:
        sys.path.remove(scripts)
    config = {'offline': {'graph_top4_point_min': .03, 'graph_top4_paired_lcb_min': 0,
                          'auc_paired_lcb_min': -.005, 'max_p95_decision_seconds': 2}}
    offline = {'offline': {'values': {'flat': {'lcb': .01}, 'graph': {'lcb': .02}},
                           'graph_top4': {'difference': .04, 'lcb': .01}}}
    latency = {'summary': {arm: {'p95': .1, 'work': {'unified_picks': 1}} for arm in ('flat', 'graph')}}
    assert selection(config, offline, latency) == 'graph'
    latency['summary']['graph']['p95'] = 2.1
    assert selection(config, offline, latency) == 'flat'
    offline['offline']['values']['flat']['lcb'] = -.006
    assert selection(config, offline, latency) is None
