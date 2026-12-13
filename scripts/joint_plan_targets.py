"""Counterfactual value supervision. The caller owns TRAIN seed isolation and plan selection."""

from dataclasses import dataclass, replace

import torch

from catan_ai.purchase_scoring import deck_prior
from catan_ai.pv_search import _replay
from catan_ai.unified_graph_features import graph_features
from catan_ai.unified_history import history_ids
from scripts import joint_plan_fork as fork, joint_polished as polished
from scripts.joint_nine_plans import legal_shape


@dataclass(frozen=True)
class Inputs:
    kind: str
    graph: torch.Tensor
    history: torch.Tensor
    # [plan, projected draw], plus any mass on an immediate victory.
    weights: torch.Tensor
    wins: torch.Tensor


def inputs(view, planner, left, right):
    """Project complete plans before either continuation runs. Match the setup-zero critic."""
    seat = view.seat
    if view.phase != "actions" or len(view.players) != 4 or left == right:
        raise ValueError("expected two distinct action plans")
    if any(
        p.resources is not None or p.development is not None or p.development_turns is not None
        for i, p in enumerate(view.players)
        if i != seat
    ):
        raise ValueError("unfiltered opponent")
    context = replace(view, setup_index=0)
    root = planner._world(view)
    graphs, histories, columns = [], [], []
    wins = [0.0, 0.0]
    for side, plan in enumerate((left, right)):
        legal_shape(plan)
        if plan and plan[0] not in view.actions:
            raise ValueError("illegal first action")
        replay = _replay(root.clone(), seat, plan)
        if replay is None:
            raise ValueError("invalid projected plan")
        world, bought = replay
        if world.winner is not None or world.current != seat or {"type": "end_turn"} not in world.legal_actions(seat):
            raise ValueError("expected nonterminal handoff")
        if bought and sum(e["action"]["type"] == "buy_development" for e in view.events) >= 25:
            raise ValueError("empty deck")
        obs = polished.afterstate(context, world, plan, view.events)
        prior = deck_prior(view, seat) if bought else None
        for weight, child in polished.variants(obs, prior, world.players[seat].points):
            if child is None:
                wins[side] += weight
                continue
            columns.append([weight, 0.0] if side == 0 else [0.0, weight])
            graphs.append(graph_features(child))
            histories.append(history_ids(child.events, seat))
    if not columns:
        raise ValueError("no learnable outcomes")
    kind = "stop" if not left or not right else ("within" if left[0]["type"] == right[0]["type"] else "between")
    return Inputs(
        kind,
        torch.tensor(graphs, dtype=torch.float32),
        torch.tensor(histories, dtype=torch.long),
        torch.tensor(columns, dtype=torch.float32).T.contiguous(),
        torch.tensor(wins, dtype=torch.float32),
    )


def capture(game, bots, left, right):
    """Only the label path sees the true hidden state. Neither fork consumes the trunk RNG."""
    seat = game.current
    view = fork.Observation.from_game(game, seat)
    if len(view.events) != len(game.events) or not game.record_events:
        raise ValueError("requires complete actor history")
    x = inputs(view, bots[seat], left, right)
    branches = [fork.commit_plan(game, plan) for plan in (left, right)]
    labels = []
    for child in branches:
        result = fork.finish(child, fork.fork_bots(bots))
        labels.append(float(result["winner"] == seat))
    return x, torch.tensor(labels, dtype=torch.float32)


def paired_loss(logits, weights, wins, labels):
    """Concatenate draw rows, block-diagonalize weights and flatten paired labels in plan order."""
    n = labels.numel()
    if (
        not n
        or n % 2
        or labels.shape != (n,)
        or wins.shape != (n,)
        or logits.ndim != 2
        or logits.shape[1] != 4
        or weights.shape != (n, len(logits))
    ):
        raise ValueError("invalid paired batch")
    if (
        not ((labels == 0) | (labels == 1)).all()
        or (weights < 0).any()
        or (wins < 0).any()
        or not torch.allclose(weights.sum(1) + wins, torch.ones_like(wins), rtol=0, atol=1e-6)
    ):
        raise ValueError("invalid targets or draw mass")
    error = (weights @ logits.softmax(-1)[:, 0] + wins - labels).view(-1, 2)
    # Keep ties. Individual Brier terms identify the level, the paired term targets the difference.
    return error.square().mean() + 0.5 * (error[:, 0] - error[:, 1]).square().mean()


def batch_loss(model, examples):
    """Encode the two plans and all nonterminal draw variants in one batch."""
    from catan_ai.unified_graph_features import GLOBAL

    features, labels = zip(*examples, strict=True)
    if any(
        y.shape != (2,)
        or x.weights.shape != (2, len(x.graph))
        or x.wins.shape != (2,)
        or len(x.history) != len(x.graph)
        for x, y in zip(features, labels, strict=True)
    ):
        raise ValueError("misaligned paired example")
    device = next(model.parameters()).device
    graph = torch.cat([x.graph for x in features]).to(device)
    history = torch.cat([x.history for x in features]).to(device)
    logits = model.value(model.encode(graph, history)[:, GLOBAL]).float()
    return paired_loss(
        logits,
        torch.block_diag(*(x.weights for x in features)).to(device),
        torch.cat([x.wins for x in features]).to(device),
        torch.cat(labels).to(device),
    )
