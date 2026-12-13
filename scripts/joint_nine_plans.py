"""Offline scorer only. #372 must pass before testing rankings. No planner registration."""

from dataclasses import replace
import math

import torch

from catan_ai.encoding import encode_world
from catan_ai.purchase_scoring import deck_prior, purchase_variants
from catan_ai.pv_search import _replay
from catan_ai.unified_graph_features import GLOBAL, graph_features
from catan_ai.unified_history import history_ids
from scripts import joint_polished as polished

# joint_nine_blend.calibrate on #369 9fa1d255bad6e33346bbc94466621afbe95a3d6f3bc368f81178c030fa0ba379
BETA = ((0.4260697616700334, 0.9256522336742509), (0.21722541082919042, 1.2036092316886144))


def sigmoid(z):
    if not math.isfinite(z):
        raise ValueError("invalid logit")
    t = math.exp(-abs(z))
    return 1 / (1 + t) if z >= 0 else t / (1 + t)


def predictions(z, q):
    """Raw T12s, raw tuned, calibrated T12s and calibrated probability blend."""
    if not 0 < q < 1:
        raise ValueError("invalid tuned probability")
    p = sigmoid(z)
    mix = (p + q) / 2
    if not 0 < mix < 1:
        raise ValueError("invalid blend")
    (a, b), (c, d) = BETA
    return p, q, sigmoid(a + b * z), sigmoid(c + d * (math.log(mix) - math.log1p(-mix)))


def legal_shape(seq):
    for i, move in enumerate(seq):
        kind = move["type"]
        if kind == "buy_development" and i == len(seq) - 1:
            continue
        if kind == "play_development" and move["card"] in ("road_building", "year_of_plenty"):
            continue
        if kind not in ("build_city", "build_road", "build_settlement", "bank_trade"):
            raise ValueError("unsupported move or trailing purchase suffix")


@torch.inference_mode()
def score(bot, tuned, view, plans):
    """Input is the caller's native plan menu. Skip incomplete or unreplayable plans for both arms."""
    seat = view.seat
    me = view.players[seat]
    if view.phase != "actions" or me.public_points + me.development.count("victory_point") != 9:
        raise ValueError("requires own nine")
    if any(p.resources is not None or p.development is not None for i, p in enumerate(view.players) if i != seat):
        raise ValueError("unfiltered opponent")
    root = bot._world(view)
    context = replace(view, setup_index=0)
    prior = deck_prior(view, seat)
    tiles, graphs, histories, menu = [], [], [], []
    for seq in plans:
        legal_shape(seq)
        if (
            seq
            and seq[-1]["type"] == "buy_development"
            and sum(e["action"]["type"] == "buy_development" for e in view.events) >= 25
        ):
            raise ValueError("empty public deck")
        if seq and seq[0] not in view.actions:
            raise ValueError("illegal first action")
        replay = _replay(root.clone(), seat, seq)
        if replay is None:
            continue
        world, bought = replay
        if world.winner == seat:
            menu.append((seq, [(1.0, None)]))
            continue
        if world.current != seat or world.phase != "actions" or {"type": "end_turn"} not in world.legal_actions(seat):
            continue
        if world.players[seat].points != 9:
            raise ValueError("outside own-nine calibration")
        obs = polished.afterstate(context, world, seq, view.events)
        variants = polished.variants(obs, prior if bought else None, 9)
        base = (
            purchase_variants(world, seat, view, prior=prior) if bought else [(1.0, False, encode_world(world, seat))]
        )
        spec = []
        for (w, won, x), (weight, child) in zip(base, variants, strict=True):
            if w != weight or won != (child is None):
                raise ValueError("unmatched draw")
            if won:
                spec.append((w, None))
                continue
            spec.append((w, len(tiles)))
            tiles.append(x)
            graphs.append(graph_features(child))
            histories.append(history_ids(child.events, seat))
        menu.append((seq, spec))
    if not any(not seq for seq, _ in menu):
        raise ValueError("missing immediate handoff")
    encoded = tuned.encode(torch.tensor(graphs, dtype=torch.float32), torch.tensor(histories, dtype=torch.long))
    logits = tuned.value(encoded[:, GLOBAL]).double()
    if logits.shape != (len(tiles), 4) or not logits.isfinite().all():
        raise ValueError("invalid tuned output")
    scores = [predictions(z, q) for z, q in zip(bot._logits(tiles), logits.softmax(1)[:, 0].tolist(), strict=True)]
    # A forced win is certain. For purchases, calibrate nonterminal draws before taking expectation.
    return [
        (seq, tuple(math.fsum(w * (1.0 if i is None else scores[i][k]) for w, i in spec) for k in range(4)))
        for seq, spec in menu
    ]
