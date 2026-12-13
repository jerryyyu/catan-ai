"""Offline OpenHex purchase parity. No driver registration or policy history edits."""

from collections import Counter
from dataclasses import replace

from catan_ai.openhex_tuned import OpenHexTunedP1T12sPlanner
from catan_ai.pv_search import DECK_PRIOR
from scripts.joint_polished import score
from tools.openhex.state import DEV_CARDS, Seats, dev_remaining, engine_turn, public_view


def scoring_view(view, state, color):
    """Supply lifetime public plays to deck_prior only, after building the planner world."""
    snapshot = public_view(state, color)
    seats = Seats(snapshot["turnOrder"])
    if (
        seats.engine(color) != view.seat
        or snapshot["currentPlayer"] != color
        or engine_turn(snapshot) != view.turn
        or {p["color"] for p in snapshot["players"]} != set(seats.order)
        or len(snapshot["players"]) != 4
        or view.phase != "actions"
        or view.setup_index != 0
        or not view.events
        or view.events[-1]["action"]["type"] != "openhex_hands"
        or any(e["action"]["type"] == "play_development" for e in view.events)
    ):
        raise ValueError("expected matching arena snapshot")
    own = view.players[view.seat]
    if own.development is None or len(own.development) != own.development_count:
        raise ValueError("invalid own development count")
    known = Counter(own.development)
    plays = []
    limits = dict(DECK_PRIOR)
    for p in snapshot["players"]:
        seat = seats.engine(p["color"])
        player = view.players[seat]
        if seat == view.seat:
            if known != Counter({DEV_CARDS[k]: v for k, v in p["devCards"].items()}):
                raise ValueError("own hand mismatch")
        elif player.development_count != p["devCardCount"] or player.development is not None:
            raise ValueError("opponent hand mismatch")
        played = p["playedDevCards"]
        if player.knights != played.get("knight", 0):
            raise ValueError("knights mismatch")
        for name, n in played.items():
            card = DEV_CARDS.get(name)
            if card is None or card == "victory_point" or type(n) is not int or not 0 <= n <= limits[card]:
                raise ValueError("invalid public play")
            plays.extend(dict(seat=seat, action=dict(type="play_development", card=card)) for _ in range(n))
    known.update(e["action"]["card"] for e in plays)
    bought = len(plays) + sum(p.development_count for p in view.players)
    if (
        known - Counter(limits)
        or bought != 25 - dev_remaining(snapshot)
        or bought != sum(e["action"]["type"] == "buy_development" for e in view.events)
    ):
        raise ValueError("inconsistent development deck")
    return replace(view, events=(*view.events, *plays))


def paired_scores(planner, critic, view, state, color, plans, history):
    """Use the same projected world, unchanged filtered policy tokens and legal menu."""
    adjusted = scoring_view(view, state, color)
    if not isinstance(planner, OpenHexTunedP1T12sPlanner) or planner.VALUE_ARM != "t12s":
        raise ValueError("expected T12s planner")
    root = planner._world(view)
    # Avoid dispatching through a candidate's critic override on the control arm.
    control = OpenHexTunedP1T12sPlanner._score_sequences(planner, adjusted, view.seat, plans, root)
    candidate = score(critic, adjusted, plans, root, history)
    if [s for s, _, _ in control] != plans or [s for s, _, _ in candidate] != plans:
        raise ValueError("unmatched plans")
    return control, candidate
