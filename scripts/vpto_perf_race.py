"""Two public distance fields for the fixed OpenHex road race rule."""

from contextlib import contextmanager
from threading import current_thread, main_thread
from unittest.mock import patch

from catan_ai import openhex_tuned as oh


def _layers(starts, blocked, neighbors, occupied, limit):
    seen = starts | blocked
    front = starts - blocked
    yield front
    for _ in range(limit):
        front = {v for u in front for v in neighbors[u] if v not in seen and (u, v) not in occupied}
        seen.update(front)
        yield front


def score(state, seat):
    me = state.players[seat]
    if len(me.settlements) >= 5:
        return 0.0
    homes = set(me.settlements) | set(me.cities)
    others = set()
    mine = homes.copy()
    theirs = set()
    occupied = set()
    for i, p in enumerate(state.players):
        if i != seat:
            others.update(p.settlements)
            others.update(p.cities)
        source = mine if i == seat else theirs
        for a, b in p.roads:
            source.update((a, b))
            occupied.add((a, b))
            occupied.add((b, a))
    theirs.update(others)
    # Every owned road endpoint already has distance zero. An enemy
    # building can restart its owner's wave but never help a shorter
    # route from a different seat. Only the nearest enemy matters.
    adj = state.board.neighbors
    forbidden = homes | others
    forbidden.update(v for u in homes | others for v in adj[u])
    produced = {
        t.resource
        for t in state.board.tiles
        if isinstance(t.resource, oh.Resource) and not homes.isdisjoint(t.vertices)
    }
    values = oh.spot_values(state.board, produced)
    limit = min(oh.MAX_DISTANCE, 15 - len(me.roads))
    if limit < 0:
        return 0.0
    ours = _layers(mine, others, adj, occupied, limit)
    rivals = _layers(theirs, homes, adj, occupied, limit)
    closer = set()
    best = 0.0
    for d, (front, same) in enumerate(zip(ours, rivals, strict=True)):
        for v in front - forbidden:
            if v in values:
                factor = oh.RACE_FACTOR[2 if v in closer else 1 if v in same else 0]
                best = max(best, values[v] * oh.DISTANCE_DECAY**d * factor)
        closer.update(same)
    return best


@contextmanager
def fast_race(*, verify=False):
    """Use only in a dedicated, serial offline worker. Patch the picker's module for this scope."""
    if current_thread() is not main_thread() or oh.race_value is not _reference:
        raise RuntimeError("requires an isolated serial worker with the original scorer")

    def checked(state, seat):
        value = score(state, seat)
        if value.hex() != _reference(state, seat).hex():
            raise ValueError("road race score mismatch")
        return value

    with patch.object(oh, "race_value", checked if verify else score):
        yield


_reference = oh.race_value
