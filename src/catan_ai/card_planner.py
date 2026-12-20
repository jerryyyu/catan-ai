"""Approximate public-history resource estimates for Monopoly selection."""
from .engine import FrozenDict, Resource
from .numeric import csum
from .planner import ProductionRobberPlanner, WEIGHTS


_RESOURCES = tuple(Resource)
_FOLDS = {}  # performance only: resumable folds keyed by the first event object


def _fold(hands, event):
    action, seat = event['action'], event['seat']
    if 'resource_deltas' in event:
        for hand, delta in zip(hands, event['resource_deltas']):
            for resource, count in delta.items():
                hand[Resource(resource)] += count
    elif action['type'] in ('steal', 'discard'):
        source = action['victim'] if action['type'] == 'steal' else seat
        total = csum(hands[source].values())
        if total:
            for resource in _RESOURCES:
                amount = hands[source][resource] / total
                hands[source][resource] -= amount
                if action['type'] == 'steal':
                    hands[seat][resource] += amount
    for hand, count in zip(hands, event['counts']):
        for resource in _RESOURCES:
            hand[resource] = max(0.0, hand[resource])
        total = csum(hand.values())
        for resource in _RESOURCES:
            hand[resource] = hand[resource] * count / total if total else count / len(_RESOURCES)


def resource_estimates(events):
    """Card-counted hands from public history: a left fold over ``events``.

    An event's ``resource_deltas`` fold exactly; a steal or discard without them (hidden from this
    viewer) moves one card's worth proportionally. Under ``Game.public_discards`` (the OpenHex rule)
    every discard carries its ``resource_deltas``, so discards fold exactly for every viewer.

    Performance only: when ``events`` extends a sequence seen before — every folded
    event is the identical object, in order (``Game.observed_view_events`` returns
    read-only shared events) — the fold resumes from the stored state instead of
    restarting; the arithmetic and its order are unchanged. Stored entries hold the
    event objects themselves, so identities cannot be reused. Only trusted histories
    take part — every event a recursively read-only ``FrozenDict`` from the engine —
    because identity proves unchanged contents only for immutable events; plain
    (copied, unpickled, hand-built) events always fold from scratch.
    """
    if type(events) is not tuple and type(events) is not list:
        events = list(events)
    if not events:
        return [{r: 0.0 for r in _RESOURCES} for _ in range(4)]
    is_tuple = type(events) is tuple
    first_id = id(events[0])
    entry = _FOLDS.get(first_id)
    if entry is not None:
        seen, state = entry
        if is_tuple and events is seen:
            return [dict(h) for h in state]
        n_seen = len(seen)
        if (n_seen <= len(events)
                and all(a is b for a, b in zip(seen, events))
                and all(type(e) is FrozenDict for e in events[n_seen:])):
            hands = [dict(h) for h in state]
            for event in events[n_seen:]:
                _fold(hands, event)
            if is_tuple or len(events) > n_seen:
                _FOLDS[first_id] = (events if is_tuple else tuple(events), [dict(h) for h in hands])
            return hands
    hands = [{r: 0.0 for r in _RESOURCES} for _ in range(4)]
    trusted = all(type(e) is FrozenDict for e in events)
    for event in events:
        _fold(hands, event)
    if trusted:
        if len(_FOLDS) > 64:
            _FOLDS.clear()
        _FOLDS[first_id] = (events if is_tuple else tuple(events), [dict(h) for h in hands])
    return hands


class CardPlanner(ProductionRobberPlanner):
    needs_history = True

    def choose(self, view, seat):
        action = super().choose(view, seat)
        if action['type'] != 'play_development' or action['card'] != 'monopoly':
            return action
        estimates = resource_estimates(view.events)
        choices = [a for a in view.actions if a['type'] == 'play_development' and a['card'] == 'monopoly']
        def value(candidate):
            resource = Resource(candidate['resource'])
            return WEIGHTS[resource] * sum(hand[resource] for s, hand in enumerate(estimates) if s != seat)
        return max(choices, key=value)
