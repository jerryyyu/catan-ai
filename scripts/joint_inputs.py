"""Observation-only features for the joint model and both replay formats."""

from dataclasses import replace

from catan_ai.engine import RESOURCES
from catan_ai.unified_graph_features import (ACTION_TYPES, GLOBAL, PLAYER_START, PLAYERS,
                                     graph_features, legal_action_features)
from catan_ai.unified_history import history_ids

KINDS = ACTION_TYPES + ('offer_trade', 'settle')
HEADS = ('policy', 'placement', 'proposal', 'response', 'confirmation')
ROUTE = {'offer_trade': 'proposal', 'settle': 'confirmation',
         'accept_trade': 'response', 'reject_trade': 'response'}


def bundle(cards):
    remaining = dict(cards)
    counts = tuple(remaining.pop(r.value, 0) for r in RESOURCES)
    if remaining or any(type(n) is not int or n < 0 for n in counts):
        raise ValueError('invalid resource bundle')
    return counts


def joint_inputs(view, *, candidates=None, settlement_offer=None):
    """Use engine/bridge candidates in order. Never append the demonstrated action.

    For OpenHex confirmation, the public standing offer is identical across
    candidates. Selecting the global node represents cancellation or broadcast.
    """
    options = view.actions if candidates is None else tuple(candidates)
    ordinary = tuple(a for a in options if a['type'] not in ('offer_trade', 'settle')
                     and not (a['type'] == 'discard' and 'resources' in a))
    encoded = iter(legal_action_features(replace(view, actions=ordinary)))
    actions = []
    for action in options:
        kind = action['type']
        give = receive = {}
        if kind in ('offer_trade', 'settle'):
            if kind == 'settle' and settlement_offer is None:
                raise ValueError('missing public offer')
            offer = action if kind == 'offer_trade' else settlement_offer
            give, receive = offer['give'], offer['receive']
            partner = action.get('recipient') if kind == 'offer_trade' else action['partner']
            if partner is not None and (partner not in range(PLAYERS) or partner == view.seat):
                raise ValueError('invalid trade partner')
            node = GLOBAL if partner is None else PLAYER_START + (partner - view.seat) % PLAYERS
            base = (node, KINDS.index(kind), 0, 0, 0)
        elif kind == 'discard' and 'resources' in action:
            give = action['resources']
            base = (GLOBAL, KINDS.index(kind), 0, 0, 0)
        else:
            base = next(encoded)
        route = 'placement' if view.phase == 'setup_settlement' else ROUTE.get(kind, 'policy')
        actions.append((*base, HEADS.index(route), *bundle(give), *bundle(receive)))
    if len(set(actions)) != len(actions):
        raise ValueError('ambiguous candidate encoding')
    return dict(graph=graph_features(view), history=history_ids(view.events, view.seat), actions=actions)
