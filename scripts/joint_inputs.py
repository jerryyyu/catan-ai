"""Observation-only features for the joint model and both replay formats."""

from dataclasses import replace

from catan_ai.engine import RESOURCES
from catan_ai.unified_graph_features import (ACTION_TYPES, GLOBAL, PLAYER_START, PLAYERS,
                                     graph_features, legal_action_features)
from catan_ai.unified_history import HISTORY, history_ids

KINDS = ACTION_TYPES + ('offer_trade', 'settle')
HEADS = ('policy', 'placement', 'proposal', 'response', 'confirmation')
ROUTE = {'offer_trade': 'proposal', 'settle': 'confirmation',
         'accept_trade': 'response', 'reject_trade': 'response'}


RESOURCE_NAMES = tuple(r.value for r in RESOURCES)
EMPTY = (0,) * len(RESOURCE_NAMES)


def bundle(cards):
    if not cards and isinstance(cards, dict):
        return EMPTY
    remaining = dict(cards)
    counts = tuple(remaining.pop(r, 0) for r in RESOURCE_NAMES)
    if remaining or any(type(n) is not int or n < 0 for n in counts):
        raise ValueError('invalid resource bundle')
    return counts


class ReplayEncoder:
    """Per-game only. Emitted public actions are immutable, roll totals can arrive later."""

    def __init__(self):
        self.tokens = {}

    def history(self, events, seat):
        events = events[-HISTORY:]
        result = [0] * (HISTORY - len(events))
        for event in events:
            key = (id(event), seat, event.get('rolled'))
            entry = self.tokens.get(key)
            if entry is None:
                # Hold the event to prevent identity reuse during this game.
                entry = self.tokens[key] = (event, history_ids([event], seat)[-1])
            result.append(entry[1])
        return result

    @staticmethod
    def graph(view):
        import numpy as np
        from catan_ai.unified_graph_features import FEATURES

        # Convert populated rows only and release the nested Python lists
        # immediately, instead of retaining one per decision until pack().
        rows = graph_features(view)
        graph = np.zeros((GLOBAL + 1, FEATURES), dtype=np.float32)
        zero = [0.] * FEATURES
        indices = [i for i, row in enumerate(rows) if row != zero]
        graph[indices] = [rows[i] for i in indices]
        return graph


class BoardEncoder(ReplayEncoder):
    """Reuse only immutable board features. Each decision owns a separate float32 array."""

    board = None

    def graph(self, view):
        import numpy as np
        from catan_ai.unified_graph_features import FEATURES, dynamic_features, static_features

        # OpenHex reconstructs equivalent frozen boards on consecutive decisions.
        if self.board is not view.board and self.board != view.board:
            template = np.zeros((GLOBAL + 1, FEATURES), dtype=np.float32)
            static_features(view.board, template)
            self.edge_ids = {edge: i for i, edge in enumerate(view.board.edges)}
            self.template = template
            self.board = view.board
        rows = self.template.copy()
        if view.robber_tile is not None and 0 <= view.robber_tile < len(view.board.tiles):
            rows[view.robber_tile, 7] = 1
        return dynamic_features(view, rows, self.edge_ids)


def joint_inputs(view, *, candidates=None, settlement_offer=None, encoder=None):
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
    if encoder is not None:
        return dict(graph=encoder.graph(view), history=encoder.history(view.events, view.seat), actions=actions)
    return dict(graph=graph_features(view), history=history_ids(view.events, view.seat), actions=actions)
