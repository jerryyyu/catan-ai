"""Graph policy and value prototype over an acting player's observation."""

import torch
from torch import nn
from torch.nn import functional as F

from .engine import RESOURCES
from .unified_readout import HISTORY, VOCAB, history_ids

HEXES, VERTICES, EDGES, PLAYERS = 19, 54, 72, 4
VERTEX_START = HEXES
EDGE_START = VERTEX_START + VERTICES
PLAYER_START = EDGE_START + EDGES
GLOBAL = PLAYER_START + PLAYERS
FEATURES = 35
ACTION_TYPES = (
    'roll', 'end_turn', 'build_settlement', 'build_city', 'build_road',
    'buy_development', 'play_development', 'bank_trade', 'discard',
    'move_robber', 'steal', 'accept_trade', 'reject_trade',
)
CARDS = ('knight', 'road_building', 'monopoly', 'year_of_plenty', 'victory_point')
PHASES = ('setup_settlement', 'setup_road', 'roll', 'actions', 'trade_response',
          'free_roads', 'discard', 'steal', 'robber')
RESOURCE_ID = {resource.value: index + 1 for index, resource in enumerate(RESOURCES)}
DETERMINISTIC_PLAN_ACTIONS = frozenset({'build_settlement', 'build_city', 'build_road', 'bank_trade'})


def topology(board):
    """The engine's base-board incidence layout, independent of terrain and numbers."""
    return tuple(tile.vertices for tile in board.tiles), tuple(board.edges)


def adjacency(layout):
    tiles, edges = layout
    if len(tiles) != HEXES or len(edges) != EDGES:
        raise ValueError('expected the four-player base board')
    connected = torch.eye(GLOBAL + 1, dtype=torch.bool)

    def link(first, second):
        connected[first, second] = connected[second, first] = True

    for tile, vertices in enumerate(tiles):
        for vertex in vertices:
            link(tile, VERTEX_START + vertex)
    for index, (first, second) in enumerate(edges):
        link(EDGE_START + index, VERTEX_START + first)
        link(EDGE_START + index, VERTEX_START + second)
        link(VERTEX_START + first, VERTEX_START + second)
    connected[GLOBAL, PLAYER_START:GLOBAL] = True
    connected[PLAYER_START:GLOBAL, GLOBAL] = True
    return ~connected


def graph_features(view):
    """A public board graph plus the observer's private hand and development cards."""
    rows = [[0.0] * FEATURES for _ in range(GLOBAL + 1)]
    for index, tile in enumerate(view.board.tiles):
        row = rows[index]
        row[RESOURCE_ID.get(tile.resource, 0)] = 1
        row[6] = (tile.number or 0) / 12
        row[7] = index == view.robber_tile

    for vertices, resource in view.board.ports:
        for vertex in vertices:
            rows[VERTEX_START + vertex][6 + RESOURCE_ID.get(resource, 0)] = 1
    edge_ids = {edge: index for index, edge in enumerate(view.board.edges)}
    for offset in range(PLAYERS):
        player = view.players[(view.seat + offset) % PLAYERS]
        for buildings, kind in ((player.settlements, 4), (player.cities, 5)):
            for vertex in buildings:
                row = rows[VERTEX_START + vertex]
                row[offset] = row[kind] = 1
        for edge in player.roads:
            rows[EDGE_START + edge_ids[edge]][offset] = 1
        row = rows[PLAYER_START + offset]
        row[offset] = 1
        row[4:8] = [player.resource_count / 20, player.development_count / 8,
                    player.public_points / 10, player.knights / 5]
        if offset == 0:
            row[8:13] = [player.resources[resource] / 10 for resource in RESOURCES]
            row[13:18] = [player.development.count(card) / 5 for card in CARDS]

    row = rows[GLOBAL]
    if view.phase == 'finished':
        row[34] = 1
    else:
        row[PHASES.index(view.phase)] = 1
    row[9:14] = [view.turn / 100, (view.rolled or 0) / 12, view.setup_index / 8,
                 float(view.played_development), view.free_roads / 2]
    row[14:18] = [float(view.trade_offer is not None), sum(view.discard_remaining.values()) / 20,
                  float(view.longest_road_holder == view.seat), float(view.largest_army_holder == view.seat)]
    row[18:23] = [view.rates[resource] / 4 for resource in RESOURCES]
    if view.trade_offer is not None:
        offer = view.trade_offer
        row[23:28] = [offer['give'].get(resource.value, 0) / 5 for resource in RESOURCES]
        row[28:33] = [offer['receive'].get(resource.value, 0) / 5 for resource in RESOURCES]
        row[33] = (offer['owner'] - view.seat) % PLAYERS / (PLAYERS - 1)
    return rows


def legal_action_features(view):
    """Encode engine-listed actions. The leading index selects the action's graph node."""
    edge_ids = {edge: index for index, edge in enumerate(view.board.edges)}
    features = []
    for action in view.actions:
        kind = action['type']
        node = GLOBAL
        if 'vertex' in action:
            node = VERTEX_START + action['vertex']
        elif 'edge' in action:
            node = EDGE_START + edge_ids[tuple(action['edge'])]
        elif 'tile' in action:
            node = action['tile']
        elif 'victim' in action:
            node = PLAYER_START + (action['victim'] - view.seat) % PLAYERS
        if kind == 'bank_trade':
            resources = [action['give'], action['receive']]
        elif 'resource' in action:
            resources = [action['resource']]
        else:
            resources = action.get('resources', ())
        first, second = ([RESOURCE_ID[resource] for resource in resources] + [0, 0])[:2]
        card = 1 + CARDS.index(action['card']) if 'card' in action else 0
        features.append((node, ACTION_TYPES.index(kind), first, second, card))
    return features


def decision_inputs(view, public_events):
    return {
        'graph': graph_features(view),
        'history': history_ids(public_events, view.seat),
        'actions': legal_action_features(view),
    }


class GraphPolicyValue(nn.Module):
    """Share one graph encoding across the masked policy and seat-value heads."""

    def __init__(self, layout, width=64, *, graph=True):
        super().__init__()
        self.register_buffer('local_mask', adjacency(layout), persistent=False)
        node_types = [0] * HEXES + [1] * VERTICES + [2] * EDGES + [3] * PLAYERS + [4]
        self.register_buffer('node_types', torch.tensor(node_types), persistent=False)
        self.use_graph = graph
        self.node_position = nn.Parameter(torch.zeros(GLOBAL + 1, width))
        self.project = nn.Linear(FEATURES, width)
        self.kind = nn.Embedding(5, width)
        self.history = nn.Embedding(VOCAB, width, padding_idx=0)
        self.history_position = nn.Parameter(torch.zeros(HISTORY, width))
        self.local = nn.ModuleList(
            nn.TransformerEncoderLayer(width, 4, width * 2, dropout=0, batch_first=True)
            for _ in range(2)
        )
        self.global_attention = nn.TransformerEncoderLayer(width, 4, width * 2, dropout=0, batch_first=True)
        self.action_kind = nn.Embedding(len(ACTION_TYPES), width)
        self.resources = nn.Embedding(len(RESOURCES) + 1, width, padding_idx=0)
        self.second_resource = nn.Embedding(len(RESOURCES) + 1, width, padding_idx=0)
        self.card = nn.Embedding(len(CARDS) + 1, width, padding_idx=0)
        self.policy = nn.Sequential(nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, 1))
        self.value = nn.Linear(width, PLAYERS)
        self.after_delta = nn.Linear(FEATURES, width, bias=False)
        self.after_value = nn.Sequential(nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, PLAYERS))

    def encode(self, graph, history):
        nodes = self.project(graph) + self.kind(self.node_types) + self.node_position
        for layer in self.local:
            nodes = layer(nodes, src_mask=self.local_mask if self.use_graph else None)
        events = self.history(history) + self.history_position
        padding = F.pad(history.eq(0), (GLOBAL + 1, 0), value=False)
        tokens = self.global_attention(torch.cat((nodes, events), dim=1), src_key_padding_mask=padding)
        return tokens[:, :GLOBAL + 1]

    def policy_logits(self, tokens, actions, legal_mask):
        global_token = tokens[:, GLOBAL]
        node, kind, first, second, card = actions.unbind(-1)
        selected = tokens.gather(1, node.unsqueeze(-1).expand(-1, -1, tokens.size(-1)))
        action = selected + self.action_kind(kind) + self.resources(first) + self.second_resource(second) + self.card(card)
        context = global_token.unsqueeze(1).expand_as(action)
        policy = self.policy(torch.cat((action, context), dim=-1)).squeeze(-1)
        return policy.masked_fill(~legal_mask, torch.finfo(policy.dtype).min)

    def plan_values(self, tokens, root, afterstates):
        """Score a batch of afterstates from one encoding of each root."""
        difference = afterstates - root.unsqueeze(1)
        changed = difference.ne(0).any(-1, keepdim=True)
        delta = self.after_delta(difference)
        pooled = ((delta + tokens.unsqueeze(1)) * changed).sum(-2) / changed.sum(-2).clamp_min(1)
        global_token = tokens[:, GLOBAL].unsqueeze(1).expand_as(pooled)
        return self.after_value(torch.cat((global_token, pooled), dim=-1))

    def forward(self, graph, history, actions, legal_mask):
        tokens = self.encode(graph, history)
        return self.policy_logits(tokens, actions, legal_mask), self.value(tokens[:, GLOBAL])


def collate_decisions(decisions):
    """Batch the variable legal sets; -100 marks decisions without a policy target."""
    width = max(1, max(len(row['inputs']['actions']) for row in decisions))
    actions = torch.zeros((len(decisions), width, 5), dtype=torch.long)
    legal = torch.zeros((len(decisions), width), dtype=torch.bool)
    for index, row in enumerate(decisions):
        options = row['inputs']['actions']
        if options:
            actions[index, :len(options)] = torch.tensor(options)
            legal[index, :len(options)] = True
    return {
        'graph': torch.tensor([row['inputs']['graph'] for row in decisions], dtype=torch.float32),
        'history': torch.tensor([row['inputs']['history'] for row in decisions]),
        'actions': actions, 'legal_mask': legal,
        'policy_target': torch.tensor([row['policy_target'] for row in decisions]),
        'value_target': torch.tensor([row['value_target'] for row in decisions]),
    }



def policy_value_loss(policy, value, policy_target, value_target):
    """Average over labelled decisions separately for each head."""
    eligible = policy_target.ne(-100)
    policy_loss = F.cross_entropy(policy, policy_target, reduction='sum') / eligible.sum().clamp_min(1)
    value_loss = F.cross_entropy(value, value_target)
    return policy_loss, value_loss
