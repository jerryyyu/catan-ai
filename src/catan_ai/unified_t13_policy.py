"""Experimental T13 policy prior and batched afterstate value inside P1+E+T."""

from functools import lru_cache
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path

import torch

from .engine import Game
from .observation import Observation
from .openhex_tuned import OpenHexTunedP1Planner
from .pv_search import _replay, served_sequences
from .unified_graph import (
    DETERMINISTIC_PLAN_ACTIONS, GLOBAL, PLAYER_START, GraphPolicyValue,
    decision_inputs, graph_features, topology,
)

PREFIX = 'planner_unified_t13_'
ARMS = ('flat', 'graph')
PROPOSAL_BUDGET = 4
ROOT = Path(__file__).resolve().parents[2]
DECLARATION = ROOT / 'experiments' / 'unified-t13-encoder-v1.json'


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def model_identity(arm):
    path = os.environ.get('CATAN_UNIFIED_T13_MODEL')
    expected = os.environ.get('CATAN_UNIFIED_T13_SHA256')
    if arm not in ARMS or not path or not expected:
        raise ValueError('T13 DEV requires the declared arm and a SHA-256-pinned checkpoint')
    path = Path(path).resolve(strict=True)
    if _digest(path.read_bytes()) != expected:
        raise ValueError('T13 DEV checkpoint differs from its SHA-256 pin')
    return {'arm': arm, 'path': str(path), 'sha256': expected,
            'declaration_sha256': _digest(DECLARATION.read_bytes()), 'torch': str(torch.__version__)}


@lru_cache(maxsize=2)
def load_model(path, sha256, arm, declaration_sha256):
    raw = Path(path).read_bytes()
    if _digest(raw) != sha256:
        raise ValueError('T13 DEV checkpoint changed during loading')
    checkpoint = torch.load(BytesIO(raw), map_location='cpu', weights_only=True)
    if checkpoint['arm'] != arm or checkpoint['declaration_sha256'] != declaration_sha256:
        raise ValueError('T13 DEV checkpoint arm or declaration mismatch')
    board = Game.new(list('abcd'), 0).board
    with torch.random.fork_rng(devices=[]):
        model = GraphPolicyValue(topology(board), width=checkpoint['width'], graph=arm == 'graph')
    model.load_state_dict(checkpoint['state'])
    return model.eval()


def _key(action):
    return json.dumps(action, sort_keys=True, separators=(',', ':'))


def _deterministic(seq):
    return all(action['type'] in DETERMINISTIC_PLAN_ACTIONS for action in seq)


class UnifiedT13Planner(OpenHexTunedP1Planner):
    """Keep the served setup, expansion override, trades, and stochastic choices."""

    E = T = True
    A = False

    def __init__(self, arm, rng):
        super().__init__(rng)
        self.arm = arm
        identity = model_identity(arm)
        torch.set_num_threads(1)
        self.readout = load_model(identity['path'], identity['sha256'], arm, identity['declaration_sha256'])
        self.stats.update(unified_picks=0, unified_changed=0, unified_pass_through=0)

    def admission_identity(self):
        return {**super().admission_identity(), 'unified_t13': model_identity(self.arm),
                'unified_proposal_budget': PROPOSAL_BUDGET, 'unified_torch_threads': torch.get_num_threads()}

    @torch.inference_mode()
    def _pick(self, view, seat, fixed=True):
        incumbent = super()._pick(view, seat, fixed)
        if not fixed or incumbent is None or not _deterministic(incumbent):
            self.stats['unified_pass_through'] += 1
            return incumbent
        choices = [(i, action) for i, action in enumerate(view.actions)
                   if action['type'] in DETERMINISTIC_PLAN_ACTIONS]
        if not choices:
            return incumbent

        base = self._world(view)
        for _, action in choices:
            applied = _replay(base.clone(), seat, [action])
            if applied is not None and applied[0].winner == seat:
                return [action]

        visible = decision_inputs(view, view.events)
        root = torch.tensor([visible['graph']], dtype=torch.float32)
        context = self.readout.encode(root, torch.tensor([visible['history']]))
        encoded = torch.tensor([[visible['actions'][index] for index, _ in choices]])
        scores = self.readout.policy_logits(context, encoded, torch.ones(encoded.shape[:2], dtype=torch.bool))[0]
        selected = sorted(range(len(choices)), key=lambda i: (-float(scores[i]), i))[:PROPOSAL_BUDGET]
        continuations = {_key(seq[0]): seq for _, seq in served_sequences(self, view, seat) if _deterministic(seq)}

        # The incumbent is first to preserve its move when scores tie.
        plans = [incumbent, []] if incumbent else [[]]
        first_moves = {_key(incumbent[0])} if incumbent else set()
        for i in selected:
            _, action = choices[i]
            key = _key(action)
            if key not in first_moves:
                plans.append(continuations.get(key, [action]))
                first_moves.add(key)

        result = self._rank_plans(seat, base, visible['graph'], root, context, plans)
        if result is None:
            return incumbent
        self.stats['unified_picks'] += 1
        self.stats['unified_changed'] += result[:1] != incumbent[:1]
        return result

    def _rank_plans(self, seat, base, original, root, context, plans):
        root_prob = float(self.readout.value(context[:, GLOBAL]).softmax(-1)[0, 0])
        values = [-math.inf] * len(plans)
        afterstates, indices = [], []
        for index, seq in enumerate(plans):
            if not seq:
                values[index] = root_prob
                continue
            result = _replay(base.clone(), seat, seq)
            if result is None:
                continue
            world, _ = result
            if world.winner == seat:
                return seq
            features = graph_features(Observation.from_game(world, seat, include_events=False))
            # Our deterministic moves cannot change opponents' public hand counts.
            # Mask the card-counting world's invented totals back to those observed.
            for opponent in range(PLAYER_START + 1, GLOBAL):
                features[opponent][4:6] = original[opponent][4:6]
            afterstates.append(features)
            indices.append(index)
        if afterstates:
            batch = torch.tensor([afterstates], dtype=torch.float32)
            predictions = self.readout.plan_values(context, root, batch).softmax(-1)[0, :, 0].tolist()
            for index, score in zip(indices, predictions):
                values[index] = score
        if any(math.isnan(value) for value in values):
            return None
        return plans[max(range(len(plans)), key=values.__getitem__)]
