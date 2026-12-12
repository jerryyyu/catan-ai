"""Research-only #227 actor value for the existing joint policy beam."""
from dataclasses import replace
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np
import torch

from catan_ai.observation import Observation
from catan_ai.purchase_scoring import deck_prior
from catan_ai.unified_graph_features import GLOBAL, graph_features
from catan_ai.unified_history import history_ids
from scripts.joint_beam import JointPolicy, predictable
from scripts.joint_model import JointModel
from scripts.joint_value_residual import features, probability
from scripts.t13_policy_data import board_layout

SEAL = 'd3fd2e3b1fbcba338f3b3e3e36e24dba1548fd0f361af6578005b723bb9f0f21'


def checked(path, digest):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('blend artifact mismatch')
    return data


def variants(view, world, path, events):
    """The production replay has paid for a purchase but has not drawn a card."""
    seat = view.seat
    if world.phase != 'actions' or world.current != seat or any(
            not predictable(a) and not (i == len(path)-1 and a['type'] == 'buy_development')
            for i, a in enumerate(path)):
        raise ValueError('requires a completed deterministic plan or final purchase')
    after = Observation.from_game(world, seat, include_events=False)
    # Keep visible counts, but use the simulated public VP if longest road changed.
    players = tuple(p if i == seat else replace(view.players[i], public_points=p.public_points)
                    for i, p in enumerate(after.players))
    history = events + tuple(dict(seat=seat, action=a) for a in path)
    after = replace(after, players=players, events=history, rolled=view.rolled, setup_index=view.setup_index)
    if not path or path[-1]['type'] != 'buy_development':
        yield 1., after
        return
    prior = deck_prior(replace(view, events=events), seat)
    total = sum(n for _, n in prior)
    own = players[seat]
    for card, n in prior:
        if card == 'victory_point' and world.players[seat].points >= 9:
            yield n/total, None
            continue
        drawn = replace(own, development=own.development+(card,),
                        development_count=own.development_count+1,
                        development_turns=own.development_turns+(view.turn,))
        yield n/total, replace(after, players=players[:seat]+(drawn,)+players[seat+1:])


@torch.inference_mode()
def corrected(model, weights, views):
    graph = np.asarray([graph_features(v) for v in views], dtype=np.float32)
    history = torch.tensor([history_ids(v.events, v.seat) for v in views], dtype=torch.long)
    tokens = model.encode(torch.from_numpy(graph), history)
    logits = model.value(tokens[:, GLOBAL])
    odds = (logits[:, 0] - torch.logsumexp(logits[:, 1:], 1)).numpy()
    result = probability(features(graph, odds) @ weights)
    if not np.isfinite(result).all():
        raise ValueError('invalid value estimate')
    return result


class Blend:
    def __init__(self, production, model, weights, read_history):
        self.production, self.model = production, model
        self.weights, self.read_history = weights, read_history
        self.decisions = self.changed = self.rows = 0

    def _world(self, view):
        return self.production._world(view)

    def _score_sequences(self, view, seat, seqs, base_world):
        scored = self.production._score_sequences(view, seat, seqs, base_world=base_world)
        if len(scored) < 2 or any(z == math.inf for _, z, _ in scored):
            return scored
        events = self.read_history()[1] if self.read_history else view.events
        values = np.zeros(len(scored))
        indices, masses, views = [], [], []
        for i, (path, z, world) in enumerate(scored):
            if not math.isfinite(z):
                raise ValueError('invalid production value')
            for mass, obs in variants(view, world, path, events):
                if obs is None:
                    values[i] += mass
                else:
                    indices.append(i)
                    masses.append(mass)
                    views.append(obs)
        if views:
            np.add.at(values, indices, np.asarray(masses)*corrected(self.model, self.weights, views))
        logits = np.array([z for _, z, _ in scored])
        blended = (probability(logits)+values)/2
        self.decisions += 1
        self.rows += len(views)
        self.changed += int(np.argmax(blended) != np.argmax(logits))
        odds = np.log(blended.clip(1e-15, 1)) - np.log((1-blended).clip(1e-15, 1))
        return [(path, float(p), w) for (path, _, w), p in zip(scored, odds, strict=True)]


def policy(production, receipt, checkpoint, read_history=None):
    seal = json.loads(checked(receipt, SEAL))
    if json.loads(json.dumps(production.admission_identity())) != seal["production"]:
        raise ValueError("production identity mismatch")
    raw = checked(checkpoint, seal['fit']['checkpoint'])
    state = torch.load(BytesIO(raw), map_location='cpu', weights_only=True)
    model = JointModel(board_layout(), width=64).eval()
    model.load_state_dict(state['state_dict'])
    scorer = Blend(production, model, np.asarray(seal['weights']), read_history)
    return JointPolicy(model, width=3, scorer=scorer, read_history=read_history)
