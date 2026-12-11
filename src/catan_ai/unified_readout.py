"""A shared public-history encoder with a batched candidate-afterstate readout."""

import hashlib
import json

import torch
from torch import nn

from catan_ai.encoding import encode, size
from catan_ai.observation import Observation
from catan_ai.purchase_scoring import purchase_variants
from catan_ai.pv_search import _replay, candidate_sequences

HISTORY = 48
VOCAB = 4096
WIDTH = 64


def history_ids(events, seat):
    """Tokenize visible event fields and retain their order and actor-relative seat."""
    tokens = []
    for event in events[-HISTORY:]:
        action = event['action']
        # Discards hide the resource even in the player's own observation.
        if action['type'] == 'discard':
            action = {'type': 'discard'}
        key = json.dumps([(event['seat'] - seat) % 4, action, event.get('rolled')],
                         sort_keys=True, separators=(',', ':'))
        digest = hashlib.blake2s(key.encode(), digest_size=4).digest()
        tokens.append(1 + int.from_bytes(digest, 'little') % (VOCAB - 1))
    return [0] * (HISTORY - len(tokens)) + tokens


class UnifiedReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.board = nn.Linear(size(), WIDTH)
        self.events = nn.Embedding(VOCAB, WIDTH, padding_idx=0)
        self.positions = nn.Parameter(torch.zeros(HISTORY + 1, WIDTH))
        layer = nn.TransformerEncoderLayer(WIDTH, 4, 128, dropout=0.0, batch_first=True)
        self.trunk = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.delta = nn.Linear(size(), WIDTH)
        self.head = nn.Sequential(nn.Linear(2 * WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, 1))

    def context(self, root, history):
        tokens = torch.cat((self.board(root).unsqueeze(1), self.events(history)), dim=1)
        mask = nn.functional.pad(history.eq(0), (1, 0), value=False)
        return self.trunk(tokens + self.positions, src_key_padding_mask=mask)[:, 0]

    def forward(self, root, history, afterstates):
        context = self.context(root, history)
        changes = self.delta(afterstates - root.unsqueeze(1))
        joined = torch.cat((context.unsqueeze(1).expand_as(changes), changes), dim=-1)
        return self.head(joined).squeeze(-1)


def candidate_batch(bot, view, seat, width):
    """T9's proposal order and purchase branches, with indices into one feature matrix."""
    root = encode(view, bot._world(view))
    rows, options = [], []
    for seq in candidate_sequences(bot, view, seat, width):
        replayed = _replay(bot._world(view), seat, seq)
        if replayed is None:
            continue
        world, bought = replayed
        if world.winner == seat:
            variants = [(1.0, True, None)]
        elif bought:
            variants = purchase_variants(world, seat, view)
        else:
            variants = [(1.0, False, encode(Observation.from_game(world, seat, include_events=False), world))]
        branches = []
        for weight, won, features in variants:
            branches.append((weight, None if won else len(rows)))
            if not won:
                rows.append(features)
        options.append((seq, branches))
    return root, rows, options


def plan_probabilities(options, leaf_probabilities):
    return [sum(weight * (1.0 if i is None else float(leaf_probabilities[i])) for weight, i in branches)
            for _, branches in options]


def best_plan(options, leaf_probabilities):
    """Prefer a forced win, preserving proposal order on equal scores."""
    if not options:
        return None
    scores = plan_probabilities(options, leaf_probabilities)
    _, (plan, _) = max(
        enumerate(options),
        key=lambda item: (
            any(weight == 1.0 and row is None for weight, row in item[1][1]),
            scores[item[0]],
        ),
    )
    return plan


@torch.inference_mode()
def predict(model, root, history, rows):
    if not rows:
        return []
    return model(torch.tensor([root]), torch.tensor([history]), torch.tensor([rows]))[0].sigmoid().tolist()


POLICY_WIDTHS = {'planner_unified_readout_4': 4, 'planner_unified_readout_8': 8}


def weights_identity():
    """Bind a run to the exact externally supplied experimental weights."""
    import os
    from pathlib import Path

    raw_path = os.environ.get('CATAN_UNIFIED_READOUT_WEIGHTS')
    expected = os.environ.get('CATAN_UNIFIED_READOUT_SHA256')
    if not raw_path or not expected:
        raise ValueError('unified readout needs a weights path and SHA-256')
    path = Path(raw_path).resolve(strict=True)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError('unified readout weights do not match declared SHA-256')
    return {'path': str(path), 'sha256': actual, 'torch': torch.__version__}
