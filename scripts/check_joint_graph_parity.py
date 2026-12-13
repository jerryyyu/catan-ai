"""Fail closed on v1 graph upgrade drift. Fixed history isolates the graph path.

This is a deterministic wiring test with initialized weights. It cannot establish
strength or qualify history reconstruction from irreversible v1 token hashes.
"""
from collections import Counter
import json
import random

import numpy as np
import torch

from catan_ai.bots import HeuristicBot
from catan_ai.engine import Game
from catan_ai.observation import Observation
from scripts.joint_inputs import joint_inputs
from scripts.t13_policy_data import board_layout
from scripts.unified_v2_features import graph_features_v2, history_tokens_v2, upgrade_cached_graph_v2
from scripts.unified_v2_model import UnifiedV2Model
from scripts.unified_v2_train import collate_v2_batch


def fixture(seed):
    game = Game.new(list('abcd'), seed)
    bot = HeuristicBot(random.Random(seed))
    for _ in range(3000):
        if game.winner is not None:
            return
        seat = game.current
        view = Observation.from_game(game, seat)
        action = bot.choose(view, seat)
        yield view
        game.apply(seat, action)
    raise ValueError('fixture did not finish')


@torch.inference_mode()
def compare(views, model, convert=upgrade_cached_graph_v2):
    if model.training:
        raise ValueError('requires eval mode')
    columns, heads, phases = Counter(), Counter(), Counter()
    rows = []
    changed = choices = flips = 0

    def flush():
        nonlocal choices, flips
        batch, _ = collate_v2_batch(rows)
        scores = model(**batch)
        for name, logits in scores.items():
            if not torch.isfinite(logits).all():
                raise ValueError('nonfinite ' + name)
            different = ~torch.isclose(logits[0::2], logits[1::2], atol=2e-5, rtol=2e-5)
            heads[name] += int(different.flatten(1).any(1).sum())
        picks = scores['policy'].argmax(-1)
        if not batch['legal_mask'].gather(1, picks[:, None]).all():
            raise ValueError('illegal policy choice')
        choices += int((batch['legal_mask'][::2].sum(1) > 1).sum())
        flips += int((picks[::2] != picks[1::2]).sum())
        rows.clear()

    for view in views:
        inputs = joint_inputs(view)
        live = graph_features_v2(view)
        cached = convert(np.asarray(inputs['graph'], dtype=np.float32), view.board)
        if live.keys() != cached.keys():
            raise ValueError('feature keys')
        mismatch = False
        for name, x in live.items():
            y = cached[name]
            if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError('invalid ' + name)
            bad = (np.abs(x-y) > 1e-5).reshape(-1, x.shape[-1]).any(0)
            mismatch |= bool(bad.any())
            columns.update(f'{name}.{i}' for i in np.flatnonzero(bad))
        changed += mismatch
        phases[view.phase] += 1
        history = history_tokens_v2(view.events, view.seat, view.board)
        for feats in (live, cached):
            rows.append(dict(feats=feats, actions=inputs['actions'], history=history))
        if len(rows) == 64:
            flush()
    if rows:
        flush()
    if not choices:
        raise ValueError('no non-forced decisions')
    return dict(decisions=sum(phases.values()), phases=phases, feature_mismatches=changed,
                columns=columns, output_mismatches=heads, nonforced=choices, flips=flips,
                passed=not (changed or any(heads.values()) or flips))


def probe_model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(172)
        return UnifiedV2Model(board_layout(), d_model=64, shared_layers=1,
                              branch_layers=1, n_heads=4, dropout=0.).eval()


if __name__ == '__main__':
    torch.set_num_threads(1)
    result = compare(fixture(172), probe_model())
    print(json.dumps(dict(seed=172, weights='initialized', **result), allow_nan=False))
    raise SystemExit(0 if result['passed'] else 1)
