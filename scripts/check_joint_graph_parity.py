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
from catan_ai.unified_graph_features import CARDS
from scripts.joint_cache import pack, unpack
from scripts.joint_inputs import BoardEncoder, joint_inputs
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


def cache_pairs(views):
    """Exercise the per-game encoder and the on-disk XOR format before v2 conversion."""
    views = list(views)
    if not views:
        return
    encoder = BoardEncoder()
    data = unpack(pack([(joint_inputs(v, encoder=encoder), {}) for v in views]))
    if len(data['graph']) != len(views) or len(data['offsets']) != len(views) + 1:
        raise ValueError('cache row count')
    if data['offsets'][0] != 0 or data['offsets'][-1] != len(data['actions']):
        raise ValueError('cache action boundaries')
    for i, view in enumerate(views):
        inputs = joint_inputs(view)
        start, end = data['offsets'][i:i+2]
        actions = data['actions'][start:end]
        graph = data['graph'][i]
        if not np.array_equal(graph, np.asarray(inputs['graph'], dtype=np.float32)):
            raise ValueError(f'cache graph row {i}')
        if not np.array_equal(data['history'][i], inputs['history']):
            raise ValueError(f'cache history row {i}')
        if not np.array_equal(actions, np.asarray(inputs['actions']).reshape(-1, 16)):
            raise ValueError(f'cache menu row {i}')
        yield view, graph, inputs['actions'], actions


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

    for view, graph, menu, saved_menu in cache_pairs(views):
        live = graph_features_v2(view)
        cached = convert(graph, view.board)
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
        for feats, actions in ((live, menu), (cached, saved_menu)):
            rows.append(dict(feats=feats, actions=actions, history=history))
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


def diagnostic_converter(views, *, recover_counts):
    """Counterfactual only. The v1 graph does not contain all this metadata."""
    iterator = iter(views)

    def convert(graph, board):
        view = next(iterator)
        feats = upgrade_cached_graph_v2(graph, board)
        feats['global'][38:42] = 0
        feats['global'][38 + view.seat] = 1
        players = feats['player']
        players[:, 9:11] = 0
        for col, holder in enumerate((view.longest_road_holder, view.largest_army_holder), 9):
            if holder is not None:
                players[(holder - view.seat) % 4, col] = 1
        actor = view.players[view.seat]
        players[0, 41:45] = 0
        for card, bought in zip(actor.development, actor.development_turns, strict=True):
            if bought < view.turn and card != 'victory_point':
                players[0, 41 + CARDS.index(card)] += 0.2
        if recover_counts:
            for col, denom in ((11, 14), (13, 19)):
                players[:, col] = np.rint(players[:, col] * denom) / denom
        return feats
    return convert


if __name__ == '__main__':
    torch.set_num_threads(1)
    model = probe_model()
    passed = True
    for seed in (172, 173, 174):
        views = list(fixture(seed))
        result = compare(views, model)
        passed &= result['passed']
        report = dict(seed=seed, weights='initialized', actual=result)
        if not result['passed']:
            for name, recover in (('live_metadata', False), ('live_metadata_and_counts', True)):
                report[name] = compare(views, model, diagnostic_converter(views, recover_counts=recover))
        print(json.dumps(report, allow_nan=False), flush=True)
    raise SystemExit(0 if passed else 1)
