"""Paired DEV history intervention on identical replay decisions. No gameplay verdict."""

import argparse
from collections import Counter, defaultdict
from itertools import islice
import json
from pathlib import Path
import time

import torch

from catan_ai.engine import BACKEND
from catan_ai.unified_history import HISTORY, history_ids
from scripts.artifact_guard import publish, sha256
from scripts.joint_model import JointModel, collate_joint
from scripts.joint_openhex import JointExtractor, continuation_games, typed_fold
from scripts.t13_policy_data import board_layout
from tools.openhex.arena import source_revision

PILOT = '1346fb3b6b7fa4e95ca07c18c3fad6cf16f46e0f5f3adf482d1cd8173f3f0afb'


class HistoryProbe(JointExtractor):
    def __init__(self, replay):
        super().__init__(replay)
        self.variants = []

    def build(self, decision, obs, seat, **kwargs):
        self.variants.append(dict(synthetic=history_ids(obs.events, seat), empty=[0] * HISTORY))
        return super().build(decision, obs, seat, **kwargs)

    def on_action(self, state, action):
        # A knight and its robber choice may come from one OpenHex action.
        # Rebuild each original context separately, excluding its own move.
        before = len(self.rows)
        super().on_action(state, action)
        for i in range(before, len(self.rows)):
            events = [{k: v for k, v in event.items() if k != 'rolled'}
                      for event in self.history[max(0, i-HISTORY):i]]
            self.variants[i]['pilot'] = history_ids(events, self.rows[i][2])


def paired_rows(game):
    probe = HistoryProbe(game)
    final = typed_fold()(game, probe.on_action)
    bots = {p['color']: p['botId'] for p in game['players']}
    if bots[final.winner.value] != game['winnerBotId']:
        raise ValueError('winner mismatch')
    for (x, y, _, phase), variants in zip(probe.rows, probe.variants, strict=True):
        if y['policy'] >= 0:
            yield phase, x, y, dict(**variants, corrected=x['history'])


@torch.inference_mode()
def score(model, rows):
    totals = defaultdict(Counter)
    for i in range(0, len(rows), 32):
        batch = rows[i:i+32]
        inputs, labels = collate_joint([(x, y) for _, x, y, _ in batch])
        target = labels['policy']
        baseline = None
        for name in ('pilot', 'corrected', 'synthetic', 'empty'):
            inputs['history'] = torch.tensor([v[name] for _, _, _, v in batch])
            logits = model(**inputs)['policy']
            loss = torch.nn.functional.cross_entropy(logits, target, reduction='none')
            best = logits.argmax(1)
            if baseline is None:
                baseline = best
            for (phase, *_), l, hit, diff in zip(batch, loss.tolist(), (best == target).tolist(),
                                                 (best != baseline).tolist(), strict=True):
                for bucket in ('all', phase):
                    totals[name, bucket].update(n=1, loss=l, hit=hit, diff=diff)
    return {name + '/' + phase: dict(n=v['n'], nll=v['loss']/v['n'], accuracy=v['hit']/v['n'],
                                     disagreement=v['diff']/v['n']) for (name, phase), v in totals.items()}


def run(root, fit, out):
    start = time.monotonic()
    revision = source_revision()
    if BACKEND != 'cython' or revision['dirty'] or sha256(fit/'DONE.json') != PILOT:
        raise ValueError('requires clean Cython and pinned pilot')
    receipt = json.loads((fit/'DONE.json').read_bytes())
    path = fit/'epoch-3.pt'
    digest = receipt['epochs'][-1]['sha256']
    if sha256(path) != digest or sha256(root/'shard-00000.receipt.json') != receipt['config']['source_sha256']['greedy-0']:
        raise ValueError('unexpected model or replay source')
    torch.set_num_threads(1)
    torch.manual_seed(172)
    model = JointModel(board_layout(), width=receipt['config']['width']).eval()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['state_dict'])
    seeds = [k for s, k in receipt['roles']['dev'] if s == 'greedy-0'][:16]
    games = (g for g in continuation_games(root, 0) if g['seed'] in seeds)
    results = {}
    for seed, game in zip(seeds, islice(games, len(seeds)), strict=True):
        if seed != game['seed']:
            raise ValueError('DEV order mismatch')
        results[seed] = score(model, list(paired_rows(game)))
        print(seed, results[seed]['synthetic/all'], flush=True)
    if len(results) != 16 or source_revision() != revision or sha256(path) != digest:
        raise ValueError('incomplete or changed pilot')
    report = dict(source=revision, receipt=PILOT, checkpoint=digest, backend=BACKEND, seed=172,
                  games=results, elapsed_s=time.monotonic()-start)
    publish(out, lambda p: p.write_text(json.dumps(report, allow_nan=False)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'fit', 'out'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    run(args.root, args.fit, args.out)
