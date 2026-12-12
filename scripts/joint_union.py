"""Add policy continuations to the production picker and measure teacher coverage."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from catan_ai.engine import BACKEND
from catan_ai.openhex_tuned import OpenHexTunedP1T12sPlanner
from scripts.artifact_guard import publish, refuse_existing, sha256
from scripts.joint_beam import continuations, model_scores, predictable
from scripts.joint_cache import unpack
from scripts.joint_fit import inventory
from scripts.joint_model import JointModel
from scripts.joint_openhex import JointExtractor, continuation_games, fold_steps
from scripts.joint_routing import scale_identity
from scripts.t13_policy_data import board_layout
from tools.openhex.arena import source_revision


def eligible(action):
    return predictable(action) or action['type'] == 'buy_development'


def union_paths(view, base, history, scorer, rank, width, depth, *, initial=None):
    """Use real public history for policy and original hand estimates for t12s."""
    def policy(obs, moves):
        context = replace(obs, events=history + obs.events[len(view.events):])
        return rank(context, moves)

    moves = [a for a in view.actions if eligible(a)]
    if not moves:
        return base
    scores = policy(view, moves) if initial is None else initial(moves)
    _, extra, _ = continuations(view, moves, scores, policy, scorer, width, depth)
    result = list(base)
    for plan in extra:
        if plan and plan not in result:
            result.append(plan)
    return result


class UnionPlanner(OpenHexTunedP1T12sPlanner):
    E = T = True
    A = False

    def __init__(self, rng, model, cfg, read_history):
        super().__init__(rng)
        self.model = model
        self.cfg = cfg
        self.read_history = read_history
        self.enabled = True

    def _beam_scores(self, obs, moves):
        return model_scores(self.model, obs, moves)

    def _openhex_sequences(self, view, seat):
        base = super()._openhex_sequences(view, seat)
        if not self.enabled:
            return base
        return self._extend(view, base)

    def _extend(self, view, base):
        return union_paths(view, base, view.events if self.read_history is None else self.read_history(), self,
                           self._beam_scores,
                           self.cfg['width'], self.cfg['depth'])


class Probe(UnionPlanner):
    def _score_sequences(self, *args, **kwargs):
        scored = super()._score_sequences(*args, **kwargs)
        self.starts = [seq[0] if seq else {'type': 'end_turn'} for seq, _, _ in scored]
        return scored

    def compare(self, view, target):
        self.enabled = False
        control = self._pick(view, view.seat)
        before = self.starts
        self.enabled = True
        start = time.monotonic()
        pick = self._pick(view, view.seat)
        ms = (time.monotonic()-start)*1000
        if self.starts[:len(before)] != before or control is None or pick is None:
            raise ValueError('lost scored production plan')
        a, b = [seq[0] if seq else {'type': 'end_turn'} for seq in (control, pick)]
        if a not in view.actions or b not in view.actions:
            raise ValueError('illegal plan start')
        return dict(kind=target['type'], base_kind=a['type'], union_kind=b['type'],
                    before=target in before, after=target in self.starts,
                    base_hit=a == target, hit=b == target, changed=a != b,
                    added=len(self.starts)-len(before), ms=ms)


def inspect_game(bot, replay, data, cfg, *, include_end=False):
    extractor = JointExtractor(replay)
    positions = []

    def capture(state, action):
        extractor.on_action(state, action)
        for j, (obs, options, _) in enumerate(extractor.pending):
            i = len(extractor.rows) - len(extractor.pending) + j
            inputs, labels, seat, phase = extractor.rows[i]
            chosen = labels['policy']
            if phase != 'actions' or chosen < 0:
                continue
            end = options[chosen]['type'] == 'end_turn' and any(map(eligible, obs.actions))
            if not eligible(options[chosen]) and not (include_end and end):
                continue
            lo, hi = data['offsets'][i:i+2]
            if (seat != obs.seat or data['labels'][i, 0] != chosen
                    or not np.array_equal(data['actions'][lo:hi], inputs['actions'])
                    or not np.array_equal(data['history'][i], inputs['history'])
                    or not np.array_equal(data['graph'][i], np.asarray(inputs['graph'], dtype=np.float32))):
                raise ValueError('different teacher position')
            positions.append((i, obs, options[chosen]))

    final = fold_steps(replay, capture)
    if (len(extractor.rows) != len(data['labels']) or len(extractor.history) != len(extractor.rows)
            or {p['color']: p['botId'] for p in replay['players']}[final.winner.value] != replay['winnerBotId']):
        raise ValueError('replay mismatch')
    rng = random.Random(cfg['seed'] + replay['seed'])
    rows = []
    for i, obs, target in rng.sample(positions, min(cfg['sample_per_game'], len(positions))):
        history = tuple(extractor.history[:i])
        bot.read_history = lambda history=history: history
        rows.append(dict(index=i, **bot.compare(obs, target)))
    return rows


def summarize(games, cfg):
    keys = ('before', 'after', 'base_hit', 'hit', 'changed', 'added')
    counts = np.array([[len(rows), *(sum(r[k] for r in rows) for k in keys)] for rows in games.values()])
    if len(games) != cfg['games'] or min(counts[:, 0]) < 1:
        raise ValueError('incomplete games')
    n, *totals = counts.sum(0)
    means = dict(zip(keys, np.array(totals)/n))
    ids = np.random.default_rng(cfg['seed']).integers(len(games), size=(cfg['bootstrap'], len(games)))
    sample = counts[ids].sum(1).T
    lo, hi = np.quantile((sample[2]-sample[1])/sample[0], [.025, .975])
    p95 = np.quantile([r['ms'] for rows in games.values() for r in rows], .95)
    return dict(n=int(n), **means, coverage_gain_ci95=[lo, hi], p95_ms=p95,
                passed=bool(lo > 0 and means['hit'] >= means['base_hit'] and p95 < cfg['max_p95_ms']))


def run(root, greedy, fit, out, *, probe=Probe, summary=summarize, ranked=False, reuse=False):
    start = time.monotonic()
    refuse_existing(out)
    revision = source_revision()
    if revision['dirty'] or BACKEND != 'cython':
        raise ValueError('clean Cython checkout required')
    spec = 'reuse' if reuse else 'rank' if ranked else 'union'
    cfg = json.loads(Path(f'experiments/joint-172-{spec}.json').read_bytes())
    shard = cfg.get('shard', 0)
    source = f'greedy-{shard}'
    scale = json.loads(Path('experiments/joint-172-scale.json').read_bytes())
    identity = scale_identity(fit, root, cfg)
    torch.set_num_threads(1)
    torch.manual_seed(cfg['seed'])
    model = JointModel(board_layout(), width=scale['width']).eval()
    weights = torch.load(fit / 'epoch-3.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(weights['state_dict'])
    bot = probe(random.Random(cfg['seed']), model, cfg, None)
    games = {}
    with ExitStack() as stack:
        archives, hashes, roles = inventory(root, scale, stack)
        expected = {seed for name, seed in roles['dev'] if name == source}
        if sha256(greedy/f'shard-{shard:05d}.receipt.json') != scale['source_sha256'][source]:
            raise ValueError('wrong replay source')
        for replay in continuation_games(greedy, shard):
            seed = replay['seed']
            if seed in expected:
                if seed in games:
                    raise ValueError('duplicate replay')
                games[seed] = inspect_game(bot, replay, unpack(archives[source].read(str(seed))), cfg,
                                           include_end=ranked)
                if len(games) % 10 == 0:
                    print('games', len(games), flush=True)
        if set(games) != expected:
            raise ValueError('missing DEV games')
    if revision != source_revision() or identity != scale_identity(fit, root, cfg):
        raise ValueError('inputs changed')
    report = dict(config=cfg, revision=revision, backend=BACKEND, fit=identity, inputs=hashes,
                  production=bot.admission_identity(), games=games, truncated_seeds=[],
                  summary=summary(games, cfg), elapsed_s=time.monotonic()-start)
    publish(out, lambda p: p.write_text(json.dumps(report, allow_nan=False)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'greedy', 'fit', 'out'):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
