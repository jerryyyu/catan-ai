"""Opt-in CPU picker benchmark. Preserve raw plan order and first-move scoring."""
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
import random
import sys
import time

import torch

from scripts import joint_hybrid_a2 as a2
from scripts import joint_picker_speed as bench
from scripts.joint_inputs import BoardEncoder, joint_inputs
from scripts.joint_rank import RankedPlanner, first
from scripts.joint_union import UnionPlanner, union_paths

PLAN = dict(bench.PLAN, seed=172310)


def decisive(scored, cap):
    if not scored:
        return True
    best, peak, _ = max(scored, key=lambda row: row[1])
    return all(first(path) == first(best) or value < peak-cap for path, value, _ in scored)


class LazyPicker(RankedPlanner):
    context = None
    tokens = None
    calls = 0

    def scores(self, view, moves, root):
        data = joint_inputs(view, candidates=moves, encoder=self.encoder)
        if not root or self.tokens is None:
            graph = torch.from_numpy(data['graph']).unsqueeze(0)
            tokens = self.model.encode(graph, torch.tensor([data['history']]))
            self.calls += 1
            if root:
                self.tokens = tokens
        else:
            tokens = self.tokens
        actions = torch.tensor([data['actions']])
        mask = torch.ones(actions.shape[:2], dtype=torch.bool)
        return self.model.policy_logits(tokens, actions, mask).log_softmax(-1)[0].tolist()

    @torch.inference_mode()
    def _pick(self, view, seat, fixed=True):
        if not fixed or not self.ranking or not self.enabled:
            return super()._pick(view, seat, fixed)
        if self.model.training or self.context is not None or next(self.model.parameters()).device.type != 'cpu':
            raise ValueError('requires non-reentrant CPU inference')
        self.encoder = BoardEncoder()
        self.context = replace(view, events=self.read_history())
        try:
            return UnionPlanner._pick(self, view, seat, fixed)
        finally:
            self.prior = self.tokens = self.context = self.encoder = None

    def _extend(self, view, base):
        if self.context is None:
            return super()._extend(view, base)
        width = self.cfg['width']

        def rank(obs, moves, root=False):
            if bench.irrelevant(moves, width):
                return [0.]*len(moves)
            return self.scores(obs, moves, root)

        return union_paths(view, base, self.context.events, self, rank, width, self.cfg['depth'],
                           initial=lambda moves: rank(self.context, moves, True))

    def _argmax(self, scored):
        # The caller discards the returned score in both the plain and road-biased picks.
        if self.context is not None and self.prior is None and not decisive(scored, self.cfg['max_penalty']):
            moves = self.context.actions
            self.prior = moves, self.scores(self.context, moves, True)
        return super()._argmax(scored)


class Optimized(bench.Capture, LazyPicker):
    pass


class Pair(bench.Pair):
    def __init__(self, model, cfg):
        self.order = 0
        self.arms = [cls(random.Random(PLAN['seed']), model, cfg, lambda: self.read_history())
                     for cls in (bench.Standard, Optimized)]


def run(out):
    start = time.monotonic()
    bench.refuse_existing(out)
    rev = bench.source_revision()
    if rev['dirty'] or bench.BACKEND != 'cython':
        raise ValueError('requires clean Cython')
    cfg = json.loads(a2.full.SPEC.read_bytes())
    scale = json.loads(Path('experiments/joint-172-scale.json').read_bytes())
    bots = {'158': Pair(a2.joint_u158.load(a2.STEMS['158']), cfg['picker']),
            '500': Pair(a2.field.load(a2.STEMS['500'], a2.full.SPEC), cfg['picker'])}
    games = {k: {} for k in bots}
    index = PLAN['shard']
    name = f'greedy-{index}'
    root = Path('runs/greedy')
    with ExitStack() as stack:
        archives, hashes, roles = bench.inventory(Path('runs/input'), scale, stack)
        if bench.sha256(root/f'shard-{index:05d}.receipt.json') != scale['source_sha256'][name]:
            raise ValueError('wrong source')
        keys = random.Random(PLAN['seed']).sample([s for n, s in roles['dev'] if n == name], PLAN['games']+1)
        seen = set()
        for replay in bench.continuation_games(root, index):
            seed = replay['seed']
            if seed not in keys:
                continue
            if seed in seen or (not seen) != (seed == min(keys)):
                raise ValueError('warmup order')
            seen.add(seed)
            data = bench.unpack(archives[name].read(str(seed)))
            for k, bot in bots.items():
                rows = bench.inspect_game(bot, replay, data, PLAN, include_end=True)
                if seed != min(keys):
                    games[k][seed] = rows
            print('games', len(seen), flush=True)
    if set(keys) != seen or bench.source_revision() != rev:
        raise ValueError('incomplete timing')
    metrics = {k: bench.summary(g) for k, g in games.items()}
    result = dict(plan=PLAN, inputs=hashes, revision=rev, backend=bench.BACKEND, games=games,
                  metrics=metrics, elapsed_s=time.monotonic()-start, truncated_seeds=[])
    bench.publish(out, lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print(metrics)


if __name__ == '__main__':
    run(Path(sys.argv[1]))
