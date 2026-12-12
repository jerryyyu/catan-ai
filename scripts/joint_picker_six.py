"""Replace only the policy checkpoint in #203 and replay its exact DEV menus."""
from contextlib import ExitStack
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

from scripts.joint_rank import RankProbe, first, summarize
from scripts.joint_union import (
    BACKEND, JointModel, board_layout, continuation_games, inspect_game, inventory,
    publish, refuse_existing, scale_identity, sha256, source_revision, unpack,
)

CONTROL = Path('runs/control.json')
FIT = Path('runs/six')
WEIGHTS = FIT/'epoch-2.pt'
PLAN = dict(control='7d1322d5346d7f252c56546dbf4de6b0ebb515ca0b346e0093a2205e31a67c5f',
            producer='94341376a35d462a2401275d8b5b8101110a3820',
            gate='Exploratory reused DEV. Require positive paired game 95% lower bound on exact '
                 'agreement gain over #203, fewer bank trades when teacher ends, no loss of exact '
                 'purchase or combined city and settlement hits, and picker p95 below 2 seconds. '
                 'A failed fit remains failed regardless of picker results.')


class Picker(RankProbe):
    def compare(self, view, target):
        self.starts = None
        start = time.monotonic()
        pick = self._pick(view, view.seat)
        ms = (time.monotonic()-start)*1000
        if pick is None or first(pick) not in view.actions or first(pick) not in self.starts:
            raise ValueError('illegal choice')
        return dict(kind=target['type'], pick_kind=first(pick)['type'], after=target in self.starts,
                    ranked_hit=first(pick) == target, ranked_ms=ms)


def paired(old, new, cfg):
    if set(old) != set(new) or len(old) != cfg['games']:
        raise ValueError('different DEV games')
    counts = []
    times = []
    for seed, rows in old.items():
        if not rows or len({r['index'] for r in rows}) != len(rows):
            raise ValueError('invalid sample')
        hits = [0]*11
        for a, b in zip(rows, new[seed], strict=True):
            if (a['index'], a['kind']) != (b['index'], b['kind']):
                raise ValueError('unmatched decision')
            times.append(b['ranked_ms'])
            hits[0] += 1
            for j, r in enumerate((a, b)):
                correct = r['ranked_hit']
                if correct and (not r['after'] or r['kind'] != r['pick_kind']):
                    raise ValueError('inconsistent hit')
                hits[1+j] += correct
                hits[3+j] += r['kind'] == 'end_turn' and r['pick_kind'] == 'bank_trade'
                hits[5+j] += correct and r['kind'] == 'buy_development'
                hits[7+j] += correct and r['kind'] in ('build_city', 'build_settlement')
                hits[9+j] += r['after']
        counts.append(hits)
    if not np.isfinite(times).all() or min(times) < 0:
        raise ValueError('invalid timing')
    x = np.asarray(counts)
    draw = np.random.default_rng(cfg['seed']).integers(len(x), size=(cfg['bootstrap'], len(x)))
    samples = x[draw, :3].sum(1)
    ci = np.quantile((samples[:, 2]-samples[:, 1])/samples[:, 0], [.025, .975]).tolist()
    n, *pairs = x.sum(0).tolist()
    p95 = float(np.quantile(times, .95))
    return dict(n=n, hits=pairs[:2], bank_instead_of_end=pairs[2:4], buys=pairs[4:6],
                builds=pairs[6:8], coverage=pairs[8:], gain_ci95=ci, p95_ms=p95,
                passed=ci[0] > 0 and pairs[3] < pairs[2] and pairs[5] >= pairs[4]
                and pairs[7] >= pairs[6] and p95 < cfg['max_p95_ms'])


def verify(control, cfg):
    identity = json.loads(Path('runs/identity.json').read_bytes())['identity']
    fit = json.loads((FIT/'DONE.json').read_bytes())
    if (sha256(CONTROL) != PLAN['control'] or control['config'] != cfg
            or control['summary'] != summarize(control['games'], cfg)
            or control['backend'] != 'cython' or control['truncated_seeds']
            or control['fit'] != scale_identity(Path('runs/scale'), Path('runs/input'), cfg)
            or fit['revision'] != dict(head=PLAN['producer'], dirty=False)
            or fit['parent'] != control['fit'] or identity['parent'] != control['fit']
            or fit['passed'] != identity['fit_passed'] or fit['device'] != 'mps'
            or sha256(FIT/'DONE.json') != identity['receipt']
            or fit['epochs'][-1]['epoch'] != 2 or identity['checkpoint'] != sha256(WEIGHTS)
            or fit['epochs'][-1]['sha256'] != identity['checkpoint']
            or any(fit['inputs'][k] != v for k, v in control['inputs'].items())
            or [s for n, s in fit['roles']['dev'] if n == 'greedy-1'] != sorted(map(int, control['games']))):
        raise ValueError('unmatched model or control')
    return identity


def run(out, *, weights=WEIGHTS, check=verify, plan=PLAN, compare=paired):
    refuse_existing(out)
    start = time.monotonic()
    rev = source_revision()
    if rev['dirty'] or BACKEND != 'cython':
        raise ValueError('requires clean Cython')
    cfg = json.loads(Path('experiments/joint-172-rank.json').read_bytes())
    control = json.loads(CONTROL.read_bytes())
    identity = check(control, cfg)
    torch.set_num_threads(1)
    torch.manual_seed(cfg['seed'])
    model = JointModel(board_layout(), width=64).eval()
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True)['state_dict'])
    bot = Picker(random.Random(cfg['seed']), model, cfg, None)
    games = {}
    source = Path('runs/greedy')
    scale = json.loads(Path('experiments/joint-172-scale.json').read_bytes())
    receipt = source/'shard-00001.receipt.json'
    with ExitStack() as stack:
        archives, hashes, roles = inventory(Path('runs/input'), scale, stack)
        if (hashes != control['inputs'] or sha256(receipt) != scale['source_sha256']['greedy-1']
                or {str(s) for n, s in roles['dev'] if n == 'greedy-1'} != set(control['games'])):
            raise ValueError('cache mismatch')
        for replay in continuation_games(source, 1):
            seed = str(replay['seed'])
            if seed in control['games']:
                if seed in games:
                    raise ValueError('duplicate game')
                data = unpack(archives['greedy-1'].read(seed))
                games[seed] = inspect_game(bot, replay, data, cfg, include_end=True)
                if len(games) % 10 == 0:
                    print(len(games), flush=True)
    if (source_revision() != rev or identity != check(control, cfg)
            or sha256(receipt) != scale['source_sha256']['greedy-1']
            or bot.admission_identity() != control['production']):
        raise ValueError('changed inputs or production planner')
    summary = compare(control['games'], games, cfg)
    report = dict(plan=plan, config=cfg, revision=rev, backend=BACKEND, identity=identity,
                  games=games, summary=summary, truncated_seeds=[], elapsed_s=time.monotonic()-start)
    publish(out, lambda p: p.write_text(json.dumps(report, allow_nan=False)))
    print(summary)


if __name__ == '__main__':
    run(Path(sys.argv[1]))
