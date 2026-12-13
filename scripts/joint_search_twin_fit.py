"""S1 fixed one-pass fit and paired offline gate (issue 172, comment 7665273533).

The caller owns S0 authentication and random access. load(seed) returns a
verified (record, sidecar rows) pair, never precomputed labels or features.
"""
from dataclasses import replace
import math
import random
from statistics import fmean, stdev

import torch

from scripts.joint_search_twin_heads import Twins, batch, update
from scripts.joint_search_twin_join import checked_game

ARMS = ('parent', 'hard', 'soft')
FIXTURE = range(31200000, 31200006)


def splits(train, dev):
    for block, size in ((train, 18432), (dev, 2048)):
        if (not isinstance(block, range) or block.step != 1 or len(block) != size
                or block.start < 0 or any(seed in block for seed in FIXTURE)):
            raise ValueError('wrong S1 block or fixture overlap')
    if train.start in dev or dev.start in train:
        raise ValueError('DEV leakage')


def examples(load, seed):
    record, rows = load(seed)
    if record['seed'] != seed:
        raise ValueError('wrong game')
    return checked_game(record, rows, temperature=.10, obs_digest=load.obs_digest)


def minibatches(seeds, load):
    rng = random.Random(172)
    order = list(seeds)
    rng.shuffle(order)
    carry = []
    for start in range(0, len(order), 64):
        window = [x for seed in order[start:start+64] for x in examples(load, seed)]
        rng.shuffle(window)
        carry.extend(window)
        stop = len(carry) // 256 * 256
        for i in range(0, stop, 256):
            yield carry[i:i+256]
        carry = carry[stop:]
    if carry:
        yield carry


@torch.no_grad()
def evaluate_game(parent, twins, rows):
    result = {'eligible': len(rows)}
    if not rows:
        return result
    totals = {k: [[], []] for k in ('full', 'support')}
    for start in range(0, len(rows), 256):
        data = batch(parent, rows[start:start+256])
        for scope, mask in [('full', data.legal), ('support', data.support)]:
            nll, hits = twins.metrics(replace(data, legal=mask))
            totals[scope][0].append(nll.cpu())
            totals[scope][1].append(hits.cpu())
    for scope, (loss, hits) in totals.items():
        nll = torch.cat(loss, 1).double().mean(1).tolist()
        acc = torch.cat(hits, 1).double().mean(1).tolist()
        result[scope] = {k: dict(nll=nll[i], top1=acc[i]) for i, k in enumerate(ARMS)}
    return result


def summarize(games, dev):
    if len(dev) != 2048 or len(games) != 2048 or set(games) != set(dev):
        raise ValueError('incomplete DEV')
    eligible = []
    for seed in dev:
        game = games[seed]
        if type(game['eligible']) is not int or game['eligible'] < 0:
            raise ValueError('invalid count')
        if game['eligible']:
            eligible.append(game)
    report = dict(eligible_games=len(eligible), zero_games=len(dev)-len(eligible),
                  decisions=sum(g['eligible'] for g in eligible), advance=False)
    if not eligible:
        return report
    for scope in ('full', 'support'):
        rows = [g[scope] for g in eligible]
        for row in rows:
            for arm in ARMS:
                loss, acc = row[arm]['nll'], row[arm]['top1']
                if not math.isfinite(loss) or loss < 0 or not 0 <= acc <= 1:
                    raise ValueError('invalid paired metrics')
        means = {a: {m: fmean(r[a][m] for r in rows) for m in ('nll', 'top1')} for a in ARMS}
        gains = [r['hard']['nll']-r['soft']['nll'] for r in rows]
        lower = fmean(gains)-1.645*stdev(gains)/math.sqrt(len(gains)) if len(gains) > 1 else None
        report[scope] = dict(means=means, gain=fmean(gains), lower=lower,
                             top1_delta=fmean(r['soft']['top1']-r['hard']['top1'] for r in rows))
    full = report['full']
    soft, parent = (full['means'][a] for a in ('soft', 'parent'))
    report['advance'] = (len(eligible) >= 1900 and full['gain'] >= .005 and full['lower'] > 0
                         and full['top1_delta'] >= -.005 and soft['nll'] <= parent['nll']
                         and soft['top1'] >= parent['top1'])
    return report


def fit(parent, train, dev, load):
    splits(train, dev)
    if parent.training or any(p.dtype != torch.float32 for p in parent.parameters()):
        raise ValueError('expected float32 frozen evaluator')
    twins = Twins(parent)
    optimizer = torch.optim.AdamW(twins.parameters(), lr=.0003, betas=(.9, .999),
                                  eps=1e-8, weight_decay=.01)
    decisions = steps = 0
    for rows in minibatches(train, load):
        update(twins, optimizer, batch(parent, rows), clip=1.)
        steps += 1
        decisions += len(rows)
    if not steps:
        raise ValueError('empty fit')
    twins.eval()
    games = {seed: evaluate_game(parent, twins, examples(load, seed)) for seed in dev}
    return twins, dict(steps=steps, train_decisions=decisions, games=games, dev=summarize(games, dev))
