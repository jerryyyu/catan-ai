"""Attribute #246 DEV errors by available builds and demonstrated action."""
import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import random
import time

import numpy as np

from scripts.joint_build_transfer import (
    BACKEND, CFG, KINDS, SOURCES, inventory, metrics, publish, recipe,
    refuse_existing, sha256, source_revision, unpack, windows,
)

HEAD = '409c2813e9478a6eb0b75e6d16ac883c2262baeb'
ARMS = ('frozen', 'control', 'recovered')


def classify(data, rows):
    labels = data['labels'][:, 0]
    indices = np.flatnonzero((labels >= 0) & (np.diff(data['offsets']) > 1))
    if [r[0] for r in rows] != indices.tolist():
        raise ValueError('missing or repeated menu')
    build = windows(data)
    counts = {}
    for i, flag, target, *scores in rows:
        lo, hi = data['offsets'][i:i+2]
        kinds = data['actions'][lo:hi, 1]
        if (flag is not bool(build[i]) or labels[i] != target or not 0 <= target < len(kinds)
                or len(scores) != 3 or min(kinds) < 0 or max(kinds) >= len(KINDS)):
            raise ValueError('menu mismatch')
        if not flag:
            continue
        city = KINDS.index('build_city') in kinds
        site = KINDS.index('build_settlement') in kinds
        menu = 'both' if city and site else 'city' if city else 'settlement'
        actual = KINDS[kinds[target]]
        for arm, (loss, top4, pick) in zip(ARMS, scores, strict=True):
            if (type(pick) is not int or not 0 <= pick < len(kinds) or type(top4) is not bool
                    or (not top4 and (pick == target or len(kinds) <= 4))
                    or not math.isfinite(loss) or loss < 0):
                raise ValueError('invalid prediction')
            key = (menu, actual, arm, KINDS[kinds[pick]])
            cell = counts.setdefault(key, [0, 0, 0, 0, 0.])
            cell[0] += 1
            cell[1] += int(pick == target)
            cell[2] += int(top4)
            cell[3] += int(pick != scores[0][2])
            cell[4] += loss
    return [[*key, *v] for key, v in sorted(counts.items())]


def summarize(games):
    """Paired game resampling keeps each game's decisions together across arms."""
    rng = np.random.default_rng(CFG['seed'])
    draw = rng.integers(len(games), size=(CFG['bootstrap'], len(games)))
    out = {}
    for kind in ('build_city', 'build_settlement'):
        # Per game, arm, then eligible, demonstrated, predicted, same kind, exact and top4.
        a = np.zeros((len(games), 3, 6))
        for i, rows in enumerate(games):
            for menu, teacher, arm, pick, n, exact, top4, _, _ in rows:
                if menu not in ('both', kind.removeprefix('build_')):
                    continue
                t, p = teacher == kind, pick == kind
                a[i, ARMS.index(arm)] += [n, n*t, n*p, n*t*p, exact*t, top4*t]
        total = a.sum(0)
        if not total[0, 1]:
            out[kind] = None
            continue
        samples = a[:, :, 4][draw].sum(1)
        denom = a[:, 0, 1][draw].sum(1)
        ci = None
        if denom.min() > 0:
            ci = np.quantile((samples[:, 2:] - samples[:, :2])/denom[:, None],
                             [.025, .975], axis=0).tolist()
        out[kind] = dict(eligible=int(total[0, 0]), demonstrated=int(total[0, 1]),
                         predicted=total[:, 2].tolist(), false_positives=(total[:, 2]-total[:, 3]).tolist(),
                         kind_recall=(total[:, 3]/total[:, 1]).tolist(),
                         exact=(total[:, 4]/total[:, 1]).tolist(),
                         top4=(total[:, 5]/total[:, 1]).tolist(), exact_delta_ci95=ci)
    return out


def run(pin, out):
    refuse_existing(out)
    start = time.monotonic()
    rev = source_revision()
    root = Path('runs/transfer1')
    path = root/'DONE.json'
    import hashlib
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("transfer digest mismatch")
    r = json.loads(raw)
    del raw

    def check():
        if (sha256(path) != pin or r['revision'] != dict(head=HEAD, dirty=False)
                or r['backend'] != BACKEND or BACKEND != 'cython' or rev['dirty']
                or source_revision() != rev or r['truncated_seeds'] or r['config'] != CFG
                or r['weights'] != [sha256(root/f'policy-{i}.pt') for i in range(2)]
                or r['parent']['checkpoint'] != sha256(Path('runs/six/epoch-2.pt'))
                or r['parent']['receipt'] != sha256(Path('runs/six/DONE.json'))):
            raise ValueError('different transfer or model')

    check()
    if any(r[k] != v for k, v in metrics(r['results']).items()):
        raise ValueError('transfer summary mismatch')
    games = {}
    with ExitStack() as stack:
        archives, hashes, roles = inventory(Path('runs/input'), recipe('continue'), stack)
        rng = random.Random(CFG['seed'])
        train = rng.sample([e for e in roles['train'] if e[0].startswith('t13-')], CFG['train'])
        if hashes != r['inputs'] or list(r['selections']) != [str(s) for _, s in train]:
            raise ValueError('changed inventory')
        for source in SOURCES:
            dev = rng.sample([e for e in roles['dev'] if e[0].startswith(source+'-')], CFG['dev'])
            panel = r['results'][source]
            if list(panel) != [str(s) for _, s in dev] or any(s % 20 != 19 for _, s in dev):
                raise ValueError('changed DEV panel')
            games[source] = {s: classify(unpack(archives[n].read(str(s))), panel[str(s)]) for n, s in dev}
    summary = {k: summarize(list(g.values())) for k, g in games.items()}
    summary['combined'] = summarize([g for k in SOURCES[:2] for g in games[k].values()])
    check()
    report = dict(revision=rev, transfer=pin, arms=ARMS, seed=CFG['seed'], bootstrap=CFG['bootstrap'],
                  columns='menu teacher arm pick count exact top4 changed_from_frozen total_nll'.split(),
                  games=games, summary=summary, elapsed_s=time.monotonic()-start, truncated_seeds=[])
    publish(out, lambda p: p.write_text(json.dumps(report, allow_nan=False)))
    print(summary['combined'], sha256(out))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('pin')
    parser.add_argument('out', type=Path)
    run(**vars(parser.parse_args()))
