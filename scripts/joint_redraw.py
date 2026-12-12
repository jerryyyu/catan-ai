"""Measure two-pass policy exposure on the frozen six-source TRAIN inventory."""
from collections import Counter, defaultdict
from contextlib import ExitStack
import io
import json
from pathlib import Path
import random
import sys
import time

import numpy as np

from catan_ai.engine import BACKEND
from scripts.artifact_guard import publish, sha256
from scripts.joint_fit import inventory, select
from scripts.joint_panels import recipe
from tools.openhex.arena import source_revision

PIN = 'edf28e8047cb8bf0c59861a1b3723bcb099fa25b1db69c415b608e51d8713ac6'
PLAN = dict(seed=172264, previous=172256, games_per_source=256, bootstrap=2000,
            min_extra_per_game=1, scenario='Two simulated passes on snapshot4, TRAIN only')


def keys(data):
    labels = data['labels']
    valid = np.flatnonzero(labels[:, 0] >= 0)
    acts = data['actions'][data['offsets'][valid] + labels[valid, 0]]
    return {int(i): (int(a[5]), int(a[1])) for i, a in zip(valid, acts, strict=True)
            if labels[i, 2] < 0}


def redraw(groups, previous, current, uniform, rng):
    """Replace only repeats with unseen rows of the same route and action kind."""
    picked = set(current)
    repeats = sorted((picked & previous & groups.keys()) - set(uniform))
    if repeats:
        pools = defaultdict(list)
        for i, key in groups.items():
            if i not in picked and i not in previous:
                pools[key].append(i)
        for i in repeats:
            pool = pools[groups[i]]
            if pool:
                j = rng.randrange(len(pool))
                picked.remove(i)
                picked.add(pool[j])
                pool[j] = pool[-1]
                pool.pop()
    return sorted(picked)


def draws(train, sizes, panel, cfg):
    # Replay shuffle and uniform draws for every game. Route RNG is per-game.
    rng = random.Random(cfg['seed'] + 1)
    entries = list(train)
    rng.shuffle(entries)
    for _, seed in entries:
        size = sizes[seed]
        state = rng.getstate() if seed in panel else None
        uniform = rng.sample(range(size), min(size, cfg['uniform_value_rows']))
        if state is not None:
            data = panel[seed]
            if len(data['labels']) != size:
                raise ValueError('row count mismatch')
            replay = random.Random(0)
            replay.setstate(state)
            cycle = (random.Random(f"{cfg['seed']}/{seed}"), 1)
            picks = select(data, cfg, replay, cycle)
            if replay.getstate() != rng.getstate() or not set(uniform) <= set(picks):
                raise ValueError('sampler drift')
            yield seed, (set(picks), uniform)


def compare(data, previous, current, uniform, seed):
    groups = keys(data)
    changed = set(redraw(groups, previous, current, uniform, random.Random(seed)))
    if (len(changed) != len(current) or not set(uniform) <= changed
            or (current ^ changed) - groups.keys()
            or Counter(groups.get(i) for i in current) != Counter(groups.get(i) for i in changed)):
        raise ValueError('changed row budget or label mix')
    def fresh(picks):
        return sum(data['labels'][i, 0] >= 0 for i in picks - previous)
    return dict(rows=len(current), baseline=int(fresh(current)), redraw=int(fresh(changed)),
                swaps=sorted(current - changed), replacements=sorted(changed - current))


def summary(results):
    rng = np.random.default_rng(PLAN['seed'])
    panels = {}
    means = []
    for source in sorted(results):
        rows = list(results[source].values())
        diff = np.array([r['redraw'] - r['baseline'] for r in rows])
        if len(rows) != PLAN['games_per_source'] or diff.min() < 0:
            raise ValueError('incomplete or regressed panel')
        means.append(rng.choice(diff, (PLAN['bootstrap'], len(rows))).mean(1))
        panels[source] = {k: sum(r[k] for r in rows) for k in ('rows', 'baseline', 'redraw')}
    ci = np.quantile(np.mean(means, axis=0), [.025, .975]).tolist()
    return dict(totals=panels, extra_per_game_ci95=ci, passed=ci[0] >= PLAN['min_extra_per_game'])


def run(root, out):
    start = time.monotonic()
    rev = source_revision()
    path = root/'inventory.json'
    if BACKEND != 'cython' or rev['dirty'] or sha256(path) != PIN or out.exists():
        raise ValueError('require pinned input, clean Cython and new output')
    cfg = dict(recipe('continue'), **json.loads(path.read_bytes()), seed=PLAN['seed'])
    results = defaultdict(dict)
    with ExitStack() as stack:
        archives, hashes, roles = inventory(root, cfg, stack)
        sizes = {g['seed']: g['rows'] for n in hashes
                 for g in json.loads((root/n/'DONE.json').read_bytes())['outcomes']}
        rng = random.Random(PLAN['seed'])
        panel = {}
        sources = {}
        for source in ('greedy', 'milestone', 't10', 't13', 't14', 'public'):
            pool = [e for e in roles['train'] if e[0].startswith(source+'-')]
            for name, seed in rng.sample(pool, PLAN['games_per_source']):
                with np.load(io.BytesIO(archives[name].read(str(seed))), allow_pickle=False) as z:
                    panel[seed] = {k: z[k] for k in ('labels', 'actions', 'offsets')}
                sources[seed] = source
        prior = dict(draws(roles['train'], sizes, panel, dict(cfg, seed=PLAN['previous'])))
        for seed, (current, uniform) in draws(roles['train'], sizes, panel, cfg):
            results[sources[seed]][seed] = compare(panel[seed], prior[seed][0], current, uniform,
                                                   f"redraw/{PLAN['seed']}/{seed}")
        if sha256(path) != PIN or source_revision() != rev or any(
                sha256(root/n/'DONE.json') != h for n, h in hashes.items()):
            raise ValueError('inputs changed')
    report = dict(plan=PLAN, revision=rev, config=cfg, inventory=PIN, backend=BACKEND,
                  games=results, elapsed_s=time.monotonic()-start, **summary(results))
    publish(out, lambda p: p.write_text(json.dumps(report, allow_nan=False)))
    print(sha256(out), summary(results))


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]))
