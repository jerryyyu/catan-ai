"""Compare #398 on the reused #308 DEV panel. Exploratory only (issue comment 7671780835)."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import hashlib
import io
import json
import multiprocessing
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np
import torch

from scripts import joint_dense_order as order
from scripts.joint_panels import CFG, recipe

d = order.d
PLACEMENT_HEAD = '3549fdb9aa9fba7718e37130683c3ad8525032db'
HEAD = 'd330a59f0c0e7e57798eddcf572886773bd032ff'
# Independently permuted (row, seed) IDs from sealed Full500 lengths on Ultra.
MIXED = 'bd0ab69c549f3623bdc246530aa39c1d2177ef86d579a691a64d95a1c606b9fe'
NAMES = ('parent', *order.ARMS)
PLAN = dict(seed=172307, draws=4000, one_sided_alpha=.025, min_degradation=.002, max_excess=.001)


def read(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f'changed {path}')
    return raw


def validate(arm, receipt, embedded):
    expected = dict(arm=arm, weights=order.weights(arm), steps=order.STEPS, config=d.CONFIG,
                    window=order.WINDOW if arm == 'shuffle' else d.CONFIG['games_per_block'],
                    revision=dict(head=PLACEMENT_HEAD if arm == 'placement' else HEAD, dirty=False), parent=d.PARENT, backend='cython', device='mps',
                    threads=1, rows=order.STEPS*d.CONFIG['batch'], prefix_sha256=order.PREFIX,
                    order_sha256=MIXED if arm == 'shuffle' else order.PREFIX)
    if embedded != expected or any(receipt.get(k) != v for k, v in expected.items()):
        raise ValueError(f'invalid training receipt for {arm}')


def inputs(parent, runs, pins, arms):
    base = json.loads(read(parent/'DONE.json', d.PARENT))
    snapshots = {'parent': read(parent/'epoch-1.pt', base['epochs'][0]['sha256'])}
    for arm, pin in zip(arms, pins, strict=True):
        folder = runs/arm
        receipt = json.loads(read(folder/'DONE.json', pin))
        raw = read(folder/'snapshot.pt', receipt['checkpoint'])
        validate(arm, receipt, torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)['audit'])
        snapshots[arm] = raw
    return base, snapshots


@torch.inference_mode()
def score(root, entries, snapshots):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if d.BACKEND != 'cython':
        raise ValueError('Cython required')
    models = {}
    for name, raw in snapshots.items():
        model = d.JointModel(d.board_layout(), width=64)
        model.load_state_dict(torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)['state_dict'])
        models[name] = model.eval()
    totals = defaultdict(Counter)
    counts = Counter()
    games = {}
    lengths = []
    panel = defaultdict(list)
    with ExitStack() as stack:
        archives = {n: stack.enter_context(ZipFile(root/n/'games.zip')) for n in {n for n, _ in entries}}
        batches = d.stream(entries, archives, defaultdict(Counter), dev=True, boundaries=lengths)
        for i, batch in enumerate(batches):
            rows, ends = zip(*batch)
            x, y, idx = d.selected_batch(rows, 'cpu')
            for name, model in models.items():
                pred = d.forward(model, *x, idx)
                if i == 0:
                    full = model(*x)
                    for k in pred:
                        torch.testing.assert_close(pred[k], full[k], atol=2e-5, rtol=2e-5)
                stats = d.metrics(pred, y, x[2], torch.tensor(ends), panel=panel[name])
                for k, (loss, n) in stats.items():
                    totals[name][k] += float(loss)
                    if name == 'parent':
                        counts[k] += int(n)
    offsets = np.cumsum([0]+[size for _, size in lengths])
    for name, parts in panel.items():
        matrix = np.concatenate(parts)
        if len(matrix) != offsets[-1]:
            raise ValueError('misaligned rows')
        sums = np.add.reduceat(matrix, offsets[:-1], axis=0, dtype=np.float64)
        for (seed, _), values in zip(lengths, sums, strict=True):
            games.setdefault(seed, {})[name] = values.tolist()
    return counts, totals, games


def compare(games, *, placement=False):
    """Resample the same games for all challengers. Weight each end turn equally."""
    names = ('parent', 'control', 'placement') if placement else NAMES
    a = np.asarray([[row[n] for n in names] for row in games.values()])
    if (not np.isfinite(a).all() or (a < 0).any() or (a[:, :, 0] == 0).any()
            or not (a[:, :, 0] == a[:, :1, 0]).all()):
        raise ValueError('invalid paired scores')
    sizes = a[:, 0, 0]
    nll = a[:, :, 2]
    means = nll.sum(0)/sizes.sum()
    rng = np.random.default_rng(PLAN['seed'])
    draws = rng.multinomial(len(a), np.full(len(a), 1/len(a)), PLAN['draws'])
    diffs = (draws @ (nll[:, 1:2] - nll[:, 2:])) / (draws @ sizes)[:, None]
    bounds = np.quantile(diffs, PLAN['one_sided_alpha'], axis=0)
    reproduced = bool(means[1] - means[0] >= PLAN['min_degradation'])
    result = {}
    for i, arm in enumerate(names[2:]):
        excess = means[i+2] - means[0]
        result[arm] = dict(excess=excess, gain=means[1]-means[i+2], lower=bounds[i],
                           passed=bool(reproduced and excess <= PLAN['max_excess'] and bounds[i] > 0))
    return dict(reproduced=reproduced, nll=dict(zip(names, means, strict=True)), arms=result)


def run(ref, parent, runs, pins, out, workers, *, placement=False):
    start = time.monotonic()
    revision = d.source_revision()
    if revision['dirty'] or d.BACKEND != 'cython' or workers not in range(1, 9):
        raise ValueError('requires clean Cython and 1–8 workers')
    out.mkdir(exist_ok=False)
    arms = ('control', 'placement') if placement else order.ARMS
    base, snapshots = inputs(parent, runs, pins, arms)
    target = json.loads(read(ref/'eval1.json', CFG['end']))
    root = ref/'input'

    def verify():
        with ExitStack() as stack:
            _, hashes, roles = d.inventory(root, recipe('scale'), stack)
        entries = sorted((n, s) for n, s in roles['dev'] if n.startswith('greedy-'))
        if (len(entries) != 401 or hashes != target['inputs'] or d.source_revision() != revision
                or any(hashes[n] != base['inputs'][n] for n, _ in entries)
                or not set(entries) <= set(map(tuple, base['roles']['dev']))):
            raise ValueError('changed DEV panel')
        return entries

    entries = verify()
    counts, totals, games = Counter(), defaultdict(Counter), {}
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs = [pool.submit(score, root, entries[i::workers], snapshots) for i in range(workers)]
        for job in jobs:
            c, t, rows = job.result()
            counts.update(c)
            for name, metrics in t.items():
                totals[name].update(metrics)
            games.update(rows)
    if (verify() != entries or counts['end_nll'] != 25476 or set(games) != {s for _, s in entries}
            or any(row['parent'][0] != len(target['games'][str(s)]) for s, row in games.items())):
        raise ValueError('incomplete handoffs')
    result = compare(games, placement=placement)
    metrics = {n: {k: t[k]/v for k, v in counts.items()} for n, t in totals.items()}
    for n in snapshots:
        np.testing.assert_allclose(metrics[n]['end_nll'], result['nll'][n], atol=2e-6)
    np.testing.assert_allclose(result['nll']['parent'], 1.18042, atol=1e-5)
    data = dict(revision=revision, parent=d.PARENT, receipts=dict(zip(arms, pins, strict=True)),
                reference=CFG['end'], backend=d.BACKEND, workers=workers, threads=1, plan=PLAN,
                result=result, metrics=metrics, counts=counts, games=games, elapsed=time.monotonic()-start)
    d.publish(out/'DONE.json', lambda p: p.write_text(json.dumps(data, allow_nan=False)))


if __name__ == '__main__':
    args = sys.argv[1:]
    placement = args[:1] == ['--placement']
    ref, parent, runs, *pins, out, workers = args[1:] if placement else args
    run(Path(ref), Path(parent), Path(runs), pins, Path(out), int(workers), placement=placement)
