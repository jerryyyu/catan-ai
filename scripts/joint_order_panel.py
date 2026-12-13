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
RATE_HEAD = '7c2fc4ccaa4516a55f40283e2d204e470d1e6f81'
HANDOFF_HEAD = '50afa2343a3bf38b77fe3f82d6fe99fbf7426e60'
AUX_HEAD = 'a33fb3b8853b6041ae2adc589d042a0d7e3a34c3'
PLACEMENT_HEAD = '3549fdb9aa9fba7718e37130683c3ad8525032db'
HEAD = 'd330a59f0c0e7e57798eddcf572886773bd032ff'
# Independently permuted (row, seed) IDs from sealed Full500 lengths on Ultra.
MIXED = 'bd0ab69c549f3623bdc246530aa39c1d2177ef86d579a691a64d95a1c606b9fe'
NAMES = ('parent', *order.ARMS)
PLAN = dict(seed=172307, draws=4000, one_sided_alpha=.025, min_degradation=.002, max_excess=.001)


AUX_PLAN = dict(PLAN, declaration=7673108786, one_sided_alpha=.05/3, policy_limit=1.01, device='cpu')


HANDOFF_PLAN = dict(AUX_PLAN, declaration=7673439491, one_sided_alpha=.05)


RATE_PLAN = dict(AUX_PLAN, declaration=7675165713, one_sided_alpha=.05, references=['parent', 'aux_control'])


ORDER_RATE_HEAD = '0b807cd1c06c9d2bf733c3ae07a69ca1ab0d8c19'
ORDER_RATE_ARMS = ('aux_control', 'slow_encoder', *order.CPU_SHUFFLE)
ORDER_RATE_PLAN = dict(seed=172307, draws=4000, one_sided_alpha=.025, max_excess=.001,
                       declaration=order.ORDER_RATE, policy_limit=1.01, device='cpu',
                       references=['parent', 'aux_control'], metrics=['policy', 'route_placement', 'setup_road'])


UNIFORM_HEAD = 'b03f8cee4cd1577730abb8138f3acaf31958bd0b'
UNIFORM_PLAN = dict(RATE_PLAN, **order.MASS)


def design(auxiliary, handoff, rate, uniform=False):
    if uniform:
        return UNIFORM_PLAN
    if rate:
        return RATE_PLAN
    return HANDOFF_PLAN if handoff else AUX_PLAN if auxiliary else PLAN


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
    if arm in order.AUX:
        expected.update(device=AUX_PLAN['device'], revision=dict(head=AUX_HEAD, dirty=False),
                        declaration=AUX_PLAN['declaration'],
                        frozen=[k for k, v in expected['weights'].items() if not v])
    if arm == order.UNIFORM:
        expected.update(device='cpu', revision=dict(head=UNIFORM_HEAD, dirty=False), **order.MASS)
    if arm == 'slow_encoder':
        expected.update(device='cpu', revision=dict(head=RATE_HEAD, dirty=False), **order.RATE)
    if arm in order.CPU_SHUFFLE:
        if arm == 'slow_shuffle':
            expected.update(order.RATE)
        expected.update(device='cpu', revision=dict(head=ORDER_RATE_HEAD, dirty=False),
                        window=order.WINDOW, order_sha256=MIXED, declaration=order.ORDER_RATE)
    if arm == 'handoff':
        n, masked = embedded.get('handoffs'), embedded.get('masked_handoffs')
        if type(n) is not int or type(masked) is not int or not 0 < masked < n <= expected['rows']:
            raise ValueError('invalid handoff coverage')
        expected.update(device='cpu', revision=dict(head=HANDOFF_HEAD, dirty=False),
                        declaration=HANDOFF_PLAN['declaration'], value_scope='pre_end_turn',
                        handoffs=n, masked_handoffs=masked)
    if embedded != expected or any(receipt.get(k) != v for k, v in expected.items()):
        raise ValueError(f'invalid training receipt for {arm}')


def inputs(parent, runs, pins, arms):
    base = json.loads(read(parent/'DONE.json', d.PARENT))
    snapshots = {'parent': read(parent/'epoch-1.pt', base['epochs'][0]['sha256'])}
    if arms == order.AUX:
        parent_state = torch.load(io.BytesIO(snapshots['parent']), map_location='cpu', weights_only=True)['state_dict']
    for arm, pin in zip(arms, pins, strict=True):
        folder = runs/arm
        receipt = json.loads(read(folder/'DONE.json', pin))
        raw = read(folder/'snapshot.pt', receipt['checkpoint'])
        checkpoint = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
        validate(arm, receipt, checkpoint['audit'])
        if arms == order.AUX:
            for name in receipt['frozen']:
                for k, v in parent_state.items():
                    if k.startswith(name+'.') and not torch.equal(v, checkpoint['state_dict'][k]):
                        raise ValueError('disabled head changed')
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
                if 'slow_encoder' in snapshots:
                    stats['setup_road'] = road_loss(pred, y, x[0])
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


def road_loss(pred, y, graph):
    # The placement route only covers settlement picks. Roads use the ordinary policy.
    mask = graph[:, d.GLOBAL, d.SETUP[1]].bool() & (y['policy'] >= 0)
    loss = torch.nn.functional.cross_entropy(pred['policy'][mask], y['policy'][mask], reduction='sum')
    return loss, mask.sum()


def compare(games, *, placement=False, auxiliary=False, handoff=False, rate=False, uniform=False):
    """Resample the same games for all challengers. Weight each end turn equally."""
    names = ('parent', *panel_arms(placement, auxiliary, handoff, rate, uniform))
    plan = design(auxiliary, handoff, rate, uniform)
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
    bounds = np.quantile(diffs, plan['one_sided_alpha'], axis=0)
    reproduced = bool(means[1] - means[0] >= PLAN['min_degradation'])
    result = {}
    for i, arm in enumerate(names[2:]):
        excess = means[i+2] - means[0]
        result[arm] = dict(excess=excess, gain=means[1]-means[i+2], lower=bounds[i],
                           passed=bool(reproduced and excess <= PLAN['max_excess'] and bounds[i] > 0))
    return dict(reproduced=reproduced, nll=dict(zip(names, means, strict=True)), arms=result)


def panel_arms(placement, auxiliary, handoff=False, rate=False, uniform=False):
    if uniform:
        if placement or auxiliary or handoff or rate:
            raise ValueError('choose one panel')
        return ('aux_control', order.UNIFORM)
    if rate:
        if placement or auxiliary or handoff:
            raise ValueError('choose one panel')
        return ('aux_control', 'slow_encoder')
    if handoff:
        if placement or auxiliary:
            raise ValueError('choose one panel')
        return ('aux_control', 'handoff')
    if auxiliary:
        if placement:
            raise ValueError('choose one panel')
        return order.AUX
    return ('control', 'placement') if placement else order.ARMS


def policy_check(result, metrics):
    for arm, verdict in result['arms'].items():
        verdict['policy_ok'] = all(metrics[arm][k] <= AUX_PLAN['policy_limit'] * metrics['aux_control'][k]
                                   for k in ('policy', 'route_placement'))
        if arm in ('slow_encoder', order.UNIFORM):
            verdict['parent_ok'] = all(metrics[arm][k] <= RATE_PLAN['policy_limit'] * metrics['parent'][k]
                                       for k in ('policy', 'route_placement'))
            verdict['passed'] = verdict['passed'] and verdict['parent_ok']
        verdict['passed'] = verdict['passed'] and verdict['policy_ok']


def order_rate_comparison(games, metrics):
    """Positive gains lower loss. Interaction is the extra gain from slowing a shuffled encoder."""
    plan = ORDER_RATE_PLAN
    names = ('parent', *ORDER_RATE_ARMS)
    if not games:
        raise ValueError('empty comparison')
    a = np.asarray([[row[n] for n in names] for row in games.values()])
    if (not np.isfinite(a).all() or (a < 0).any() or (a[:, :, 0] == 0).any()
            or not (a[:, :, 0] == a[:, :1, 0]).all()):
        raise ValueError('invalid paired scores')
    sizes = a[:, 0, 0]
    nll = a[:, :, 2]
    means = nll.sum(0)/sizes.sum()
    rng = np.random.default_rng(plan['seed'])
    draws = rng.multinomial(len(a), np.full(len(a), 1/len(a)), plan['draws'])
    bootstrap = (draws @ nll)/(draws @ sizes)[:, None]
    contrasts = {}
    for label, weights in {
        'rate_only': [0, 1, -1, 0, 0],
        'shuffle_only': [0, 1, 0, -1, 0],
        'combined': [0, 1, 0, 0, -1],
        'vs_slow_encoder': [0, 0, 1, 0, -1],
        'vs_cpu_shuffle': [0, 0, 0, 1, -1],
        'interaction': [0, -1, 1, 1, -1],
    }.items():
        bounds = np.quantile(bootstrap @ weights, [plan['one_sided_alpha'], .975])
        contrasts[label] = dict(gain=float(means @ weights), lower=float(bounds[0]), upper=float(bounds[1]))
    guards = {}
    for ref in plan['references']:
        guards[ref] = {}
        for k in plan['metrics']:
            score, baseline = metrics['slow_shuffle'][k], metrics[ref][k]
            if not (np.isfinite([score, baseline]).all() and min(score, baseline) >= 0):
                raise ValueError('invalid retention loss')
            guards[ref][k] = bool(score <= plan['policy_limit'] * baseline)
    passed = (all(contrasts[k]['lower'] > 0 for k in ('vs_slow_encoder', 'vs_cpu_shuffle'))
              and means[-1]-means[0] <= plan['max_excess']
              and all(all(g.values()) for g in guards.values()))
    return dict(nll=dict(zip(names, means, strict=True)), contrasts=contrasts, guards=guards, passed=bool(passed))


def run(ref, parent, runs, pins, out, workers, *, placement=False, auxiliary=False, handoff=False,
        rate=False, order_rate=False, uniform=False):
    start = time.monotonic()
    revision = d.source_revision()
    if revision['dirty'] or d.BACKEND != 'cython' or workers not in range(1, 9):
        raise ValueError('requires clean Cython and 1–8 workers')
    if order_rate and (placement or auxiliary or handoff or rate or uniform):
        raise ValueError('choose one panel')
    arms = ORDER_RATE_ARMS if order_rate else panel_arms(placement, auxiliary, handoff, rate, uniform)
    if len(pins) != len(arms):
        raise ValueError('wrong number of pins')
    out.mkdir(exist_ok=False)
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
    metrics = {n: {k: t[k]/v for k, v in counts.items()} for n, t in totals.items()}
    if order_rate:
        result = order_rate_comparison(games, metrics)
    else:
        result = compare(games, placement=placement, auxiliary=auxiliary, handoff=handoff, rate=rate, uniform=uniform)
    if (rate or order_rate or uniform) and (counts['setup_road'], counts['route_placement'], counts['policy']) != (3208, 3208, 116322):
        raise ValueError('unexpected action coverage')
    if auxiliary or handoff or rate or uniform:
        policy_check(result, metrics)
    for n in snapshots:
        np.testing.assert_allclose(metrics[n]['end_nll'], result['nll'][n], atol=2e-6)
    np.testing.assert_allclose(result['nll']['parent'], 1.18042, atol=1e-5)
    data = dict(revision=revision, parent=d.PARENT, receipts=dict(zip(arms, pins, strict=True)),
                reference=CFG['end'], backend=d.BACKEND, workers=workers, threads=1,
                plan=ORDER_RATE_PLAN if order_rate else design(auxiliary, handoff, rate, uniform),
                result=result, metrics=metrics, counts=counts, games=games, elapsed=time.monotonic()-start)
    d.publish(out/'DONE.json', lambda p: p.write_text(json.dumps(data, allow_nan=False)))


if __name__ == '__main__':
    args = sys.argv[1:]
    placement = args[:1] == ['--placement']
    auxiliary = args[:1] == ['--aux']
    handoff = args[:1] == ['--handoff']
    rate = args[:1] == ['--rate']
    uniform = args[:1] == ['--uniform']
    order_rate = args[:1] == ['--order-rate']
    ref, parent, runs, *pins, out, workers = args[1:] if placement or auxiliary or handoff or rate or order_rate or uniform else args
    run(Path(ref), Path(parent), Path(runs), pins, Path(out), int(workers), placement=placement, auxiliary=auxiliary,
        handoff=handoff, rate=rate, order_rate=order_rate, uniform=uniform)
