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
INPUT_HEAD = '2d66ed925826f3d6b24908cf2495f41b1b33ebec'
RATE_HEAD = '7c2fc4ccaa4516a55f40283e2d204e470d1e6f81'
HANDOFF_HEAD = '50afa2343a3bf38b77fe3f82d6fe99fbf7426e60'
AUX_HEAD = 'a33fb3b8853b6041ae2adc589d042a0d7e3a34c3'
PLACEMENT_HEAD = '3549fdb9aa9fba7718e37130683c3ad8525032db'
HEAD = 'd330a59f0c0e7e57798eddcf572886773bd032ff'
# Independently permuted (row, seed) IDs from sealed Full500 lengths on Ultra.
MIXED = order.MIXED
NAMES = ('parent', *order.ARMS)
PLAN = dict(seed=172307, draws=4000, one_sided_alpha=.025, min_degradation=.002, max_excess=.001)


AUX_PLAN = dict(PLAN, declaration=7673108786, one_sided_alpha=.05/3, policy_limit=1.01, device='cpu')


HANDOFF_PLAN = dict(AUX_PLAN, declaration=7673439491, one_sided_alpha=.05)


RATE_PLAN = dict(AUX_PLAN, declaration=7675165713, one_sided_alpha=.05, references=['parent', 'aux_control'])


INPUT_PLAN = dict(RATE_PLAN, declaration=order.INPUT_RATE['declaration'])


# Policy-only continuation. Point-estimate bar, fixed before scoring; the bootstrap bound is reported only.
POLICY_PLAN = dict(PLAN, device='mps', challenger=order.POLICY_ONLY, references=['parent', 'control', 'shuffle'],
                   route='route_policy', route_reference='shuffle', settlement='route_placement',
                   settlement_reference='parent', settlement_limit=1.01)
# Per-row policy columns, each as (mask, loss, top-1 hit). setup_road uses the ordinary policy route.
POLICY_KEYS = ('policy', 'route_policy', 'route_placement', 'route_proposal', 'route_response',
               'route_confirmation', 'setup_road')


def design(auxiliary, handoff, rate, input_rate=False, policy=False):
    if policy:
        return POLICY_PLAN
    if input_rate:
        return INPUT_PLAN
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
                    window=order.WINDOW if arm in order.SHUFFLED else d.CONFIG['games_per_block'],
                    revision=dict(head=PLACEMENT_HEAD if arm == 'placement' else HEAD, dirty=False), parent=d.PARENT, backend='cython', device='mps',
                    threads=1, rows=order.STEPS*d.CONFIG['batch'], prefix_sha256=order.PREFIX,
                    order_sha256=MIXED if arm in order.SHUFFLED else order.PREFIX)
    if arm in order.AUX:
        expected.update(device=AUX_PLAN['device'], revision=dict(head=AUX_HEAD, dirty=False),
                        declaration=AUX_PLAN['declaration'],
                        frozen=[k for k, v in expected['weights'].items() if not v])
    if arm == order.POLICY_ONLY:
        # Trained and scored at the same clean commit.
        expected.update(revision=dict(head=d.source_revision()['head'], dirty=False), frozen=list(order.FROZEN))
    if arm == 'slow_input':
        expected.update(device='cpu', revision=dict(head=INPUT_HEAD, dirty=False), **order.INPUT_RATE)
    if arm == 'slow_encoder':
        expected.update(device='cpu', revision=dict(head=RATE_HEAD, dirty=False), **order.RATE)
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
    frozen = arms == order.AUX or order.POLICY_ONLY in arms
    if frozen:
        parent_state = torch.load(io.BytesIO(snapshots['parent']), map_location='cpu', weights_only=True)['state_dict']
    for arm, pin in zip(arms, pins, strict=True):
        folder = runs/arm
        receipt = json.loads(read(folder/'DONE.json', pin))
        raw = read(folder/'snapshot.pt', receipt['checkpoint'])
        checkpoint = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
        validate(arm, receipt, checkpoint['audit'])
        if frozen and 'frozen' in receipt:
            for name in receipt['frozen']:
                for k, v in parent_state.items():
                    if k.startswith(name+'.') and not torch.equal(v, checkpoint['state_dict'][k]):
                        raise ValueError('disabled head changed')
        snapshots[arm] = raw
    return base, snapshots


@torch.inference_mode()
def score(root, entries, snapshots, policy=False):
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
    choices = defaultdict(list)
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
                if 'slow_encoder' in snapshots or 'slow_input' in snapshots or policy:
                    stats['setup_road'] = road_loss(pred, y, x[0])
                if policy:
                    choices[name].append(policy_rows(pred, y, x))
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
    choice = {}
    for name, parts in choices.items():
        matrix = np.concatenate(parts)
        if len(matrix) != offsets[-1]:
            raise ValueError('misaligned policy rows')
        sums = np.add.reduceat(matrix, offsets[:-1], axis=0, dtype=np.float64)
        for (seed, _), values in zip(lengths, sums, strict=True):
            choice.setdefault(seed, {})[name] = values.tolist()
    return (counts, totals, games, choice) if policy else (counts, totals, games)


def policy_rows(pred, y, x):
    """Per row and POLICY_KEYS entry: mask, cross-entropy and top-1 hit (ties count as misses)."""
    p = y['policy']
    valid = p >= 0
    target = p.clamp_min(0)
    logits = pred['policy']
    losses = torch.nn.functional.cross_entropy(logits, target, reduction='none')
    best = logits.max(-1).values
    chosen = logits.gather(1, target[:, None]).squeeze(1)
    hit = (chosen == best) & ((logits == best[:, None]).sum(-1) == 1)
    route = x[2][torch.arange(len(p)), target, 5]
    setup = x[0][:, d.GLOBAL, d.SETUP[1]].bool()
    masks = [valid, *(valid & (route == i) for i in range(len(d.HEADS))), valid & setup]
    if len(masks) != len(POLICY_KEYS):
        raise ValueError('unexpected policy routes')
    columns = []
    for mask in masks:
        m = mask.double()
        columns += [m, losses.double()*m, hit.double()*m]
    return torch.stack(columns, 1).numpy()


def policy_compare(choice, names):
    """Pool rows within each game, resample games, and apply POLICY_PLAN's fixed bar."""
    a = np.asarray([[row[n] for n in names] for row in choice.values()])
    if not np.isfinite(a).all() or (a < 0).any() or not (a[:, :, 0::3] == a[:, :1, 0::3]).all():
        raise ValueError('invalid paired policy scores')
    totals = a.sum(0)
    metrics = {n: {k: dict(ce=totals[j, 3*i+1]/totals[j, 3*i], top1=totals[j, 3*i+2]/totals[j, 3*i],
                           n=int(totals[j, 3*i]))
                   for i, k in enumerate(POLICY_KEYS)} for j, n in enumerate(names)}
    challenger = names.index(POLICY_PLAN['challenger'])
    route = POLICY_KEYS.index(POLICY_PLAN['route'])
    ref = names.index(POLICY_PLAN['route_reference'])
    rng = np.random.default_rng(PLAN['seed'])
    draws = rng.multinomial(len(a), np.full(len(a), 1/len(a)), PLAN['draws'])
    loss, size = a[:, :, 3*route+1], a[:, 0, 3*route]
    gain = draws @ (loss[:, ref] - loss[:, challenger]) / (draws @ size)
    m = metrics[POLICY_PLAN['challenger']]
    route_ok = bool(m[POLICY_PLAN['route']]['ce'] <= metrics[POLICY_PLAN['route_reference']][POLICY_PLAN['route']]['ce'])
    ratio = m[POLICY_PLAN['settlement']]['ce'] / metrics[POLICY_PLAN['settlement_reference']][POLICY_PLAN['settlement']]['ce']
    settlement_ok = bool(ratio <= POLICY_PLAN['settlement_limit'])
    return dict(metrics=metrics, route_gain=float(gain.mean()), route_gain_lower=float(np.quantile(gain, PLAN['one_sided_alpha'])),
                settlement_ratio=float(ratio), route_ok=route_ok, settlement_ok=settlement_ok,
                passed=route_ok and settlement_ok, games=len(a))



def road_loss(pred, y, graph):
    # The placement route only covers settlement picks. Roads use the ordinary policy.
    mask = graph[:, d.GLOBAL, d.SETUP[1]].bool() & (y['policy'] >= 0)
    loss = torch.nn.functional.cross_entropy(pred['policy'][mask], y['policy'][mask], reduction='sum')
    return loss, mask.sum()


def compare(games, *, placement=False, auxiliary=False, handoff=False, rate=False, input_rate=False, policy=False):
    """Resample the same games for all challengers. Weight each end turn equally."""
    names = ('parent', *panel_arms(placement, auxiliary, handoff, rate, input_rate, policy))
    plan = design(auxiliary, handoff, rate, input_rate, policy)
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


def panel_arms(placement, auxiliary, handoff=False, rate=False, input_rate=False, policy=False):
    if policy:
        if placement or auxiliary or handoff or rate or input_rate:
            raise ValueError('choose one panel')
        return ('control', 'shuffle', order.POLICY_ONLY)
    if rate or input_rate:
        if placement or auxiliary or handoff or (rate and input_rate):
            raise ValueError('choose one panel')
        return ('aux_control', 'slow_input' if input_rate else 'slow_encoder')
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
        if arm in ('slow_encoder', 'slow_input'):
            verdict['parent_ok'] = all(metrics[arm][k] <= RATE_PLAN['policy_limit'] * metrics['parent'][k]
                                       for k in ('policy', 'route_placement'))
            verdict['passed'] = verdict['passed'] and verdict['parent_ok']
        verdict['passed'] = verdict['passed'] and verdict['policy_ok']


def run(ref, parent, runs, pins, out, workers, *, placement=False, auxiliary=False, handoff=False, rate=False, input_rate=False,
        policy=False):
    start = time.monotonic()
    revision = d.source_revision()
    if revision['dirty'] or d.BACKEND != 'cython' or workers not in range(1, 9):
        raise ValueError('requires clean Cython and 1–8 workers')
    arms = panel_arms(placement, auxiliary, handoff, rate, input_rate, policy)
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
    counts, totals, games, choice = Counter(), defaultdict(Counter), {}, {}
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs = [pool.submit(score, root, entries[i::workers], snapshots, policy) for i in range(workers)]
        for job in jobs:
            c, t, rows, *extra = job.result()
            counts.update(c)
            for name, metrics in t.items():
                totals[name].update(metrics)
            games.update(rows)
            for part in extra:
                choice.update(part)
    if (verify() != entries or counts['end_nll'] != 25476 or set(games) != {s for _, s in entries}
            or any(row['parent'][0] != len(target['games'][str(s)]) for s, row in games.items())):
        raise ValueError('incomplete handoffs')
    result = compare(games, placement=placement, auxiliary=auxiliary, handoff=handoff, rate=rate, input_rate=input_rate,
                     policy=policy)
    metrics = {n: {k: t[k]/v for k, v in counts.items()} for n, t in totals.items()}
    if policy:
        if set(choice) != set(games):
            raise ValueError('incomplete policy rows')
        # Value numbers stay informational: the frozen value head reads a changed encoder.
        result['policy'] = policy_compare(choice, ('parent', *arms))
        for n in snapshots:
            for k in ('policy', 'route_policy', 'route_placement', 'setup_road'):
                np.testing.assert_allclose(result['policy']['metrics'][n][k]['ce'], metrics[n][k], rtol=1e-5)
    if (rate or input_rate or policy) and (counts['setup_road'], counts['route_placement'], counts['policy']) != (3208, 3208, 116322):
        raise ValueError('unexpected action coverage')
    if auxiliary or handoff or rate or input_rate:
        policy_check(result, metrics)
    for n in snapshots:
        np.testing.assert_allclose(metrics[n]['end_nll'], result['nll'][n], atol=2e-6)
    np.testing.assert_allclose(result['nll']['parent'], 1.18042, atol=1e-5)
    data = dict(revision=revision, parent=d.PARENT, receipts=dict(zip(arms, pins, strict=True)),
                reference=CFG['end'], backend=d.BACKEND, workers=workers, threads=1,
                plan=design(auxiliary, handoff, rate, input_rate, policy),
                result=result, metrics=metrics, counts=counts, games=games, elapsed=time.monotonic()-start)
    d.publish(out/'DONE.json', lambda p: p.write_text(json.dumps(data, allow_nan=False)))


if __name__ == '__main__':
    args = sys.argv[1:]
    placement = args[:1] == ['--placement']
    auxiliary = args[:1] == ['--aux']
    handoff = args[:1] == ['--handoff']
    input_rate = args[:1] == ['--input-rate']
    rate = args[:1] == ['--rate']
    policy = args[:1] == ['--policy-only']
    flagged = placement or auxiliary or handoff or rate or input_rate or policy
    ref, parent, runs, *pins, out, workers = args[1:] if flagged else args
    run(Path(ref), Path(parent), Path(runs), pins, Path(out), int(workers), placement=placement, auxiliary=auxiliary,
        handoff=handoff, rate=rate, input_rate=input_rate, policy=policy)
