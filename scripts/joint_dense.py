"""One uncapped continuation from full500. No held-out test access or serving changes."""
from collections import Counter, defaultdict
from contextlib import ExitStack
import io
import json
from pathlib import Path
import random
import resource
import argparse
import hashlib
import time

import numpy as np
import torch
from torch.nn import functional as F

from scripts.joint_fit import (BACKEND, GLOBAL, HEADS, JointModel, board_layout, inventory,
                               joint_losses, publish, sha256, source_revision, tensors, unpack)
from scripts.joint_query import forward, query_indices
from scripts.joint_scale_value import PARENT, PHASES, turn_rows

CONFIG = dict(seed=172307, games_per_block=64, batch=128, lr=2e-5, clip=1.,
              attention='selected global queries for training, dense DEV', optimizer='constant AdamW, all parameters',
              weight_decay=.01, bootstrap=4000, weights=dict(policy=1., value=1., placement_value=.5, belief=.2),
              min_brier_gain=.005, max_regression=.01)
EXPECTED = (946368, 368133318, 239929085)
SETUP = [PHASES.index(k) for k in ('setup_settlement', 'setup_road')]


def normalize(graph):
    # Private decoded buffer only. Preserve setup progress, never rewrite a shard.
    root = graph[:, GLOBAL]
    root[~root[:, SETUP].any(1), 11] = 0.


def positions(data, stats, dev, *, canonical=True):
    y = data['labels']
    ends = np.zeros(len(y), dtype=bool)
    if dev:
        ends[turn_rows(data)] = True
    if canonical:
        normalize(data['graph'])
    p, v, placement = y.T
    stats.update(games=1, rows=len(y), policy=int((p >= 0).sum()), value=int((v >= 0).sum()),
                 placement_value=int((placement >= 0).sum()), belief_cards=int(data['belief'].sum()))
    offsets = data['offsets']
    for i in range(len(y)):
        # A masked policy has no CE term. Retain its value, placement and belief targets.
        lo = offsets[i]
        hi = offsets[i+1] if p[i] >= 0 else lo
        yield (data['graph'][i], data['history'][i], data['actions'][lo:hi], y[i], data['belief'][i]), ends[i]


def stream(entries, archives, stats, *, dev=False, canonical=True, boundaries=None):
    rng = random.Random(CONFIG['seed'])
    entries = list(entries)
    if not dev:
        rng.shuffle(entries)
    width = CONFIG['games_per_block']
    batch = CONFIG['batch']
    pending = []
    for start in range(0, len(entries), width):
        block = []
        for name, seed in entries[start:start+width]:
            data = unpack(archives[name].read(str(seed)))
            if boundaries is not None:
                boundaries.append((seed, len(data['labels'])))
            block.extend(positions(data, stats[name.split('-')[0]], dev, canonical=canonical))
        if not dev:
            rng.shuffle(block)
        pending.extend(block)
        stop = len(pending) // batch * batch
        for j in range(0, stop, batch):
            yield pending[j:j+batch]
        # Copy the tail so it cannot retain an entire previous block of games.
        pending = [(tuple(a.copy() for a in row), end) for row, end in pending[stop:]]
    if pending:
        yield pending


def metrics(out, y, actions, ends, *, panel=None):
    p = y['policy']
    losses = F.cross_entropy(out['policy'], p, reduction='none')
    route = actions[torch.arange(len(p), device=p.device), p.clamp_min(0), 5]
    valid = p >= 0
    values = {}

    def add(name, loss, mask):
        values[name] = ((loss * mask).sum(), mask.sum())

    add('policy', losses, valid)
    for i, name in enumerate(HEADS):
        add('route_'+name, losses, valid & (route == i))
    for name in ('value', 'placement_value'):
        loss = F.cross_entropy(out[name], y[name], reduction='none')
        add(name, loss, y[name] >= 0)
        if name == 'value':
            add('end_nll', loss, ends)
            brier = (out[name].softmax(-1)[:, 0] - (y[name] == 0).float()).square()
            add('end_brier', brier, ends)
            if panel is not None:
                panel.append(torch.stack([ends.float(), brier*ends, loss*ends], 1).cpu().numpy())
    counts = y['belief']
    values['belief'] = (-(counts * out['belief'].log_softmax(-1)).sum(), counts.sum())
    return values


@torch.no_grad()
def evaluate(model, entries, archives, device, *, games=None, canonical=True):
    model.eval()
    groups = defaultdict(list)
    for name, seed in entries:
        groups[name.split('-')[0]].append((name, seed))
    result = {}
    overall = Counter()
    sizes = Counter()
    for source, group in sorted(groups.items()):
        sums = Counter()
        counts = Counter()
        lengths = []
        panel = [] if games is not None else None
        for batch in stream(group, archives, defaultdict(Counter), dev=True, canonical=canonical, boundaries=lengths):
            rows, ends = zip(*batch)
            x, y = tensors(rows, device)
            stats = metrics(model(*x), y, x[2], torch.as_tensor(np.asarray(ends), device=device), panel=panel)
            for k, (loss, n) in zip(stats, torch.stack([torch.stack(pair) for pair in stats.values()]).tolist(), strict=True):
                sums[k] += loss
                counts[k] += int(n)
        if panel is not None:
            seeds, sizes_by_game = zip(*lengths, strict=True)
            matrix = np.concatenate(panel)
            if len(matrix) != sum(sizes_by_game):
                raise ValueError('missing DEV rows')
            totals = np.add.reduceat(matrix, np.cumsum([0, *sizes_by_game[:-1]]), axis=0, dtype=np.float64)
            for seed, row in zip(seeds, totals.tolist(), strict=True):
                if seed in games or row[0] <= 0:
                    raise ValueError('duplicate or empty DEV game')
                games[seed] = row
        result[source] = {k: [sums[k]/n, n] for k, n in counts.items() if n}
        overall.update(sums)
        sizes.update(counts)
        print('DEV', source, result[source], flush=True)
    result['all'] = {k: [overall[k]/n, n] for k, n in sizes.items() if n}
    return result


def paired(before, after):
    """Sum losses per game, then resample whole games while weighting turns equally."""
    if not before or before.keys() != after.keys() or any(before[k][0] != after[k][0] for k in before):
        raise ValueError('unmatched turn counts')
    games = {k: [*row, *after[k][1:]] for k, row in before.items()}
    matrix = np.asarray(list(games.values()), dtype=np.float64)
    gains = []
    rng = np.random.default_rng(CONFIG['seed'])
    for start in range(0, CONFIG['bootstrap'], 32):
        idx = rng.integers(len(matrix), size=(min(32, CONFIG['bootstrap']-start), len(matrix)))
        batch = matrix[idx].sum(1)
        # Match compare() on each draw. Paired turn counts cancel in the ratio.
        if np.any(batch[:, 1] <= 0):
            raise ValueError('undefined relative Brier gain')
        gains.extend(1 - batch[:, 3]/batch[:, 1])
    return games, np.quantile(gains, [.025, .975]).tolist()


def selected_batch(rows, device):
    x, y = tensors(rows, 'cpu')
    idx = query_indices(x[2], x[3])
    return [a.to(device) for a in x], {k: v.to(device) for k, v in y.items()}, idx.to(device)


def train_loss(model, x, y, idx):
    logits = model(*x) if idx is None else forward(model, *x, idx)
    losses = joint_losses(logits, y)
    return sum(CONFIG['weights'][k]*v for k, v in losses.items())


def parity(model, x, y, idx):
    samples = []
    for queries in (None, idx):
        model.zero_grad(set_to_none=True)
        loss = train_loss(model, x, y, queries)
        loss.backward()
        samples.append((loss.detach().cpu(), [p.grad.detach().cpu().clone() if p.grad is not None else None
                                              for p in model.parameters()]))
    model.zero_grad(set_to_none=True)
    torch.testing.assert_close(samples[0][0], samples[1][0], atol=2e-5, rtol=2e-5)
    for a, b in zip(samples[0][1], samples[1][1], strict=True):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)


def compare(before, after):
    def sizes(panel):
        return {s: {k: n for k, (_, n) in results.items()} for s, results in panel.items()}
    if sizes(before) != sizes(after):
        raise ValueError('unmatched DEV labels')
    gain = {k: 1-after['all'][k][0]/v for k, (v, _) in before['all'].items() if v > 0}
    floors = dict(end_brier=CONFIG['min_brier_gain'], end_nll=0.,
                  **{k: -CONFIG['max_regression'] for k in ('policy', 'route_placement', 'placement_value', 'belief')})
    failed = [k for k, floor in floors.items() if gain[k] < floor]
    return dict(gains=gain, failed=failed, passed=not failed)


BENCHMARK = '4a11ca1f9fb6441eb80640bfee86532fbc690ec4'


def qualify(path, pin, done):
    """Require independent #341 timing evidence from a frozen TRAIN sample."""
    from scripts.joint_compact_policy import compare_speed

    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError('changed compact benchmark')
    data = json.loads(raw)
    entries = random.Random(CONFIG['seed']).sample(done['roles']['train'], 128)
    if (data['source'] != dict(head=BENCHMARK, dirty=False) or data['parent'] != PARENT
            or data['checkpoint'] != done['epochs'][0]['sha256'] or data['config'] != CONFIG
            or data['entries'] != entries or data['device'] != 'mps' or data['backend'] != 'cython'
            or data['torch'] != torch.__version__
            or data['timing'] != 'seconds per eight updates, selected and compact, cached rows'):
        raise ValueError('wrong compact benchmark identity')
    peaks = np.asarray(data['parity'])
    if (peaks.shape != (200, 2) or peaks.dtype.kind != 'f' or not np.isfinite(peaks).all()
            or (peaks < 0).any() or (peaks > [3e-5, 1e-4]).any()):
        raise ValueError('compact parity failed')
    result = compare_speed(data['pairs'])
    if not result['passed'] or result != data['result']:
        raise ValueError('compact speed gate failed')
    return dict(benchmark_sha256=pin, producer=BENCHMARK, timing=result,
                torch=str(torch.__version__), peak_errors=peaks.max(0).tolist())


def train_backward(model, rows, device, *, compact, check):
    if check or not compact:
        x, y, idx = selected_batch(rows, device)
        if check:
            parity(model, x, y, idx)
    if compact:
        from scripts import joint_compact_policy as packed
        if check:
            packed.parity(model, rows, device)
        # backward clears the probe gradients before computing this update.
        return packed.backward(model, rows, device, True)[1]
    model.zero_grad(set_to_none=True)
    loss = train_loss(model, x, y, idx)
    loss.backward()
    return loss.detach()


def run(root, out, compact=None):
    start = time.monotonic()
    rev = source_revision()
    if rev['dirty'] or BACKEND != 'cython' or not torch.backends.mps.is_available():
        raise ValueError('requires clean Cython and MPS')
    device = 'mps'
    torch.set_num_threads(1)
    torch.manual_seed(CONFIG['seed'])
    receipt = root/'fit/DONE.json'
    checkpoint = root/'fit/epoch-1.pt'
    if sha256(receipt) != PARENT:
        raise ValueError('unexpected parent')
    done = json.loads(receipt.read_bytes())
    cfg = done['config']
    evidence = qualify(Path(compact[0]), compact[1], done) if compact else None
    out.mkdir(exist_ok=False)
    if evidence:
        publish(out/'compact.json', lambda p: p.write_text(json.dumps(evidence, allow_nan=False)))

    def check(stack):
        archives, hashes, roles = inventory(root/'input', cfg, stack)
        if (sha256(receipt) != PARENT or sha256(checkpoint) != done['epochs'][0]['sha256']
                or hashes != done['inputs'] or json.loads(json.dumps(roles)) != done['roles']
                or len(roles['dev']) != 49782 or source_revision() != rev):
            raise ValueError('changed training inputs')
        return archives, roles

    with ExitStack() as stack:
        archives, roles = check(stack)
        model = JointModel(board_layout(), width=cfg['width']).to(device)
        model.load_state_dict(torch.load(io.BytesIO(checkpoint.read_bytes()), map_location='cpu',
                                         weights_only=True)['state_dict'])
        before_games, after_games = {}, {}
        before = evaluate(model, roles['dev'], archives, device, games=before_games)
        # Descriptive comparator only. Re-evaluate all sources under their original convention.
        original = evaluate(model, roles['dev'], archives, device, canonical=False)
        publish(out/'baseline.json', lambda p: p.write_text(json.dumps(before, allow_nan=False)))
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['lr'], weight_decay=CONFIG['weight_decay'])
        clipped = torch.zeros((), device=device, dtype=torch.int32)
        coverage = defaultdict(Counter)
        began = time.monotonic()
        count = 0
        for step, batch in enumerate(stream(roles['train'], archives, coverage), 1):
            loss = train_backward(model, [row for row, _ in batch], device,
                                  compact=evidence is not None, check=step <= 3)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG['clip'], error_if_nonfinite=True)
            clipped.add_(norm > CONFIG['clip'])
            optimizer.step()
            count += len(batch)
            if step == 1 or step % 1000 == 0:
                print('train', step, count, count/(time.monotonic()-began), loss.item(), norm.item(), clipped.item()/step, flush=True)
            if step % 100000 == 0:
                publish(out/f'step-{step}.pt', lambda p, step=step: torch.save(dict(step=step, config=CONFIG, revision=rev,
                        parent=PARENT, compact=evidence, state_dict=model.state_dict(), optimizer=optimizer.state_dict()), p))
        total = sum(coverage.values(), Counter())
        if (total['games'], count, total['policy']) != EXPECTED or total['rows'] != count:
            raise ValueError('incomplete TRAIN coverage')
        path = out/'epoch-1.pt'
        publish(path, lambda p: torch.save(dict(schema='joint-172-v1', width=cfg['width'],
                                               state_dict=model.state_dict()), p))
        digest = sha256(path)
        after = evaluate(model, roles['dev'], archives, device, games=after_games)
        games, ci = paired(before_games, after_games)
        panel = out/'dev.json'
        publish(panel, lambda p: p.write_text(json.dumps(games, allow_nan=False)))
    with ExitStack() as stack:
        check(stack)
    if compact and qualify(Path(compact[0]), compact[1], done) != evidence:
        raise ValueError('changed compact evidence')
    if sha256(path) != digest:
        raise ValueError('changed checkpoint')
    report = dict(parent=PARENT, revision=rev, config=CONFIG, compact=evidence, coverage=coverage, checkpoint=digest,
                  backend=BACKEND, device=device, elapsed_s=time.monotonic()-start,
                  max_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  original=original, before=before, after=after, **compare(before, after),
                  steps=step, clip_rate=clipped.item()/step, brier_gain_ci95=ci, dev_sha256=sha256(panel),
                  brier_gain_units='relative reduction (1 - after / before)',
                  speed_gate='none, training speed measurements are descriptive only',
                  dev_columns=['ends', 'brier_sum_before', 'nll_sum_before', 'brier_sum_after', 'nll_sum_after'])
    publish(out/'DONE.json', lambda p: p.write_text(json.dumps(report, allow_nan=False)))
    print(sha256(out/'DONE.json'), report['passed'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--compact', nargs=2, metavar=('BENCHMARK', 'SHA256'))
    run(**vars(parser.parse_args()))
