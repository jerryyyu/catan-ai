"""One uncapped continuation from full500. No held-out test access or serving changes."""
from collections import Counter, defaultdict
from contextlib import ExitStack
import io
import json
from pathlib import Path
import random
import resource
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from scripts.joint_fit import (BACKEND, GLOBAL, HEADS, JointModel, board_layout, inventory,
                               joint_losses, publish, sha256, source_revision, tensors, unpack)
from scripts.joint_scale_value import PARENT, PHASES, turn_rows

CONFIG = dict(seed=172307, games_per_block=64, batch=128, lr=2e-5, clip=1.,
              weights=dict(policy=1., value=1., placement_value=.5, belief=.2),
              min_brier_gain=.005, max_regression=.01)
EXPECTED = (946368, 368133318, 239929085)
SETUP = [PHASES.index(k) for k in ('setup_settlement', 'setup_road')]


def normalize(graph):
    # Private decoded buffer only. Preserve setup progress, never rewrite a shard.
    root = graph[:, GLOBAL]
    root[~root[:, SETUP].any(1), 11] = 0.


def positions(data, stats, dev):
    y = data['labels']
    ends = np.zeros(len(y), dtype=bool)
    if dev:
        ends[turn_rows(data)] = True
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


def stream(entries, archives, stats, *, dev=False):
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
            block.extend(positions(data, stats[name.split('-')[0]], dev))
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


def metrics(out, y, actions, ends):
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
            add('end_brier', (out[name].softmax(-1)[:, 0] - (y[name] == 0).float()).square(), ends)
    counts = y['belief']
    values['belief'] = (-(counts * out['belief'].log_softmax(-1)).sum(), counts.sum())
    return values


@torch.no_grad()
def evaluate(model, entries, archives, device):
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
        for batch in stream(group, archives, defaultdict(Counter), dev=True):
            rows, ends = zip(*batch)
            x, y = tensors(rows, device)
            stats = metrics(model(*x), y, x[2], torch.as_tensor(np.asarray(ends), device=device))
            for k, (loss, n) in zip(stats, torch.stack([torch.stack(pair) for pair in stats.values()]).tolist(), strict=True):
                sums[k] += loss
                counts[k] += int(n)
        result[source] = {k: [sums[k]/n, n] for k, n in counts.items() if n}
        overall.update(sums)
        sizes.update(counts)
        print('DEV', source, result[source], flush=True)
    result['all'] = {k: [overall[k]/n, n] for k, n in sizes.items() if n}
    return result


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


def run(root, out):
    start = time.monotonic()
    rev = source_revision()
    if rev['dirty'] or BACKEND != 'cython' or not torch.backends.mps.is_available():
        raise ValueError('requires clean Cython and MPS')
    device = 'mps'
    torch.set_num_threads(1)
    torch.manual_seed(CONFIG['seed'])
    out.mkdir(exist_ok=False)
    receipt = root/'fit/DONE.json'
    checkpoint = root/'fit/epoch-1.pt'
    if sha256(receipt) != PARENT:
        raise ValueError('unexpected parent')
    done = json.loads(receipt.read_bytes())
    cfg = done['config']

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
        before = evaluate(model, roles['dev'], archives, device)
        publish(out/'baseline.json', lambda p: p.write_text(json.dumps(before, allow_nan=False)))
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['lr'])
        coverage = defaultdict(Counter)
        began = time.monotonic()
        count = 0
        for step, batch in enumerate(stream(roles['train'], archives, coverage), 1):
            x, y = tensors([row for row, _ in batch], device)
            optimizer.zero_grad(set_to_none=True)
            losses = joint_losses(model(*x), y)
            loss = sum(CONFIG['weights'][k]*v for k, v in losses.items())
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG['clip'], error_if_nonfinite=True)
            optimizer.step()
            count += len(batch)
            if step == 1 or step % 1000 == 0:
                print('train', step, count, count/(time.monotonic()-began), loss.item(), norm.item(), flush=True)
            if step % 100000 == 0:
                publish(out/f'step-{step}.pt', lambda p, step=step: torch.save(dict(step=step, config=CONFIG, revision=rev,
                        parent=PARENT, state_dict=model.state_dict(), optimizer=optimizer.state_dict()), p))
        total = sum(coverage.values(), Counter())
        if (total['games'], count, total['policy']) != EXPECTED or total['rows'] != count:
            raise ValueError('incomplete TRAIN coverage')
        path = out/'epoch-1.pt'
        publish(path, lambda p: torch.save(dict(schema='joint-172-v1', width=cfg['width'],
                                               state_dict=model.state_dict()), p))
        digest = sha256(path)
        after = evaluate(model, roles['dev'], archives, device)
    with ExitStack() as stack:
        check(stack)
    if sha256(path) != digest:
        raise ValueError('changed checkpoint')
    report = dict(parent=PARENT, revision=rev, config=CONFIG, coverage=coverage, checkpoint=digest,
                  backend=BACKEND, device=device, elapsed_s=time.monotonic()-start,
                  max_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  before=before, after=after, **compare(before, after))
    publish(out/'DONE.json', lambda p: p.write_text(json.dumps(report, allow_nan=False)))
    print(sha256(out/'DONE.json'), report['passed'])


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
