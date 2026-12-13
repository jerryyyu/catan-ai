"""Exploratory paired post-setup normalization study, #172 comment 7666158440."""
from collections import defaultdict
from contextlib import ExitStack
from itertools import groupby
import json
from pathlib import Path
import random
import sys
import time
from zipfile import ZipFile

import numpy as np
import torch

from scripts import joint_scale_value as ref

NAMES = [f'{src}-{i}' for src in ('greedy', 't13') for i in range(17, 21)]
SEED = 172305
WIDTH = 128


def sample(roles):
    rng = random.Random(SEED)
    chosen = {}
    seen = set()
    for role, n in [('train', 512), ('dev', 100)]:
        pools = defaultdict(list)
        for name, seed in roles[role]:
            if name in NAMES:
                if seed in seen:
                    raise ValueError('repeated seed')
                seen.add(seed)
                pools[name].append(seed)
        chosen[role] = [(name, seed) for name in NAMES for seed in rng.sample(pools[name], n)]
    return chosen


@torch.no_grad()
def features(model, graph, history, *, native, train):
    if not torch.all(graph[:, ref.GLOBAL, 11] == int(native)):
        raise ValueError('unexpected handoff feature')

    def encode(g):
        return torch.cat([model.encode(g[idx], history[idx])[:n, ref.GLOBAL].contiguous()
                          for idx, n in ref.fixed_batches(len(g), WIDTH)])

    stored = encode(graph) if train and native else None
    if native:
        graph = graph.clone()
        graph[:, ref.GLOBAL, 11] = 0.
    zero = encode(graph)
    return (zero if stored is None else stored), zero


def panel(model, archives, entries, *, train):
    old, zero, labels, counts = [], [], [], []
    for start in range(0, len(entries), 20):
        group = entries[start:start+20]
        # Group boundaries can cross shards, so split at a source change.
        for src, rows in groupby(group, key=lambda item: item[0].split('-')[0]):
            parts = []
            for name, seed in rows:
                data = ref.unpack(archives[name].read(str(seed)))
                idx = ref.turn_rows(data)
                counts.append(len(idx))
                labels.append(data['labels'][idx, 1])
                parts.append((data['graph'][idx], data['history'][idx]))
            if parts:
                g, h = (np.concatenate(v) for v in zip(*parts, strict=True))
                a, b = features(model, torch.from_numpy(g), torch.as_tensor(h, dtype=torch.long),
                                native=src == 't13', train=train)
                old.append(a)
                zero.append(b)
        if start % 400 == 0:
            print('encoded', start+len(group), sum(counts), flush=True)
    y = torch.as_tensor(np.concatenate(labels), dtype=torch.long)
    if not torch.all((0 <= y) & (y < 4)) or len(counts) != len(entries):
        raise ValueError('wrong label coverage')
    return torch.cat(old), torch.cat(zero), y, counts


def compare(base, old, zero, names):
    if (not np.isfinite([base, old, zero]).all() or not np.array_equal(base[:, 0], old[:, 0])
            or not np.array_equal(old[:, 0], zero[:, 0]) or len(names) != len(base) or min(base[:, 0]) <= 0):
        raise ValueError('unmatched DEV')
    paired = np.column_stack([old, zero[:, 1:]])
    panels = {}
    for src in ('all', 'greedy', 't13'):
        mask = np.array([src == 'all' or name.startswith(src+'-') for name in names])
        report = ref.compare(paired[mask])
        report['gain'] = report['brier'][0]-report['brier'][1]
        totals = base[mask].sum(0)
        report['parent_brier'], report['parent_nll'] = (totals[1:]/totals[0]).tolist()
        panels[src] = report
    advance = panels['all']['passed'] and panels['all']['gain'] >= .0005 and min(
        row['gain'] for row in panels.values()) >= 0
    return dict(advance=advance, panels=panels)


def run(root, out):
    start = time.monotonic()
    rev = ref.source_revision()
    if rev['dirty'] or ref.BACKEND != 'cython':
        raise ValueError('requires clean Cython producer')
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    receipt, weights = root/'fit/DONE.json', root/'fit/epoch-1.pt'
    if ref.sha256(receipt) != ref.PARENT:
        raise ValueError('wrong Full500')
    done = json.loads(receipt.read_bytes())
    chosen = sample(done['roles'])
    pin = done['epochs'][0]['sha256']
    if ref.sha256(weights) != pin:
        raise ValueError('wrong weights')
    saved = torch.load(weights, map_location='cpu', weights_only=True)
    model = ref.JointModel(ref.board_layout(), width=saved['width']).eval().requires_grad_(False)
    model.load_state_dict(saved['state_dict'])
    out.mkdir()
    with ExitStack() as stack:
        archives, pins = {}, {}
        for name in NAMES:
            folder = root/'input'/name
            seal, data = folder/'DONE.json', folder/'games.zip'
            if ref.sha256(seal) != done['inputs'][name]:
                raise ValueError('wrong shard')
            pins[seal] = done['inputs'][name]
            pins[data] = json.loads(seal.read_bytes())['archive_sha256']
            if ref.sha256(data) != pins[data]:
                raise ValueError('wrong archive')
            archives[name] = stack.enter_context(ZipFile(data))
        a, b, y, counts = panel(model, archives, chosen['train'], train=True)
        layers = {'parent': model.value}
        hashes = {}
        for name, x in [('stored', a), ('zero', b)]:
            path = out/f'{name}.pt'
            ref.publish(path, lambda p, x=x: torch.save((x, y), p))
            hashes[name] = ref.sha256(path)
            layers[name] = ref.train(model.value, [(path, hashes[name])])
        _, xdev, ydev, lengths = panel(model, archives, chosen['dev'], train=False)
    ids = np.repeat(np.arange(len(lengths)), lengths)
    scores = {name: ref.measure(layer, (xdev, ydev, ids)) for name, layer in layers.items()}
    result = compare(scores['parent'], scores['stored'], scores['zero'], [n for n, _ in chosen['dev']])
    if (ref.source_revision() != rev or ref.sha256(receipt) != ref.PARENT or ref.sha256(weights) != pin
            or any(ref.sha256(p) != h for p, h in pins.items())):
        raise ValueError('changed producer or input')
    result.update(status='exploratory', source=rev, parent=ref.PARENT, checkpoint=pin,
                  train_counts=counts, sample=chosen, seed=SEED, optimizer=ref.CONFIG, cpu_batch=WIDTH,
                  features=hashes, dev={k: v.tolist() for k, v in scores.items()},
                  backend=ref.BACKEND, torch=str(torch.__version__), elapsed_s=time.monotonic()-start)
    ref.publish(out/'DONE.json', lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print(ref.sha256(out/'DONE.json'), result['advance'])


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
