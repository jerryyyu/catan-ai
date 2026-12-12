"""Full-corpus head-only continuation. Train with actor observations at actual turn ends."""
from collections import Counter, defaultdict
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from catan_ai.unified_graph_features import PHASES
from catan_ai.unified_history import history_ids
from scripts.joint_polish import (PARENT, BACKEND, GLOBAL, KINDS, JointModel, board_layout, fixed_batches,
                                  inventory, measure, publish, sha256, source_revision, unpack)

END = history_ids([dict(seat=0, action=dict(type='end_turn'))], 1)[-1]
SEED = 172304
CONFIG = dict(seed=SEED, epochs=8, batch=1024, lr=.001, weight_decay=.01, encoder_batch=512,
              gate='DEV paired Brier benefit lower 97.5% bound >0 and non-worse four-seat NLL vs parent')


def turn_rows(data):
    # Successor metadata locates the target only. Inputs come from the pre-action row.
    phase = data['graph'][:, GLOBAL, :len(PHASES)].argmax(1)
    transitions = (phase[:-1] == PHASES.index('actions')) & (phase[1:] == PHASES.index('roll'))
    idx = np.flatnonzero(transitions)
    y = data['labels']
    valid = np.flatnonzero(y[:, 0] >= 0)
    kinds = data['actions'][data['offsets'][valid] + y[valid, 0], 1]
    known = valid[kinds == KINDS.index('end_turn')]
    # A handoff can award victory to the next player before their first roll.
    # In that case there is no successor row to inspect.
    terminal = len(y)-1
    handoff = phase[-1] == PHASES.index('actions') and y[-1, 1] == 1
    if (not np.array_equal(idx[y[idx, 0] >= 0], known[known < terminal])
            or not np.all(data['history'][idx+1, -1] == END)
            or not np.isin(y[idx, 1], range(4)).all()):
        raise ValueError('inconsistent turn boundary')
    if terminal in known or (handoff and y[-1, 0] < 0):
        if not handoff:
            raise ValueError('terminal end turn without successor win')
        idx = np.append(idx, terminal)
    if not len(idx):
        raise ValueError('no turn ends')
    return idx


@torch.no_grad()
def encode(model, archives, entries):
    blocks, scores, counts, x, h = [], [], [], [], []
    masked = 0
    for name, seed in entries:
        d = unpack(archives[name].read(str(seed)))
        try:
            idx = turn_rows(d)
        except ValueError as exc:
            raise ValueError(f'{name} game {seed}') from exc
        masked += int((d['labels'][idx, 0] < 0).sum())
        counts.append(len(idx))
        scores.append(d['labels'][idx, 1])
        x.append(d['graph'][idx])
        h.append(d['history'][idx])
        if len(x) == 64 or len(counts) == len(entries):
            g = torch.from_numpy(np.concatenate(x))
            history = torch.as_tensor(np.concatenate(h), dtype=torch.long)
            for i, n in fixed_batches(len(g)):
                tokens = model.encode(g[i].to('mps'), history[i].to('mps'))
                blocks.append(tokens[:n, GLOBAL].contiguous().cpu())
                del tokens
            x.clear()
            h.clear()
            torch.mps.empty_cache()
    features = torch.cat(blocks)
    if not features.isfinite().all():
        raise ValueError('invalid activations')
    return features, torch.as_tensor(np.concatenate(scores), dtype=torch.long), counts, masked


def train(head, files):
    layer = deepcopy(head).requires_grad_(True)
    optimizer = torch.optim.AdamW(layer.parameters(), lr=CONFIG['lr'], weight_decay=CONFIG['weight_decay'])
    rng = torch.Generator().manual_seed(SEED)
    for epoch in range(CONFIG['epochs']):
        order = torch.randperm(len(files), generator=rng)
        for chunk in order.split(8):
            blocks = []
            for j in chunk:
                path, digest = files[int(j)]
                if sha256(path) != digest:
                    raise ValueError('changed features')
                blocks.append(torch.load(path, map_location='cpu', weights_only=True))
            x, y = [torch.cat(group) for group in zip(*blocks, strict=True)]
            for idx in torch.randperm(len(x), generator=rng).split(CONFIG['batch']):
                optimizer.zero_grad(set_to_none=True)
                torch.nn.functional.cross_entropy(layer(x[idx]), y[idx]).backward()
                optimizer.step()
        print('epoch', epoch+1, flush=True)
    return layer


def compare(rows):
    a = np.asarray(rows, dtype=np.float64)
    rng = np.random.default_rng(SEED)
    gains = []
    for _ in range(100):
        batch = a[rng.integers(len(a), size=(40, len(a)))].sum(1)
        gains.extend((batch[:, 1]-batch[:, 3])/batch[:, 0])
    lower = float(np.quantile(gains, .025))
    total = a.sum(0)
    n = int(total[0])
    return dict(rows=n, games=len(a), brier=(total[[1, 3]]/n).tolist(), nll=(total[[2, 4]]/n).tolist(),
                lower=lower, passed=bool(lower > 0 and total[4] <= total[2]))


def run(root, out):
    start = time.monotonic()
    rev = source_revision()
    torch.set_num_threads(1)
    receipt = root/'fit/DONE.json'
    path = root/'fit/epoch-1.pt'
    if rev['dirty'] or BACKEND != 'cython' or sha256(receipt) != PARENT:
        raise ValueError('unverified producer or fit')
    done = json.loads(receipt.read_bytes())
    if sha256(path) != done['epochs'][0]['sha256']:
        raise ValueError('checkpoint changed')
    saved = torch.load(path, map_location='cpu', weights_only=True)
    model = JointModel(board_layout(), width=saved['width'])
    model.load_state_dict(saved['state_dict'], strict=True)
    model.eval().requires_grad_(False).to('mps')
    out.mkdir()
    report = dict(source=rev, parent=PARENT, config=CONFIG, coverage={}, files=[], backend=BACKEND)
    files = []
    coverage = defaultdict(Counter)
    with ExitStack() as stack:
        archives, hashes, roles = inventory(root/'input', done['config'], stack)
        if hashes != done['inputs'] or json.loads(json.dumps(roles)) != done['roles']:
            raise ValueError('inventory mismatch')
        for role, entries in roles.items():
            print(role, len(entries), flush=True)
        entries = roles['train']
        for i in range(0, len(entries), 4096):
            block = entries[i:i+4096]
            x, y, counts, masked = encode(model, archives, block)
            for (name, _), n in zip(block, counts, strict=True):
                coverage[name.split('-')[0]].update(games=1, rows=n)
            target = out/f'features-{i}.pt'
            publish(target, lambda p, pair=(x, y): torch.save(pair, p))
            digest = sha256(target)
            files.append((target, digest))
            report['files'].append([target.name, digest, len(y), masked])
            print('cached', i+len(block), len(y), masked, time.monotonic()-start, flush=True)
        report['coverage'] = dict(coverage)
        layer = train(model.value.cpu(), files)
        panels = defaultdict(list)
        paired = {}
        entries = roles['dev']
        for i in range(0, len(entries), 2048):
            block = entries[i:i+2048]
            x, y, counts, _ = encode(model, archives, block)
            panel = (x, y, np.repeat(np.arange(len(block)), counts))
            a, b = [measure(net, panel) for net in (model.value, layer)]
            for (name, seed), row in zip(block, np.column_stack((a, b[:, 1:])).tolist(), strict=True):
                paired[seed] = row
                panels[name.split('-')[0]].append(row)
    report['dev'] = {k: compare(v) for k, v in panels.items()}
    report['overall'] = compare(list(paired.values()))
    print(report['overall'], flush=True)
    if source_revision() != rev:
        raise ValueError('source changed')
    for k, v in layer.state_dict().items():
        saved['state_dict']['value.'+k] = v
    publish(out/'value.pt', lambda p: torch.save(saved, p))
    publish(out/'dev.json', lambda p: p.write_text(json.dumps(paired, allow_nan=False)))
    report.update(elapsed_s=time.monotonic()-start, checkpoint=sha256(out/'value.pt'), dev_sha256=sha256(out/'dev.json'))
    publish(out/'DONE.json', lambda p: p.write_text(json.dumps(report, allow_nan=False)))
    print(sha256(out/'DONE.json'))


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
