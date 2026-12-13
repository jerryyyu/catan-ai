"""Opt-in #307 benchmark path. Pack on CPU, preserve minibatch and legal menu order."""
from dataclasses import dataclass

import numpy as np
import torch

from catan_ai.unified_graph_features import GLOBAL, PLAYER_START
from scripts.joint_query import query_indices, selected_tokens


@dataclass(frozen=True)
class Menu:
    actions: torch.Tensor
    # Flat indices into the selected encoder's board tokens and per-row context.
    nodes: torch.Tensor
    rows: torch.Tensor
    restore: torch.Tensor
    legal: torch.Tensor

    def to(self, device):
        return Menu(*(v.to(device) for v in (self.actions, self.nodes, self.rows, self.restore, self.legal)))


def pack(actions, legal, bucket=256):
    """Rounded tail keeps gather/backward shapes bounded even on all-masked batches."""
    if (actions.shape != (*legal.shape, 16) or actions.dtype != torch.long
            or legal.ndim != 2 or legal.dtype != torch.bool or bucket < 1 or not legal.numel()):
        raise ValueError('invalid legal menu')
    mask = legal.numpy()
    rows, cols = np.nonzero(mask)
    n = len(rows)
    size = ((max(1, n) + bucket-1)//bucket)*bucket
    data = np.zeros((size, 16), np.int64)
    data[:n] = actions.numpy()[rows, cols]
    if np.any(data[:, 0] < 0) or np.any(data[:, 0] > GLOBAL):
        raise ValueError('action node outside board')
    parents = np.zeros(size, np.int64)
    parents[:n] = rows
    nodes = parents*(GLOBAL+1) + data[:, 0]
    restore = np.zeros(mask.shape, np.int64)
    restore[rows, cols] = np.arange(n)
    return Menu(torch.from_numpy(data), torch.from_numpy(nodes), torch.from_numpy(parents),
                torch.from_numpy(restore), legal)


def logits(model, tokens, menu):
    _, kind, first, second, card, route = menu.actions[:, :6].unbind(-1)
    chosen = tokens.flatten(0, 1).index_select(0, menu.nodes)
    action = (chosen + model.action_kind(kind) + model.resources(first) + model.second_resource(second)
              + model.card(card) + model.bundle(menu.actions[:, 6:].to(tokens.dtype)))
    context = tokens[:, GLOBAL].index_select(0, menu.rows)
    scores = model.policy(torch.cat((action, context), -1)).gather(1, route[:, None]).flatten()
    restored = scores.index_select(0, menu.restore.flatten()).view_as(menu.legal)
    return restored.masked_fill(~menu.legal, torch.finfo(scores.dtype).min)


def prepare(x, device):
    graph, history, actions, legal = x
    menu = pack(actions, legal)
    idx = query_indices(actions, legal)
    return graph.to(device), history.to(device), menu.to(device), idx.to(device)


def forward(model, graph, history, menu, idx):
    tokens = selected_tokens(model, graph, history, idx)
    root = tokens[:, GLOBAL]
    opponents = tokens[:, PLAYER_START+1:GLOBAL]
    pairs = torch.cat((opponents, root.unsqueeze(1).expand_as(opponents)), -1)
    return dict(policy=logits(model, tokens, menu), value=model.value(root),
                placement_value=model.placement_value(root), belief=model.belief(pairs))


def compare_speed(times):
    elapsed = np.asarray(times, dtype=float)
    if elapsed.shape != (24, 2) or not np.isfinite(elapsed).all() or elapsed.min() <= 0:
        raise ValueError('expected 24 positive timing pairs')
    draws = np.random.default_rng(172307).integers(24, size=(10000, 24))
    base, packed = elapsed[draws].sum(1).T
    bounds = np.quantile(base/packed, [.025, .975]).tolist()
    return dict(speedup=float(elapsed[:, 0].sum()/elapsed[:, 1].sum()), ci95=bounds, passed=bounds[0] >= 1.10)


def backward(model, rows, device, compact):
    from scripts import joint_dense as d, joint_query

    model.zero_grad(set_to_none=True)
    if compact:
        x, y = d.tensors(rows, 'cpu')
        out = forward(model, *prepare(x, device))
        y = {k: v.to(device) for k, v in y.items()}
    else:
        x, y, idx = d.selected_batch(rows, device)
        out = joint_query.forward(model, *x, idx)
    loss = sum(d.CONFIG['weights'][k]*v for k, v in d.joint_losses(out, y).items())
    loss.backward()
    return out, loss.detach()


def parity(model, rows, device):
    def snapshot(compact):
        out, loss = backward(model, rows, device, compact)
        logits = {k: v.detach().cpu().clone() for k, v in out.items()}
        grads = {k: v.grad.detach().cpu().clone() for k, v in model.named_parameters() if v.grad is not None}
        return dict(**logits, loss=loss.cpu().clone()), grads

    a, b = snapshot(False), snapshot(True)
    if not torch.equal(a[0]['policy'].argmax(1), b[0]['policy'].argmax(1)):
        raise ValueError('changed argmax')
    peaks = []
    for old, new, tolerance in zip(a, b, (3e-5, 1e-4), strict=True):
        torch.testing.assert_close(old, new, atol=tolerance, rtol=0)
        peaks.append(max(float((v-new[k]).abs().max()) for k, v in old.items()))
    return peaks


def benchmark(root, out):
    import json
    import os
    import random
    import time
    from contextlib import ExitStack
    from itertools import islice
    from zipfile import ZipFile
    from scripts import joint_dense as d

    rev = d.source_revision()
    if rev['dirty'] or d.BACKEND != 'cython' or not torch.backends.mps.is_available() or out.exists():
        raise ValueError('need clean Cython MPS and fresh output')
    if any(os.environ.get(k) != '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                                              'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')):
        raise ValueError('need single math thread')
    torch.set_num_threads(1)
    torch.manual_seed(d.CONFIG['seed'])
    receipt = root/'fit/DONE.json'
    checkpoint = root/'fit/epoch-1.pt'
    if d.sha256(receipt) != d.PARENT:
        raise ValueError('wrong Full500 fit')
    parent = json.loads(receipt.read_bytes())
    pin = parent['epochs'][0]['sha256']
    if d.sha256(checkpoint) != pin:
        raise ValueError('wrong Full500 weights')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)['state_dict']
    model = d.JointModel(d.board_layout(), width=64).train().to('mps')
    entries = random.Random(d.CONFIG['seed']).sample(parent['roles']['train'], 128)
    with ExitStack() as stack:
        archives = {}
        for name, _ in entries:
            if name in archives:
                continue
            folder = root/'input'/name
            if (d.sha256(folder/'DONE.json') != parent['inputs'][name] or
                    d.sha256(folder/'games.zip') != json.loads((folder/'DONE.json').read_bytes())['archive_sha256']):
                raise ValueError('wrong shard')
            archives[name] = stack.enter_context(ZipFile(folder/'games.zip'))
        stream = d.stream(entries, archives, d.defaultdict(d.Counter))
        batches = [[row for row, _ in batch] for batch in islice(stream, 200)]
    if len(batches) != 200 or any(len(b) != 128 for b in batches):
        raise ValueError('short sample')

    def timed(group, compact):
        model.load_state_dict(state)
        opt = torch.optim.AdamW(model.parameters(), lr=d.CONFIG['lr'], weight_decay=d.CONFIG['weight_decay'])
        clipped = torch.zeros((), device='mps', dtype=torch.int32)
        torch.mps.synchronize()
        start = time.monotonic()
        for rows in group:
            backward(model, rows, 'mps', compact)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), d.CONFIG['clip'], error_if_nonfinite=True)
            clipped.add_(norm > d.CONFIG['clip'])
            opt.step()
        torch.mps.synchronize()
        return time.monotonic()-start

    times, checks = [], []
    model.load_state_dict(state)
    for rows in batches:
        checks.append(parity(model, rows, 'mps'))
    print('parity', np.max(checks, axis=0), flush=True)
    for i in range(25):
        group = batches[i*8:i*8+8]
        order = [True, False] if i % 2 else [False, True]
        pair = {k: timed(group, k) for k in order}
        if i:
            times.append([pair[False], pair[True]])
        print(i, pair, flush=True)
    if rev != d.source_revision() or d.sha256(receipt) != d.PARENT or d.sha256(checkpoint) != pin:
        raise ValueError('changed inputs')
    report = dict(source=rev, checkpoint=pin, parent=d.PARENT, entries=entries, config=d.CONFIG,
                  torch=torch.__version__, backend=d.BACKEND, device='mps', parity=checks,
                  timing='seconds per eight updates, selected and compact, cached rows', pairs=times,
                  result=compare_speed(times))
    d.publish(out, lambda p: p.write_text(json.dumps(report, allow_nan=False)))
    print(report['result'], d.sha256(out))


if __name__ == '__main__':
    from pathlib import Path
    import sys

    benchmark(Path(sys.argv[1]), Path(sys.argv[2]))
