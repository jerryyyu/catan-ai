"""Paired MPS training throughput, from compressed cache through AdamW updates."""
import argparse
from contextlib import ExitStack
import hashlib
import io
import json
from pathlib import Path
import random
import resource
import time

import numpy as np
import torch

from catan_ai.engine import BACKEND
from scripts.artifact_guard import publish
from scripts.joint_fit import batches, inventory, tensors
from scripts.joint_model import JointModel, joint_losses
from scripts.joint_query import forward, query_indices
from scripts.joint_routing import scale_identity
from scripts.t13_policy_data import board_layout
from tools.openhex.arena import source_revision

CFG = dict(seed=172228, pairs=24, games=24, min_speedup=1.10, bootstrap=5000,
           fit_revision='9eb1aa0181f7e48bd962e9156286aa159dcd2ed4',
           gate='Require paired wall speedup 95% lower bound >=1.10. Compare first full batch '
                'per block from identical weights, output atol/rtol 3e-5 and gradients 1e-4. '
                'One warmup pair excluded. Includes decode, transfer, clipping and optimizer.')


def backward(model, rows, weights, selected, device):
    x, y = tensors(rows, 'cpu')
    idx = query_indices(*x[2:]).to(device) if selected else None
    x = [v.to(device) for v in x]
    y = {k: v.to(device) for k, v in y.items()}
    model.zero_grad(set_to_none=True)
    outputs = forward(model, *x, idx) if selected else model(*x)
    loss = sum(weights[k]*v for k, v in joint_losses(outputs, y).items())
    loss.backward()
    return outputs, loss.detach()


def parity(model, rows, weights, device):
    def snapshot(selected):
        out, loss = backward(model, rows, weights, selected, device)
        outputs = {k: v.detach().cpu().clone() for k, v in out.items()}
        outputs['loss'] = loss.cpu().clone()
        grads = {k: v.grad.detach().cpu().clone() for k, v in model.named_parameters() if v.grad is not None}
        return outputs, grads

    old, new = snapshot(False), snapshot(True)
    errors = []
    for a, b, tolerance in zip(old, new, (3e-5, 1e-4), strict=True):
        if not a or a.keys() != b.keys():
            raise ValueError('inconsistent gradient coverage')
        for k in a:
            torch.testing.assert_close(a[k], b[k], atol=tolerance, rtol=tolerance, msg=lambda m, k=k: k+' '+m)
        errors.append(max(float((a[k]-b[k]).abs().max()) for k in a))
    return errors


def timed(model, entries, archives, cfg, selected):
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'])
    torch.mps.synchronize()
    start = time.perf_counter()
    count = 0
    losses = []
    for rows in batches(entries, archives, cfg, 1):
        _, loss = backward(model, rows, cfg['weights'], selected, 'mps')
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        count += len(rows)
        losses.append(loss)
    torch.mps.synchronize()
    elapsed = time.perf_counter()-start
    return dict(rows=count, seconds=elapsed, losses=[x.item() for x in losses],
                driver_bytes=torch.mps.driver_allocated_memory())


def summary(blocks):
    if len(blocks) != CFG['pairs'] or any(b['dense']['rows'] != b['selected']['rows'] for b in blocks):
        raise ValueError('unpaired timings')
    times = np.array([[b[k]['seconds'] for k in ('dense', 'selected')] for b in blocks])
    rows = sum(b['dense']['rows'] for b in blocks)
    if not np.isfinite(times).all() or times.min() <= 0 or rows <= 0:
        raise ValueError('invalid timing')
    ids = np.random.default_rng(CFG['seed']).integers(len(blocks), size=(CFG['bootstrap'], len(blocks)))
    dense, selected = times[ids].sum(1).T
    ci = np.quantile(dense/selected, [.025, .975]).tolist()
    return dict(rows=rows, dense_selected_rows_s=(rows/times.sum(0)).tolist(),
                speedup=float(times[:, 0].sum()/times[:, 1].sum()), ci95=ci, passed=ci[0]>=CFG['min_speedup'])


def run(root, fit, out):
    start = time.monotonic()
    revision = source_revision()
    if BACKEND != 'cython' or revision['dirty'] or not torch.backends.mps.is_available():
        raise ValueError('requires clean Cython and MPS')
    out.mkdir(exist_ok=False, parents=True)
    cfg = json.loads(Path('experiments/joint-172-six.json').read_bytes())
    identity = scale_identity(fit, root, cfg)
    raw = (fit/'epoch-3.pt').read_bytes()
    if hashlib.sha256(raw).hexdigest() != identity['checkpoint']:
        raise ValueError('changed checkpoint')
    state = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)['state_dict']
    torch.set_num_threads(1)
    torch.manual_seed(CFG['seed'])
    model = JointModel(board_layout(), width=cfg['width']).train().to('mps')
    blocks = []
    with ExitStack() as stack:
        archives, hashes, roles = inventory(root, cfg, stack)
        n = CFG['games']
        sample = random.Random(CFG['seed']).sample(roles['train'], n*(CFG['pairs']+1))
        for i in range(CFG['pairs']+1):
            entries = sample[i*n:(i+1)*n]
            rows = next(batches(entries, archives, cfg, 1))
            if len(rows) != cfg['batch']:
                raise ValueError('expected full batch')
            model.load_state_dict(state)
            record = dict(entries=entries, max_errors=parity(model, rows, cfg['weights'], 'mps'))
            for name in (('dense', 'selected') if i%2 else ('selected', 'dense')):
                model.load_state_dict(state)
                record[name] = timed(model, entries, archives, cfg, name == 'selected')
            print(i, record['dense']['seconds'], record['selected']['seconds'], flush=True)
            if i:
                blocks.append(record)
    with ExitStack() as stack:
        if (source_revision()!=revision or inventory(root, cfg, stack)[1]!=hashes
                or scale_identity(fit, root, cfg)!=identity):
            raise ValueError('changed benchmark inputs')
    result = dict(config=CFG, fit=identity, revision=revision, inputs=hashes, blocks=blocks, metrics=summary(blocks),
                  elapsed_s=time.monotonic()-start, backend=BACKEND, truncated_seeds=[], torch=torch.__version__,
                  max_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    publish(out/'DONE.json', lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print(result['metrics'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('root', 'fit', 'out'):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
