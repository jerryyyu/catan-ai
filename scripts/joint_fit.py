"""Joint training from verified replay caches with per-game DEV separation."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
import io
import json
from pathlib import Path
import random
import resource
import time
from zipfile import ZipFile

import numpy as np
import torch

from catan_ai.engine import BACKEND
from scripts.artifact_guard import publish, sha256
from scripts.joint_cache import LABELS, unpack
from scripts.joint_inputs import HEADS, KINDS
from catan_ai.unified_graph_features import FEATURES, GLOBAL, PHASES
from scripts.joint_model import JointModel, joint_losses
from scripts.t13_policy_data import board_layout
from tools.openhex.arena import source_revision


def inventory(root, cfg, stack):
    archives, hashes, roles = {}, {}, {'train': [], 'dev': []}
    seen = set()
    for name in cfg['inputs']:
        folder = root / name
        seal = folder / 'DONE.json'
        hashes[name] = sha256(seal)
        data = json.loads(seal.read_bytes())
        path = folder / 'games.zip'
        if 'cache_revisions' in cfg:
            head = cfg['cache_revisions'].get(data['source'])
            if not head or name not in cfg['seed_sha256']:
                raise ValueError(f'unpinned input {name}')
        else:
            head = cfg['cache_revision']
        if (data['schema'] != 'joint-cache-v1' or data['split'] != 'train'
                or data['input_sha256'] != cfg['source_sha256'][name]
                or data['revision'] != dict(head=head, dirty=False)
                or data['backend'] != 'cython' or name != f"{data['source']}-{data['index']}"
                or data['archive_sha256'] != sha256(path)):
            raise ValueError(f'unexpected cache {name}')
        archive = archives[name] = stack.enter_context(ZipFile(path))
        seeds = [r['seed'] for r in data['outcomes']]
        if 'cache_revisions' in cfg:
            digest = hashlib.sha256(json.dumps(seeds, separators=(',', ':')).encode()).hexdigest()
            if digest != cfg['seed_sha256'][name]:
                raise ValueError(f'unexpected training seed selection {name}')
        if archive.namelist() != list(map(str, seeds)):
            raise ValueError('archive inventory mismatch')
        for seed in seeds:
            if seed in seen:
                raise ValueError('duplicate seed')
            seen.add(seed)
            role = 'dev' if seed % cfg['dev_modulus'] == cfg['dev_residue'] else 'train'
            roles[role].append((name, seed))
    return archives, hashes, roles


def select(data, cfg, rng):
    labels = data['labels']
    chosen = set(rng.sample(range(len(labels)), min(len(labels), cfg['uniform_value_rows'])))
    valid = np.flatnonzero(labels[:, 0] >= 0)
    routes = data['actions'][data['offsets'][valid] + labels[valid, 0], 5]
    groups = [valid[routes == i] for i in range(len(HEADS))]
    groups.append(np.flatnonzero(labels[:, 2] >= 0))
    for group, cap in zip(groups, [*cfg['samples_per_route'], cfg['placement_afterstates']], strict=True):
        chosen.update(rng.sample(group.tolist(), min(len(group), cap)))
    return sorted(chosen)


def sample_game(raw, cfg, rng):
    """Fold XOR changes directly into sampled positions, keeping full action offsets."""
    with np.load(io.BytesIO(raw), allow_pickle=False) as game:
        data = {k: game[k] for k in ('actions', 'offsets', 'labels', 'history', 'belief')}
        indices = select(data, cfg, rng)
        # All changes since the previous selected row belong to the next
        # selected row. Repeated columns must XOR together, not overwrite.
        ends = np.cumsum(game['counts'], dtype=np.int64)[indices]
        buckets = np.repeat(np.arange(len(indices)), np.diff(ends, prepend=0))
        bits = np.zeros((len(indices), (GLOBAL + 1) * FEATURES), dtype=np.uint32)
        np.bitwise_xor.at(bits, (buckets, game['columns'][:len(buckets)]), game['changes'][:len(buckets)])
        np.bitwise_xor.accumulate(bits, axis=0, out=bits)
        graphs = bits.view(np.float32).reshape(len(indices), GLOBAL + 1, FEATURES)
    return data, indices, graphs


def batches(entries, archives, cfg, epoch, *, weighted=False):
    rng = random.Random(cfg['seed'] + epoch)
    entries = list(entries)
    if epoch:
        rng.shuffle(entries)
    pending = []
    for name, seed in entries:
        raw = archives[name].read(str(seed))
        if epoch:
            data, indices, graphs = sample_game(raw, cfg, rng)
        else:
            data = unpack(raw)
            indices, graphs = range(len(data['labels'])), data['graph']
        for i, graph in zip(indices, graphs, strict=True):
            lo, hi = data['offsets'][i:i+2]
            pending.append((graph.copy(), data['history'][i], data['actions'][lo:hi],
                            data['labels'][i], data['belief'][i]))
            if weighted:
                pending[-1] += (name.split('-')[0],)
            if len(pending) == cfg['batch']:
                yield pending
                pending = []
    if pending:
        yield pending


def tensors(rows, device):
    graphs, history, actions, labels, belief = zip(*rows)
    counts = np.array(list(map(len, actions)))
    mask = np.arange(max(1, counts.max())) < counts[:, None]
    padded = np.zeros((*mask.shape, 16), np.int32)
    padded[mask] = np.concatenate(actions)
    y = torch.as_tensor(np.stack(labels), device=device, dtype=torch.long)
    targets = dict(zip(LABELS, y.unbind(1)))
    targets['belief'] = torch.as_tensor(np.stack(belief), device=device, dtype=torch.float32)
    inputs = (torch.as_tensor(np.stack(graphs), device=device),
              torch.as_tensor(np.stack(history).astype(np.int32), device=device, dtype=torch.long),
              torch.as_tensor(padded, device=device, dtype=torch.long), torch.as_tensor(mask, device=device))
    return inputs, targets


@torch.no_grad()
def evaluate(model, entries, archives, cfg, device):
    model.eval()
    totals = Counter()
    groups = defaultdict(Counter)
    for rows in batches(entries, archives, cfg, 0):
        x, y = tensors(rows, device)
        out = model(*x)
        for name in ('value', 'placement_value'):
            n = int(y[name].ne(-100).sum())
            totals[name + '_count'] += n
            totals[name] += torch.nn.functional.cross_entropy(out[name], y[name], reduction='sum').item()
        valid = y['policy'].ne(-100).cpu()
        totals['masked'] += len(rows) - int(valid.sum())
        if not valid.any():
            continue
        logits = out['policy'].cpu()[valid]
        target = y['policy'].cpu()[valid]
        nll = torch.nn.functional.cross_entropy(logits, target, reduction='none')
        uniform = x[3].cpu()[valid].sum(-1).float().log()
        picks = logits.topk(min(4, logits.shape[1]), dim=1).indices.eq(target[:, None])
        stats = torch.stack((nll, uniform, picks[:, 0], picks.any(1)), dim=1).tolist()
        for i, (loss, base, one, four) in zip(valid.nonzero().flatten().tolist(), stats, strict=True):
            graph, _, options, labels, _ = rows[i]
            action = options[labels[0]]
            phase = PHASES[graph[-1, :len(PHASES)].argmax()]
            key = '/'.join((phase, HEADS[action[5]], KINDS[action[1]]))
            for bucket in (groups[key], totals):
                bucket.update(n=1, nll=loss, uniform=base, top1=one, top4=four)

    def report(bucket):
        return dict(n=bucket['n'], relative_gain=1 - bucket['nll'] / bucket['uniform'],
                    **{k: bucket[k] / bucket['n'] for k in ('uniform', 'nll', 'top1', 'top4')})

    return dict(**report(totals), masked=totals['masked'],
                value_nll=totals['value']/totals['value_count'],
                placement_value_nll=totals['placement_value']/totals['placement_value_count'],
                decisions={k: report(v) for k, v in groups.items()})


def weighted_policy(logits, target, weights):
    # Masked rows contribute neither loss nor denominator weight.
    valid_weights = weights * target.ne(-100)
    ce = torch.nn.functional.cross_entropy(logits, target, reduction='none')
    return (ce * valid_weights).sum() / valid_weights.sum().clamp_min(1)


def comparison(control, logs, arm, cfg):
    old = control['epochs'][-1]['metrics']
    new = logs[-1]['metrics']
    if [r['train_rows'] for r in control['epochs']] != [r['train_rows'] for r in logs]:
        raise ValueError('unpaired training rows')
    changes = {}
    for source in ('greedy', 't13'):
        a, b = old[source], new[source]
        if (a['n'], a['masked'], a['uniform']) != (b['n'], b['masked'], b['uniform']):
            raise ValueError('unpaired evaluation rows')
        changes[source] = b['nll'] / a['nll'] - 1
    return dict(relative_nll_change=changes, passed=(
        new['greedy']['nll'] <= old['greedy']['nll'] * (1 - arm['minimum_greedy_reduction'])
        and new['t13']['nll'] <= old['t13']['nll'] * (1 + arm['maximum_t13_regression'])
        and all(m['relative_gain'] >= cfg['minimum_relative_nll_gain'] for m in new.values())))


def train(root, config, out, device, control_dir=None):
    start = time.monotonic()
    revision = source_revision()
    if BACKEND != 'cython' or revision['dirty']:
        raise ValueError('requires a clean Cython checkout')
    cfg = json.loads(config.read_bytes())
    scale = cfg == json.loads(Path('experiments/joint-172-scale.json').read_bytes())
    if scale and control_dir is not None:
        raise ValueError('pilot comparison requires original pilot caches')
    if not scale and cfg != json.loads(Path('experiments/joint-172-dev.json').read_bytes()):
        raise ValueError('unexpected DEV configuration')
    torch.manual_seed(cfg['seed'])
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        archives, hashes, roles = inventory(root, cfg, stack)
        arm = None
        if control_dir is not None:
            arm = json.loads(Path('experiments/joint-172-weight.json').read_bytes())
            control_sha = sha256(control_dir / 'DONE.json')
            control = json.loads((control_dir / 'DONE.json').read_bytes())
            if (control['revision'] != dict(head=arm['control_revision'], dirty=False)
                    or control['device'] != device or control['inputs'] != hashes or control['config'] != cfg
                    or control['roles'] != json.loads(json.dumps(roles))
                    or [e['epoch'] for e in control['epochs']] != list(range(1, cfg['epochs'] + 1))
                    or any(sha256(control_dir / f"epoch-{e['epoch']}.pt") != e['sha256']
                           for e in control['epochs'])):
                raise ValueError('incompatible control fit')
        model = JointModel(board_layout(), width=cfg['width']).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'])
        logs = []
        for epoch in range(1, cfg['epochs'] + 1):
            model.train()
            count = 0
            began = time.monotonic()
            for i, rows in enumerate(batches(roles['train'], archives, cfg, epoch, weighted=arm is not None)):
                if arm is not None:
                    weights = torch.tensor([arm['policy_source_weights'][r[-1]] for r in rows], device=device)
                    rows = [r[:-1] for r in rows]
                x, y = tensors(rows, device)
                optimizer.zero_grad(set_to_none=True)
                prediction = model(*x)
                losses = joint_losses(prediction, y)
                if arm is not None:
                    losses['policy'] = weighted_policy(prediction['policy'], y['policy'], weights)
                loss = sum(cfg['weights'][k] * v for k, v in losses.items())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                count += len(rows)
                if i % 100 == 0:
                    print(epoch, i, loss.item(), count / (time.monotonic() - began), flush=True)
            if device == 'mps':
                torch.mps.synchronize()
            elapsed = time.monotonic() - began
            path = out / f'epoch-{epoch}.pt'
            publish(path, lambda p: torch.save(dict(schema='joint-172-v1', width=cfg['width'],
                                                    state_dict=model.state_dict()), p))
            metrics = {}
            for source in sorted(set(name.split('-')[0] for name in archives)):
                group = [(name, seed) for name, seed in roles['dev'] if name.startswith(source + '-')]
                metrics[source] = evaluate(model, group, archives, cfg, device)
            log = dict(epoch=epoch, train_rows=count, train_s=elapsed, metrics=metrics, sha256=sha256(path))
            print(json.dumps(log, allow_nan=False), flush=True)
            logs.append(log)
        for name, digest in hashes.items():
            folder = root / name
            seal = folder / 'DONE.json'
            if sha256(seal) != digest or sha256(folder / 'games.zip') != json.loads(seal.read_bytes())['archive_sha256']:
                raise ValueError('cache changed during fit')
        if source_revision() != revision:
            raise ValueError('source changed during fit')
        done = dict(config=cfg, revision=revision, inputs=hashes, roles=roles, epochs=logs,
                    device=device, elapsed_s=time.monotonic()-start, max_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    passed=all(m['relative_gain'] >= cfg['minimum_relative_nll_gain'] for m in metrics.values()))
        if arm is not None:
            if sha256(control_dir / 'DONE.json') != control_sha:
                raise ValueError('changed control receipt')
            result = comparison(control, logs, arm, cfg)
            done.update(arm=arm, comparison=result, passed=result['passed'],
                        control_sha256=control_sha)
        publish(out / 'DONE.json', lambda p: p.write_text(json.dumps(done, allow_nan=False)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('config', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--device', choices=['cpu', 'mps'], required=True)
    parser.add_argument('--weight-against', type=Path)
    args = parser.parse_args()
    train(args.root, args.config, args.out, args.device, args.weight_against)
