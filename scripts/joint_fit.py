"""Joint training from verified replay caches with per-game DEV separation."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
import io
import json
import os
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
from scripts.joint_proposal import ProposalModel, compare_gate, proposal_counts, rates
from scripts.t13_policy_data import board_layout
from tools.openhex.arena import source_revision


def _identity(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class _Shard(io.RawIOBase):
    """Keep ZipFile's parsed directory, but no idle descriptors across inventories."""

    def __init__(self, path):
        self.path = path
        self.identity = _identity(path.stat())
        self.position = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=os.SEEK_SET):
        base = {os.SEEK_SET: 0, os.SEEK_CUR: self.position, os.SEEK_END: self.identity[2]}
        if whence not in base:
            raise ValueError('invalid whence')
        if base[whence] + offset < 0:
            raise OSError('negative seek')
        self.position = base[whence] + offset
        return self.position

    def read(self, size=-1):
        with self.path.open('rb', buffering=0) as stream:
            if _identity(os.fstat(stream.fileno())) != self.identity:
                raise ValueError(f'cache archive changed: {self.path}')
            stream.seek(self.position)
            data = stream.read(size)
            self.position += len(data)
            return data


def inventory(root, cfg, stack):
    archives, hashes, roles = {}, {}, {'train': [], 'dev': []}
    seen = set()
    # Continuation shards can come from separate, audited cache producers.
    # Bind the complete set by shard without relaxing existing per-source pins.
    mixed = 'shard_revisions' in cfg
    if mixed:
        names = set(cfg['inputs'])
        if ('cache_revisions' in cfg or 'cache_revision' in cfg or not names
                or len(names) != len(cfg['inputs'])
                or any(set(cfg.get(k, {})) != names for k in
                       ('shard_revisions', 'seal_sha256', 'seed_sha256', 'source_sha256'))):
            raise ValueError('ambiguous or incomplete shard pins')
    for name in cfg['inputs']:
        folder = root / name
        seal = folder / 'DONE.json'
        hashes[name] = sha256(seal)
        if 'seal_sha256' in cfg and hashes[name] != cfg['seal_sha256'][name]:
            raise ValueError('cache seal changed')
        data = json.loads(seal.read_bytes())
        path = folder / 'games.zip'
        shard = stack.enter_context(_Shard(path))
        if mixed:
            head = cfg['shard_revisions'][name]
            if not isinstance(head, str) or len(head) != 40 or any(c not in '0123456789abcdef' for c in head):
                raise ValueError(f'invalid shard revision {name}')
        elif 'cache_revisions' in cfg:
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
        archive = archives[name] = stack.enter_context(ZipFile(shard))
        seeds = [r['seed'] for r in data['outcomes']]
        if mixed or 'cache_revisions' in cfg:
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


def select(data, cfg, rng, cycle=None):
    labels = data['labels']
    chosen = set(rng.sample(range(len(labels)), min(len(labels), cfg['uniform_value_rows'])))
    valid = np.flatnonzero(labels[:, 0] >= 0)
    routes = data['actions'][data['offsets'][valid] + labels[valid, 0], 5]
    groups = [valid[routes == i] for i in range(len(HEADS))]
    groups.append(np.flatnonzero(labels[:, 2] >= 0))
    for group, cap in zip(groups, [*cfg['samples_per_route'], cfg['placement_afterstates']], strict=True):
        if cycle is None:
            chosen.update(rng.sample(group.tolist(), min(len(group), cap)))
        elif len(group):
            # The same per-game permutation across epochs. Wrap only after
            # exhausting the group. Uniform value draws remain independent.
            permutation, epoch = cycle
            order = group.tolist()
            permutation.shuffle(order)
            start = (epoch - 1) * cap
            chosen.update(order[(start + i) % len(order)] for i in range(min(cap, len(order))))
    return sorted(chosen)


def sample_game(raw, cfg, rng, cycle=None):
    """Fold XOR changes directly into sampled positions, keeping full action offsets."""
    with np.load(io.BytesIO(raw), allow_pickle=False) as game:
        data = {k: game[k] for k in ('actions', 'offsets', 'labels', 'history', 'belief')}
        indices = select(data, cfg, rng, cycle)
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
            cycle = None
            if 'fit_revision' in cfg:
                cycle = (random.Random(f"{cfg['seed']}/{seed}"), epoch)
            data, indices, graphs = sample_game(raw, cfg, rng, cycle)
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
def evaluate(model, entries, archives, cfg, device, *, audit=None):
    model.eval()
    totals = Counter()
    groups = defaultdict(Counter)
    offers = Counter()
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
        if audit is not None:
            audit(x[2].cpu()[valid], x[3].cpu()[valid], logits, target)
        offers.update(proposal_counts(logits, x[2][:, :, 1].cpu()[valid], x[3].cpu()[valid], target))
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

    return dict(**report(totals), proposals=rates(offers) if 0 < offers['positives'] < offers['n'] else None, masked=totals['masked'],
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


def expansion_gate(parent, metrics, cfg):
    changes = {}
    for source in ('greedy', 'milestone', 't13'):
        old, new = parent['epochs'][-1]['metrics'][source], metrics[source]
        if any(old[k] != new[k] for k in ('n', 'masked', 'uniform')):
            raise ValueError('changed paired DEV rows')
        changes[source] = 1 - new['nll'] / old['nll']
    passed = (min(changes['greedy'], changes['milestone']) >= cfg['minimum_greedy_gain']
              and changes['t13'] >= -cfg['maximum_t13_regression']
              and all(m['relative_gain'] >= cfg['minimum_relative_nll_gain'] for m in metrics.values()))
    return dict(paired_relative_gain=changes, passed=passed)


PANELS = {'greedy', 'milestone', 't13', 'greedy_extra', 'milestone_extra', 't13_extra', 't14', 'public'}
NEW_PANELS = {s + '_new' for s in ('greedy', 'milestone', 't13', 't14', 'public', 't10')}


def matched_reference(folder, recipe, cfg, roles, identity):
    seal = folder / 'DONE.json'
    digest = sha256(seal)
    ref = json.loads(seal.read_bytes())
    expected = {k: [list(row) for row in rows if row[0] in recipe['inputs']] for k, rows in roles.items()}
    epochs = ref['epochs']
    if (ref['revision'] != dict(head=cfg['reference_revision'], dirty=False)
            or ref['device'] != 'mps' or ref['parent'] != identity or ref['config'] != recipe
            or ref['inputs'] != {n: cfg['seal_sha256'][n] for n in recipe['inputs']}
            or ref['roles'] != expected or set(epochs[-1]['metrics']) != PANELS
            or [e['epoch'] for e in epochs] != list(range(1, recipe['epochs'] + 1))
            or any(sha256(folder / f"epoch-{e['epoch']}.pt") != e['sha256'] for e in epochs)
            or sha256(seal) != digest):
        raise ValueError('incompatible five-source reference')
    return digest, epochs[-1]['metrics']


def panel_gain(reference, metrics):
    old = new = 0.
    for key in sorted(PANELS):
        a, b = reference[key], metrics[key]
        if a['n'] <= 0 or any(a[k] != b[k] for k in ('n', 'masked', 'uniform')):
            raise ValueError('changed reference DEV panel')
        old += a['n'] * a['nll']
        new += b['n'] * b['nll']
    return 1 - new / old


def train(root, config, out, device, control_dir=None, parent_dir=None, reference_dir=None, *, proposal=False):
    start = time.monotonic()
    revision = source_revision()
    if BACKEND != 'cython' or revision['dirty']:
        raise ValueError('requires a clean Cython checkout')
    cfg = json.loads(config.read_bytes())
    scale = cfg == json.loads(Path('experiments/joint-172-scale.json').read_bytes())
    recipe = json.loads(Path('experiments/joint-172-expand.json').read_bytes())
    six = cfg == json.loads(Path('experiments/joint-172-six.json').read_bytes())
    if six != (reference_dir is not None):
        raise ValueError('six-source comparison requires the five-source reference')
    expanded = six or cfg == recipe
    if expanded != (parent_dir is not None) or (expanded and device != 'mps'):
        raise ValueError('expansion requires the pinned MPS parent')
    if (scale or expanded) and control_dir is not None:
        raise ValueError('pilot comparison requires original pilot caches')
    if not scale and not expanded and cfg != json.loads(Path('experiments/joint-172-dev.json').read_bytes()):
        raise ValueError('unexpected DEV configuration')
    torch.manual_seed(cfg['seed'])
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        archives, hashes, roles = inventory(root, cfg, stack)
        if proposal and control_dir is None:
            raise ValueError('proposal arm requires a matched control')
        arm = None
        if control_dir is not None:
            tag = 'proposal' if proposal else 'weight'
            arm = json.loads(Path(f'experiments/joint-172-{tag}.json').read_bytes())
            control_sha = sha256(control_dir / 'DONE.json')
            control = json.loads((control_dir / 'DONE.json').read_bytes())
            if proposal and control_sha != arm['control_sha256']:
                raise ValueError('unexpected proposal control')
            if (control['revision'] != dict(head=arm['control_revision'], dirty=False)
                    or control['device'] != device or control['inputs'] != hashes or control['config'] != cfg
                    or control['roles'] != json.loads(json.dumps(roles))
                    or [e['epoch'] for e in control['epochs']] != list(range(1, cfg['epochs'] + 1))
                    or any(sha256(control_dir / f"epoch-{e['epoch']}.pt") != e['sha256']
                           for e in control['epochs'])):
                raise ValueError('incompatible control fit')
        weighted = arm is not None and not proposal
        model_type = ProposalModel if proposal else JointModel
        model = model_type(board_layout(), width=cfg['width']).to(device)
        schema = 'joint-172-proposal-v1' if proposal else 'joint-172-v1'
        if proposal:
            baseline = JointModel(board_layout(), width=cfg['width'])
            path = control_dir / f"epoch-{cfg['epochs']}.pt"
            baseline.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['state_dict'])
            entries = [(s, k) for s, k in roles['dev'] if s.startswith('greedy-')]
            flat = evaluate(baseline.to(device), entries, archives, cfg, device)
            if abs(flat['nll'] - control['epochs'][-1]['metrics']['greedy']['nll']) > 1e-4:
                raise ValueError('failed to reproduce flat control')
            del baseline
        groups = defaultdict(list)
        if expanded:
            from scripts.joint_routing import scale_identity
            identity = scale_identity(parent_dir, root, cfg)
            parent = json.loads((parent_dir / 'DONE.json').read_bytes())
            for role in roles:
                if parent['roles'][role] != [list(e) for e in roles[role] if e[0] in parent['inputs']]:
                    raise ValueError('changed parent split')
            checkpoint = parent_dir / f"epoch-{len(parent['epochs'])}.pt"
            raw = checkpoint.read_bytes()
            if hashlib.sha256(raw).hexdigest() != identity['checkpoint']:
                raise ValueError('changed parent checkpoint')
            model.load_state_dict(torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)['state_dict'])
        if six:
            reference_hash, baseline = matched_reference(reference_dir, recipe, cfg, roles, identity)
        for name, seed in roles['dev']:
            source = name.split('-')[0]
            if six and name not in recipe['inputs']:
                source += '_new'
            elif expanded and name not in parent['inputs'] and source in parent['epochs'][-1]['metrics']:
                source += '_extra'
            groups[source].append((name, seed))
        if expanded and set(groups) != (PANELS | NEW_PANELS if six else PANELS):
            raise ValueError('incomplete DEV groups')
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'])
        logs = []
        for epoch in range(1, cfg['epochs'] + 1):
            model.train()
            count = 0
            began = time.monotonic()
            for i, rows in enumerate(batches(roles['train'], archives, cfg, epoch, weighted=weighted)):
                if weighted:
                    weights = torch.tensor([arm['policy_source_weights'][r[-1]] for r in rows], device=device)
                    rows = [r[:-1] for r in rows]
                x, y = tensors(rows, device)
                optimizer.zero_grad(set_to_none=True)
                prediction = model(*x)
                losses = joint_losses(prediction, y)
                if weighted:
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
            publish(path, lambda p: torch.save(dict(schema=schema, width=cfg['width'],
                                                    state_dict=model.state_dict()), p))
            metrics = {}
            if not expanded or epoch == cfg['epochs']:
                for source, group in sorted(groups.items()):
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
        if expanded:
            if identity != scale_identity(parent_dir, root, cfg):
                raise ValueError('parent changed during fit')
            done.update(parent=identity, **expansion_gate(parent, metrics, cfg))
            if six:
                if matched_reference(reference_dir, recipe, cfg, roles, identity)[0] != reference_hash:
                    raise ValueError('changed reference during fit')
                gain = panel_gain(baseline, metrics)
                done.update(reference_sha256=reference_hash, panel_gain=gain,
                            passed=done['passed'] and gain >= cfg['minimum_panel_gain'])
        if arm is not None:
            if sha256(control_dir / 'DONE.json') != control_sha:
                raise ValueError('changed control receipt')
            result = comparison(control, logs, arm, cfg)
            if proposal:
                result['flat_proposals'] = flat['proposals']
                result['gate_passed'] = compare_gate(flat['proposals'], metrics['greedy']['proposals'], arm)
                result['passed'] = result['passed'] and result['gate_passed']
            done.update(arm=arm, comparison=result, passed=result['passed'],
                        control_sha256=control_sha)
        publish(out / 'DONE.json', lambda p: p.write_text(json.dumps(done, allow_nan=False)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('config', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--device', choices=['cpu', 'mps'], required=True)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument('--weight-against', type=Path)
    variants.add_argument('--proposal-against', type=Path)
    parser.add_argument('--expand-from', type=Path)
    parser.add_argument('--reference', type=Path)
    args = parser.parse_args()
    train(args.root, args.config, args.out, args.device, args.weight_against or args.proposal_against,
          args.expand_from, args.reference, proposal=args.proposal_against is not None)
