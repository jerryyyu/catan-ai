"""One additional pass on an expanded, pinned corpus with corrected public trade labels."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import io
import json
from pathlib import Path
import resource
import time

import torch

from catan_ai.engine import BACKEND
from scripts.artifact_guard import publish, sha256
from scripts.joint_fit import batches, evaluate, inventory, tensors
from scripts.joint_inputs import KINDS
from scripts.joint_model import JointModel, joint_losses
from scripts.joint_panels import recipe, verify
from scripts.t13_policy_data import board_layout
from tools.openhex.arena import source_revision


def check_lineage(old_root, root, old, cfg):
    if (old['dev_modulus'], old['dev_residue']) != (cfg['dev_modulus'], cfg['dev_residue']):
        raise ValueError('changed DEV split')
    if not set(old['inputs']) < set(cfg['inputs']):
        raise ValueError('missing prior games')
    for name in old['inputs']:
        if old['seed_sha256'][name] != cfg['seed_sha256'][name]:
            raise ValueError('changed prior seed order')
        if old['seal_sha256'][name] == cfg['seal_sha256'][name]:
            continue
        if not name.startswith('public-'):
            raise ValueError('unexpected replacement')
        a, b = [json.loads((folder/name/'DONE.json').read_bytes()) for folder in (old_root, root)]
        def games(meta):
            return [(row['seed'], row['game_id'], row['winner']) for row in meta['outcomes']]
        if (games(a) != games(b) or a['excluded'] != b['excluded'] or a['input_sha256'] != b['input_sha256']
                or b['revision'] != dict(head=cfg['counter_revision'], dirty=False)):
            raise ValueError('public replacement changed game identity')


def panels(entries, old):
    groups = defaultdict(list)
    for name, seed in entries:
        source = name.split('-')[0]
        prefix = 'prior' if name in old['inputs'] else 'added'
        groups[f'{prefix}/{source}'].append((name, seed))
    return groups


def compare(before, after, cfg):
    if set(before) != set(after) or not before:
        raise ValueError('unmatched panels')
    gains = {}
    for panel, a in before.items():
        b = after[panel]
        if not a['n'] or any(a[k] != b[k] for k in ('n', 'masked', 'uniform')):
            raise ValueError('unmatched policy targets')
        gains[panel] = 1-b['nll']/a['nll']

    def combined(prefix):
        names = [k for k in before if k.startswith(prefix+'/')]
        def loss(metrics):
            return sum(metrics[k]['n']*metrics[k]['nll'] for k in names)
        return 1-loss(after)/loss(before)
    added = combined('added')
    prior = combined('prior')
    # Guard both winner heads on the added sources, giving each source equal weight.
    added_keys = [k for k in before if k.startswith('added/')]
    value = {field: 1 - sum(after[k][field] for k in added_keys)/sum(before[k][field] for k in added_keys)
             for field in ('value_nll', 'placement_value_nll')}
    passed = (min(value.values()) >= -cfg['max_regression'] and added >= cfg['minimum_gain'] and prior >= -cfg['max_regression']
              and min(gains['prior/greedy'], gains['added/greedy']) >= -cfg['max_regression']
              and all(m['relative_gain'] >= cfg['minimum_relative_nll_gain'] for m in after.values()))
    return dict(added_value_gains=value, added_gain=added, prior_gain=prior, gains=gains, passed=passed)


class ResponseAudit:
    """Calibration on supervised public menus with an actual counter option."""
    def __init__(self):
        self.rows = []

    def __call__(self, actions, legal, logits, target):
        kinds = actions[:, :, 1]
        counters = (kinds == KINDS.index('offer_trade')) & legal
        rejects = (kinds == KINDS.index('reject_trade')) & legal
        valid = counters.any(1) & rejects.any(1)
        if not valid.any():
            return
        prob = logits[valid].softmax(1)
        for name, mask in [('counter', counters), ('accept', (kinds == KINDS.index('accept_trade')) & legal)]:
            chosen = mask[valid].gather(1, target[valid, None]).flatten()
            mass = (mask[valid]*prob).sum(1)
            self.rows.append((name, mass, chosen))

    def report(self):
        result = {}
        for name in ('counter', 'accept'):
            p = torch.cat([p for k, p, y in self.rows if k == name]).double()
            y = torch.cat([y for k, p, y in self.rows if k == name]).double()
            result[name] = dict(n=len(p), actual=y.mean().item(), predicted=p.mean().item(),
                                brier=(p-y).square().mean().item())
        return result


def run(root, old_root, scale, expand, six, out):
    def parent(stack):
        identity = verify(old_root, scale, expand, six, stack)[2]
        check_lineage(old_root, root, recipe('six'), recipe('continue'))
        return identity

    fit_epoch(root, recipe('continue'), recipe('six'), parent, six/'epoch-2.pt', out)


def fit_epoch(root, cfg, old, parent, checkpoint, out):
    start = time.monotonic()
    revision = source_revision()
    if revision['dirty'] or BACKEND != 'cython' or not torch.backends.mps.is_available():
        raise ValueError('requires clean Cython and MPS')
    torch.set_num_threads(1)
    torch.manual_seed(cfg['seed'])
    out.mkdir(exist_ok=False, parents=True)
    with ExitStack() as stack:
        identity = parent(stack)
        archives, hashes, roles = inventory(root, cfg, stack)
        groups = panels(roles['dev'], old)
        model = JointModel(board_layout(), width=cfg['width']).to('mps')
        raw = checkpoint.read_bytes()
        if hashlib.sha256(raw).hexdigest() != identity['checkpoint']:
            raise ValueError('changed parent weights')
        model.load_state_dict(torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)['state_dict'])

        def measure():
            metrics = {}
            for key, entries in sorted(groups.items()):
                audit = ResponseAudit() if key == 'prior/public' else None
                metrics[key] = evaluate(model, entries, archives, cfg, 'mps', audit=audit)
                if audit:
                    metrics[key]['responses'] = audit.report()
                print(key, metrics[key]['n'], metrics[key]['nll'], flush=True)
            return metrics

        before = measure()
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'])
        began = time.monotonic()
        count = 0
        for i, rows in enumerate(batches(roles['train'], archives, cfg, 1)):
            x, y = tensors(rows, 'mps')
            optimizer.zero_grad(set_to_none=True)
            losses = joint_losses(model(*x), y)
            loss = sum(cfg['weights'][k]*v for k, v in losses.items())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            count += len(rows)
            if i % 100 == 0:
                print(i, loss.item(), count/(time.monotonic()-began), flush=True)
        torch.mps.synchronize()
        elapsed = time.monotonic()-began
        path = out/'epoch-1.pt'
        publish(path, lambda p: torch.save(dict(schema='joint-172-v1', width=cfg['width'],
                                               state_dict=model.state_dict()), p))
        digest = sha256(path)
        after = measure()
    with ExitStack() as stack:
        if (inventory(root, cfg, stack)[1] != hashes or parent(stack) != identity
                or source_revision() != revision or sha256(path) != digest):
            raise ValueError('changed inputs or output')
    result = compare(before, after, cfg)
    epoch = dict(epoch=1, train_rows=count, train_s=elapsed, sha256=digest, metrics=after)
    done = dict(config=cfg, revision=revision, backend=BACKEND, device='mps', parent=identity,
                inputs=hashes, roles=roles, epochs=[epoch], baseline=before, elapsed_s=time.monotonic()-start,
                max_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, **result)
    publish(out/'DONE.json', lambda p: p.write_text(json.dumps(done, allow_nan=False)))
    print(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('root', 'old_root', 'scale', 'expand', 'six', 'out'):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
