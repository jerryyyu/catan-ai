"""Separate legal action-kind probability from exact action selection on internal DEV."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
import time

import torch

from catan_ai.engine import BACKEND
from catan_ai.unified_graph_features import PHASES
from scripts.artifact_guard import publish, sha256
from scripts.joint_fit import inventory, tensors, batches
from scripts.joint_inputs import KINDS
from scripts.joint_model import JointModel
from scripts.t13_policy_data import board_layout
from tools.openhex.arena import source_revision


def breakdown(logits, kinds, mask, target):
    """Only rows with a real choice and a supervised policy target are passed here."""
    logits = logits.masked_fill(~mask, -torch.inf)
    truth = kinds.gather(1, target[:, None])
    family = kinds.eq(truth) & mask
    best = logits.argmax(1)
    mass = logits.new_zeros((len(target), len(KINDS)))
    mass.scatter_add_(1, kinds, logits.softmax(-1))
    within = logits.masked_fill(~family, -torch.inf).argmax(1)
    return dict(exact=best.eq(target), best_kind=kinds.gather(1, best[:, None]).eq(truth).flatten(),
                mass_kind=mass.argmax(1).eq(truth.flatten()), within=within.eq(target),
                uniform_within=1 / family.sum(1), options=family.sum(1),
                probability=mass.gather(1, truth).flatten(),
                offer_probability=mass[:, KINDS.index('offer_trade')])


@torch.no_grad()
def audit(cache, fit, epoch, out):
    start = time.monotonic()
    source = source_revision()
    if BACKEND != 'cython' or source['dirty']:
        raise ValueError('clean Cython checkout required')
    cfg = json.loads(Path('experiments/joint-172-dev.json').read_bytes())
    receipt = json.loads((fit / 'DONE.json').read_bytes())
    if receipt['config'] != cfg or epoch not in range(1, cfg['epochs'] + 1):
        raise ValueError('invalid fit declaration or epoch')
    checkpoint = fit / f'epoch-{epoch}.pt'
    expected = receipt['epochs'][epoch-1]
    if expected['epoch'] != epoch or sha256(checkpoint) != expected['sha256']:
        raise ValueError('checkpoint mismatch')
    torch.set_num_threads(1)
    torch.manual_seed(cfg['seed'])
    model = JointModel(board_layout(), width=cfg['width']).eval()
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu')['state_dict'])
    summaries = {}
    with ExitStack() as stack:
        archives, hashes, roles = inventory(cache, cfg, stack)
        if receipt['inputs'] != hashes or receipt['roles'] != json.loads(json.dumps(roles)):
            raise ValueError('DEV partition differs from fit')
        for name in archives:
            totals = defaultdict(Counter)
            entries = [(s, k) for s, k in roles['dev'] if s == name]
            for rows in batches(entries, archives, cfg, 0):
                x, y = tensors(rows, 'cpu')
                valid = y['policy'] >= 0
                if not valid.any():
                    continue
                graph, history, actions, mask = (a[valid] for a in x)
                target = y['policy'][valid]
                logits = model.policy_logits(model.encode(graph, history), actions, mask)
                kinds = actions[:, :, 1]
                stats = breakdown(logits, kinds, mask, target)
                phases = graph[:, -1, :len(PHASES)].argmax(-1).tolist()
                chosen = kinds.gather(1, target[:, None]).flatten().tolist()
                for phase, kind, values in zip(phases, chosen, zip(*(s.tolist() for s in stats.values())), strict=True):
                    key = PHASES[phase] + '/' + KINDS[kind]
                    totals[key].update(n=1, **dict(zip(stats, values)))
            if sum(t['n'] for t in totals.values()) != expected['metrics'][name.split('-')[0]]['n']:
                raise ValueError('DEV label count mismatch')
            summaries[name] = {k: dict(n=v['n'], **{m: x/v['n'] for m, x in v.items() if m != 'n'})
                               for k, v in totals.items()}
    report = dict(source=source, config=cfg, fit_sha256=sha256(fit / 'DONE.json'), checkpoint=expected['sha256'],
                  epoch=epoch, summaries=summaries, elapsed_s=time.monotonic()-start)
    publish(out, lambda p: p.write_text(json.dumps(report, indent=2, allow_nan=False)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('fit', type=Path)
    parser.add_argument('epoch', type=int)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    audit(args.cache, args.fit, args.epoch, args.out)
