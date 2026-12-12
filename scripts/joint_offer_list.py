"""Does factoring trade intent improve exact four-action coverage on unseen games?"""
import argparse
from contextlib import ExitStack
from itertools import islice
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from catan_ai.engine import BACKEND
from scripts.artifact_guard import publish, sha256
from scripts.joint_fit import inventory, tensors
from scripts.joint_intent import OFFER, Intent, features, rows
from scripts.joint_model import JointModel
from scripts.joint_routing import scale_identity
from scripts.t13_policy_data import board_layout
from tools.openhex.arena import source_revision


def factor(scores, offers, legal, intent):
    """Allocate gate probability to offers, preserving conditional policy rankings."""
    if not ((offers & legal).any(1) & (~offers & legal).any(1)).all():
        raise ValueError('expected mixed menus')
    result = torch.full_like(scores, -torch.inf)
    for family, logits in ((offers, intent), (~offers, -intent)):
        mask = family & legal
        conditional = scores.masked_fill(~mask, -torch.inf).log_softmax(1)
        result = torch.where(mask, conditional + F.logsigmoid(logits)[:, None], result)
    return result


@torch.no_grad()
def measure(entries, archives, model, gate):
    stream = rows(entries, archives)
    ids = np.array(sorted(s for _, s in entries))
    totals = np.zeros((len(ids), 7), dtype=np.int64)
    while batch := list(islice(stream, 128)):
        seeds, examples = zip(*batch)
        (graph, history, actions, legal), labels = tensors(examples, 'cpu')
        tokens = model.encode(graph, history)
        scores = model.policy_logits(tokens, actions, legal)
        x, _, _ = features(graph, tokens, actions, legal, scores)
        offers = actions[..., 1].eq(OFFER)
        revised = factor(scores, offers, legal, gate(x))
        target = labels['policy'][:, None]
        truth = offers.gather(1, target).squeeze(1)
        columns = [truth, ~truth]
        for logits in (scores.masked_fill(~legal, -torch.inf), revised):
            if not torch.isfinite(logits[legal]).all():
                raise ValueError('nonfinite score')
            picks = logits.argsort(dim=1, descending=True, stable=True)[:, :4]
            hit = picks.eq(target).any(1)
            columns.extend([hit & truth, hit & ~truth])
        columns.append((offers & legal).gather(1, picks).any(1))
        np.add.at(totals, np.searchsorted(ids, seeds), torch.stack(columns, 1).numpy())
    return {int(seed): row.tolist() for seed, row in zip(ids, totals, strict=True)}


def summarize(games, cfg):
    data = np.array(list(games.values()))
    rng = np.random.default_rng(cfg['seed'])
    weights = rng.multinomial(len(data), np.full(len(data), 1/len(data)), cfg['bootstrap'])
    samples = np.vstack([data.sum(0), weights @ data])
    metrics = {}
    passed = True
    for key, indices in [('offer', [0]), ('ordinary', [1]), ('total', [0, 1])]:
        n, old, new = (samples[:, np.add(indices, i)].sum(1) for i in (0, 2, 4))
        if np.any(n == 0):
            raise ValueError('missing class')
        interval = np.quantile(((new-old)/n)[1:], [.025, .975]).tolist()
        metrics[key] = dict(n=int(n[0]), flat=old[0]/n[0], factored=new[0]/n[0], gain_ci95=interval)
        passed &= interval[0] > cfg[f'minimum_{key}_gain']
    return dict(**metrics, menus_with_offer=int(samples[0, 6]), passed=passed)


def run(root, fit, intent, out):
    start = time.monotonic()
    revision = source_revision()
    if revision['dirty'] or BACKEND != 'cython':
        raise ValueError('requires clean Cython')
    cfg = json.loads(Path('experiments/joint-172-offer-list.json').read_bytes())
    base = json.loads(Path('experiments/joint-172-scale.json').read_bytes())
    torch.manual_seed(cfg['seed'])
    torch.set_num_threads(1)
    identity = scale_identity(fit, root, cfg)
    report = json.loads((intent/'DONE.json').read_bytes())
    if (sha256(intent/'DONE.json') != cfg['intent_sha256'] or report['identity'] != identity
            or report['gate_sha256'] != sha256(intent/'gate.pt')):
        raise ValueError('changed calibration')
    payload = torch.load(intent/'gate.pt', map_location='cpu', weights_only=True)
    gate = Intent(payload['size'])
    gate.load_state_dict(payload['state_dict'])
    model = JointModel(board_layout(), width=base['width'])
    checkpoint = fit / f"epoch-{base['epochs']}.pt"
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['state_dict'])
    seen = {s for role in json.loads((fit/'DONE.json').read_bytes())['roles'].values() for _, s in role}
    seen.update(s for _, s in report['train'])
    out.mkdir(parents=True, exist_ok=False)
    outcomes, metrics = {}, {}
    with ExitStack() as stack:
        archives, hashes, roles = inventory(root, cfg, stack)
        if hashes != cfg['seal_sha256'] or any(s in seen for _, s in roles['dev']):
            raise ValueError('changed or overlapping DEV games')
        for source in ('greedy', 'milestone'):
            entries = [e for e in roles['dev'] if e[0].startswith(source+'-')]
            outcomes[source] = measure(entries, archives, model.eval(), gate.eval())
            metrics[source] = summarize(outcomes[source], cfg)
            print(source, metrics[source], flush=True)
    with ExitStack() as stack:
        if (inventory(root, cfg, stack)[1] != hashes or source_revision() != revision
                or scale_identity(fit, root, cfg) != identity or sha256(intent/'gate.pt') != report['gate_sha256']
                or sha256(intent/'DONE.json') != cfg['intent_sha256']):
            raise ValueError('changed inputs')
    result = dict(config=cfg, revision=revision, identity=identity, backend=BACKEND, truncated_seeds=[],
                  columns=['offers', 'ordinary', 'flat_offer', 'flat_ordinary', 'factored_offer',
                           'factored_ordinary', 'factored_has_offer'],
                  outcomes=outcomes, metrics=metrics, passed=all(m['passed'] for m in metrics.values()),
                  elapsed_s=time.monotonic()-start)
    publish(out/'DONE.json', lambda p: p.write_text(json.dumps(result, allow_nan=False)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('root', 'fit', 'intent', 'out'):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
