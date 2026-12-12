"""Trade reply imitation and calibration by source, excluding forced rejections."""

import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import time

import numpy as np
import torch

from catan_ai.engine import BACKEND
from catan_ai.unified_graph_features import GLOBAL, PHASES
from scripts.artifact_guard import publish, refuse_existing
from scripts.joint_cache import unpack
from scripts.joint_fit import inventory, tensors
from scripts.joint_inputs import HEADS, KINDS
from scripts.joint_model import JointModel
from scripts.joint_routing import scale_identity
from scripts.t13_policy_data import board_layout
from tools.openhex.arena import source_revision

ACCEPT = KINDS.index('accept_trade')
REJECT = KINDS.index('reject_trade')


def replies(data):
    labels = data['labels'][:, 0]
    valid = np.flatnonzero(labels >= 0)
    chosen = data['actions'][data['offsets'][valid] + labels[valid]]
    selected = valid[chosen[:, 5] == HEADS.index('response')]
    lo = data['offsets'][selected]
    if np.any(data['offsets'][selected + 1] - lo != 2):
        raise ValueError('nonbinary reply menu')
    kinds = data['actions'][lo[:, None] + np.arange(2), 1]
    if not np.all(np.sort(kinds, axis=1) == sorted((ACCEPT, REJECT))):
        raise ValueError('invalid reply options')
    return selected, kinds[np.arange(len(selected)), labels[selected]] == ACCEPT


def training_prior(entries, archives):
    shapes = {}
    yes = total = 0
    for _, shape, accepted, _ in reply_rows(entries, archives):
        shapes.setdefault(shape, Counter()).update(yes=int(accepted), n=1)
        yes += int(accepted)
        total += 1
    return dict(accepted=yes, n=total, rate=yes / total,
                by_shape={k: v['yes']/v['n'] for k, v in shapes.items()}, counts=shapes)


def reply_rows(entries, archives):
    for name, seed in entries:
        data = unpack(archives[name].read(str(seed)))
        indices, truth = replies(data)
        for i, accepted in zip(indices, truth, strict=True):
            start, end = data['offsets'][i:i + 2]
            graph = data['graph'][i]
            root = graph[GLOBAL]
            if root[PHASES.index('trade_response')] != 1 or root[14] != 1:
                raise ValueError('missing standing offer')
            give, ask = np.rint(root[23:33].reshape(2, 5).sum(1) * 5).astype(int)
            if min(give, ask) <= 0:
                raise ValueError('empty offer')
            yield seed, f'{give}:{ask}', bool(accepted), (
                graph.copy(), data['history'][i], data['actions'][start:end], data['labels'][i], data['belief'][i])


@torch.inference_mode()
def predict(model, batch):
    x, _ = tensors([row[-1] for row in batch], 'cpu')
    graph, history, actions, mask = x
    logits = model.policy_logits(model.encode(graph, history), actions, mask)
    if not torch.isfinite(logits).all():
        raise ValueError('nonfinite response logits')
    accept = actions[:, :, 1].eq(ACCEPT)
    probs = logits.softmax(1)[accept].tolist()
    decisions = accept.gather(1, logits.argmax(1, keepdim=True)).flatten().tolist()
    return zip(probs, decisions, strict=True)


def summarize(rows, cfg):
    totals = sum((Counter(r) for r in rows), Counter())
    n = totals['n']
    yes = totals['yes']
    if not 0 < yes < n:
        raise ValueError('both teacher classes required')
    tpr = totals['tp'] / yes
    tnr = totals['tn'] / (n - yes)
    balanced = (tpr + tnr) / 2
    rng = np.random.default_rng(cfg['seed'])
    paired = np.array([[r['n'], r['base'] - r['loss']] for r in rows])
    sample = paired[rng.integers(len(rows), size=(cfg['bootstrap_samples'], len(rows)))].sum(1)
    if np.any(sample[:, 0] == 0):
        raise ValueError('empty bootstrap replicate')
    lo, hi = np.quantile(sample[:, 1] / sample[:, 0], [.025, .975]).tolist()
    return dict(n=n, actual=yes/n, predicted=totals['prob']/n, accept_recall=tpr, reject_recall=tnr,
                balanced_accuracy=balanced, brier=totals['loss']/n, shape_brier=totals['base']/n,
                prior_brier=totals['constant']/n,
                improvement_ci95=[lo, hi], passed=balanced >= cfg['min_balanced_accuracy'] and lo > 0)


def evaluate(model, prior, dev, archives, cfg, expected):
    from itertools import batched
    games = {seed: Counter(n=0, base=0., loss=0.) for _, seed in dev}
    shapes = {}
    for batch in batched(reply_rows(dev, archives), 128):
        for (seed, shape, y, _), (p, decision) in zip(batch, predict(model, batch), strict=True):
            baseline = prior['by_shape'].get(shape, prior['rate'])
            for c in (games[seed], shapes.setdefault(shape, Counter())):
                c.update(n=1, yes=int(y), prob=p, tp=int(y and decision), tn=int(not y and not decision),
                         loss=(p-y)**2, base=(baseline-y)**2, constant=(prior['rate']-y)**2)
    summary = summarize(list(games.values()), cfg)
    if summary['n'] != expected:
        raise ValueError('reply count differs from fit')
    return dict(prior=prior, summary=summary, by_offer_given_requested=shapes, games=games)


def priors(root, out):
    start = time.monotonic()
    refuse_existing(out)
    rev = source_revision()
    if BACKEND != 'cython' or rev['dirty']:
        raise ValueError('clean Cython checkout required')
    cfg = json.loads(Path('experiments/joint-172-scale.json').read_bytes())
    results = {}
    with ExitStack() as stack:
        archives, hashes, roles = inventory(root, cfg, stack)
        for source in sorted({name.split('-')[0] for name in archives}):
            entries = [r for r in roles['train'] if r[0].startswith(source + '-')]
            results[source] = training_prior(entries, archives)
            print(source, results[source], flush=True)
        _, final, _ = inventory(root, cfg, stack)
    if hashes != final or source_revision() != rev:
        raise ValueError('changed training inputs')
    report = dict(config=cfg, revision=rev, backend=BACKEND, inputs=hashes,
                  results=results, elapsed_s=time.monotonic()-start)
    publish(out, lambda p: p.write_text(json.dumps(report, allow_nan=False)))


def run(root, fit, prior_path, out):
    start = time.monotonic()
    refuse_existing(out)
    rev = source_revision()
    if BACKEND != 'cython' or rev['dirty']:
        raise ValueError('clean Cython checkout required')
    cfg = json.loads(Path('experiments/joint-172-replies.json').read_bytes())
    identity = scale_identity(fit, root, cfg)
    done = json.loads((fit / 'DONE.json').read_bytes())
    from scripts.artifact_guard import sha256
    digest = sha256(prior_path)
    prior = json.loads(prior_path.read_bytes())
    if (prior['revision'] != rev or prior['backend'] != BACKEND or prior['inputs'] != done['inputs']
            or prior['config'] != done['config'] or sha256(prior_path) != digest):
        raise ValueError('incompatible training prior')
    torch.set_num_threads(1)
    torch.manual_seed(cfg['seed'])
    model = JointModel(board_layout(), width=done['config']['width']).eval()
    weights = torch.load(fit / f"epoch-{done['config']['epochs']}.pt", weights_only=True, map_location='cpu')
    model.load_state_dict(weights['state_dict'], strict=True)
    results = {}
    with ExitStack() as stack:
        archives, hashes, roles = inventory(root, done['config'], stack)
        if hashes != done['inputs']:
            raise ValueError('changed caches')
        for source, metrics in done['epochs'][-1]['metrics'].items():
            dev = [r for r in roles['dev'] if r[0].startswith(source + '-')]
            expected = sum(m['n'] for key, m in metrics['decisions'].items() if key.startswith('trade_response/response/'))
            results[source] = evaluate(model, prior['results'][source], dev, archives, cfg, expected)
    if identity != scale_identity(fit, root, cfg) or source_revision() != rev:
        raise ValueError('changed audit inputs')
    report = dict(config=cfg, revision=rev, backend=BACKEND, fit=identity, prior_sha256=digest, results=results,
                  passed=all(r['summary']['passed'] for r in results.values()), elapsed_s=time.monotonic()-start)
    publish(out, lambda p: p.write_text(json.dumps(report, allow_nan=False)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--fit', type=Path)
    parser.add_argument('--prior', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    if args.fit is None and args.prior is None:
        priors(args.root, args.out)
    elif args.fit is not None and args.prior is not None:
        run(args.root, args.fit, args.prior, args.out)
    else:
        parser.error('provide both --fit and --prior for DEV scoring')
