"""Learn conditional offer rankings while preserving the original policy's slot allocation."""
import argparse
from contextlib import ExitStack
from itertools import islice
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn

from catan_ai.engine import BACKEND, COSTS, RESOURCES
from catan_ai.unified_graph_features import GLOBAL, PLAYER_START
from scripts.artifact_guard import publish, sha256
from scripts.joint_fit import inventory, tensors
from scripts.joint_intent import OFFER, rows
from scripts.joint_model import JointModel
from scripts.joint_routing import scale_identity
from scripts.t13_policy_data import board_layout
from tools.openhex.arena import source_revision


def features(graph, tokens, actions):
    """Public terms and actor hand if accepted. No opponent hand or future event."""
    hand = (graph[:, PLAYER_START, 8:13]*10).round()
    terms = actions[..., 6:].float()
    after = hand[:, None] - terms[..., :5] + terms[..., 5:]
    costs = graph.new_tensor([[cost.get(r, 0) for r in RESOURCES] for cost in COSTS.values()])
    missing = (costs - after.unsqueeze(2)).relu().sum(-1)
    context = torch.cat((tokens[:, GLOBAL], hand, graph[:, GLOBAL, 18:23]), dim=1)
    return context, torch.cat((terms, after, missing, missing.eq(0).float()), dim=-1)


class Bundle(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.context = nn.Linear(width+10, 48)
        self.terms = nn.Linear(23, 48, bias=False)
        self.score = nn.Sequential(nn.GELU(), nn.Linear(48, 1, bias=False))
        nn.init.zeros_(self.score[-1].weight)

    def forward(self, context, terms, baseline, offers):
        delta = self.score(self.context(context)[:, None] + self.terms(terms)).squeeze(-1)
        return (baseline + delta).masked_fill(~offers, -torch.inf)


def rank_slots(scores, offers, revised):
    """Return full action indices, replacing only offer positions, with stable ties."""
    order = scores.argsort(dim=1, descending=True, stable=True)
    slots = offers.gather(1, order)
    ranked = revised.masked_fill(~offers, -torch.inf).argsort(dim=1, descending=True, stable=True)
    replacement = ranked.gather(1, (slots.long().cumsum(1)-1).clamp_min(0))
    return torch.where(slots, replacement, order)


def extract(entries, archives, model, *, augment=None):
    stream = ((seed, row) for seed, row in rows(entries, archives) if row[2][row[3][0], 1] == OFFER)
    while batch := list(islice(stream, 96)):
        seeds, examples = zip(*batch)
        (graph, history, actions, legal), labels = tensors(examples, 'cpu')
        with torch.no_grad():
            tokens = model.encode(graph, history)
            scores = model.policy_logits(tokens, actions, legal).masked_fill(~legal, -torch.inf)
            offers = actions[..., 1].eq(OFFER) & legal
            if not actions[..., 0][offers].eq(GLOBAL).all():
                raise ValueError('expected broadcast proposals')
            x = (*features(graph, tokens, actions), scores, offers)
            if augment is not None:
                x = augment(model, graph, tokens, actions, x)
        yield seeds, x, labels['policy']


def train(data, width, cfg, rng, *, factory=Bundle):
    model = factory(width)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'])
    for _ in range(cfg['epochs']):
        rng.shuffle(data)
        for _, x, target in data:
            loss = nn.functional.cross_entropy(model(*x), target)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
    return model.eval()


@torch.no_grad()
def measure(entries, archives, model, bundle, *, augment=None):
    ids = np.array(sorted(s for _, s in entries))
    counts = np.zeros((len(ids), 7), dtype=np.int64)
    for seeds, x, target in extract(entries, archives, model, augment=augment):
        scores, offers = x[-2:]
        revised = bundle(*x)
        if not torch.isfinite(revised[offers]).all():
            raise ValueError('nonfinite offer score')
        original = scores.argsort(dim=1, descending=True, stable=True)
        order = rank_slots(scores, offers, revised)
        slots = offers.gather(1, original)
        if not torch.equal(slots, offers.gather(1, order)) or not torch.equal(order[~slots], original[~slots]):
            raise ValueError('changed offer allocation')
        columns = [torch.ones_like(target), slots[:, :4].any(1)]
        for ranking, logits in [(original, scores), (order, revised)]:
            columns.extend([(ranking[:, :4] == target[:, None]).any(1),
                            logits.masked_fill(~offers, -torch.inf).argmax(1).eq(target)])
        columns.append((slots[:, :4].any(1) & ~(order[:, :4] == target[:, None]).any(1)))
        np.add.at(counts, np.searchsorted(ids, seeds), torch.stack(columns, 1).numpy())
    return {int(seed): row.tolist() for seed, row in zip(ids, counts, strict=True)}


def summarize(games, cfg):
    values = np.array(list(games.values()))
    draws = np.random.default_rng(cfg['seed']).integers(len(values), size=(cfg['bootstrap'], len(values)))
    n, available, old, one, new, improved, wrong = values.sum(0)
    samples = values[draws].sum(1)
    if (samples[:, 0] <= 0).any() or available != new+wrong:
        raise ValueError('invalid offer denominator')
    result = dict(n=int(n), no_slot=int(n-available), wrong_bundle=int(wrong), passed=True)
    for k, a, b, i in [('top4', old, new, 2), ('bundle', one, improved, 3)]:
        ci = np.quantile((samples[:, i+2]-samples[:, i])/samples[:, 0], [.025, .975]).tolist()
        result[k] = dict(base=a/n, revised=b/n, gain_ci95=ci)
        result['passed'] &= ci[0] > cfg[f'minimum_{k}_gain']
    return result


def run(root, fit, out):
    start = time.monotonic()
    revision = source_revision()
    if revision['dirty'] or BACKEND != 'cython':
        raise ValueError('requires clean Cython')
    cfg = json.loads(Path('experiments/joint-172-bundle.json').read_bytes())
    base = json.loads(Path('experiments/joint-172-scale.json').read_bytes())
    torch.manual_seed(cfg['seed'])
    torch.set_num_threads(1)
    rng = random.Random(cfg['seed'])
    identity = scale_identity(fit, root, cfg)
    model = JointModel(board_layout(), width=base['width'])
    checkpoint = fit / f"epoch-{base['epochs']}.pt"
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['state_dict'])
    model.eval()
    seen = {s for role in json.loads((fit/'DONE.json').read_bytes())['roles'].values() for _, s in role}
    out.mkdir(parents=True, exist_ok=False)
    outcomes, metrics = {}, {}
    with ExitStack() as stack:
        archives, hashes, roles = inventory(root, cfg, stack)
        if hashes != cfg['seal_sha256'] or any(s in seen for role in roles.values() for _, s in role):
            raise ValueError('changed or overlapping inputs')
        selected = []
        for src in ('greedy', 'milestone'):
            selected.extend(rng.sample([e for e in roles['train'] if e[0].startswith(src+'-')], cfg['train_per_source']))
        rng.shuffle(selected)
        data = list(extract(selected, archives, model))
        positions = sum(len(batch[0]) for batch in data)
        if not positions:
            raise ValueError('empty training data')
        print('train offers', positions, flush=True)
        bundle = train(data, base['width'], cfg, rng)
        del data
        path = out/'bundle.pt'
        publish(path, lambda p: torch.save(dict(state_dict=bundle.state_dict(), identity=identity), p))
        for src in ('greedy', 'milestone'):
            entries = [e for e in roles['dev'] if e[0].startswith(src+'-')]
            outcomes[src] = measure(entries, archives, model, bundle)
            metrics[src] = summarize(outcomes[src], cfg)
            print(src, metrics[src], flush=True)
    with ExitStack() as stack:
        if (inventory(root, cfg, stack)[1] != hashes or source_revision() != revision
                or scale_identity(fit, root, cfg) != identity):
            raise ValueError('changed inputs')
    result = dict(config=cfg, revision=revision, identity=identity, backend=BACKEND, truncated_seeds=[],
                  train=selected, train_positions=positions, bundle_sha256=sha256(path),
                  columns=['offers', 'slot', 'flat4', 'flat_bundle', 'revised4', 'revised_bundle', 'wrong_bundle'],
                  outcomes=outcomes, metrics=metrics, passed=all(m['passed'] for m in metrics.values()),
                  elapsed_s=time.monotonic()-start)
    publish(out/'DONE.json', lambda p: p.write_text(json.dumps(result, allow_nan=False)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('root', 'fit', 'out'):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
