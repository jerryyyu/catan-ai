"""Fit the unified snapshot readout using both sealed value corpora."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from artifact_guard import producer_provenance, publish, sha256
from catan_ai.encoding import size
from catan_ai.unified_readout import UnifiedReadout, WIDTH
from train_value_v2 import DATA_KEYS, shards

ROOT = Path(__file__).resolve().parents[1]
TERMINAL = re.compile(rb'"winner":\s*(null|[0-3]),\s*"turns":\s*\d+,\s*"truncated_game":\s*(true|false)')


def snapshot_logits(model, features):
    """Use the board token with no visible events and a zero afterstate delta."""
    token = model.board(features).unsqueeze(1) + model.positions[:1]
    context = model.trunk(token)[:, 0]
    delta = model.delta.bias.expand(len(features), WIDTH)
    return model.head(torch.cat((context, delta), dim=-1)).squeeze(-1)


def legacy_truncations(root, declaration, split, check_time):
    """Historical shards precede truncation filtering. Check the sealed source records."""
    sources = {}
    for entry in declaration['roots']:
        source = root.parent / entry['root']
        manifest = json.loads((source / 'manifest.json').read_bytes())
        if manifest['identity_sha256'] != entry['identity_sha256']:
            raise ValueError(f'{source}: source manifest differs from declaration')
        for path in (source / 'games').glob('*.json'):
            seed = int(path.stem)
            if seed in sources:
                raise ValueError(f'{source}: duplicate source seed {seed}')
            sources[seed] = path
    truncated = set()
    for sidecar in sorted(root.glob(f'{split}-*.json')):
        for seed, digest in json.loads(sidecar.read_bytes())['source_sha256'].items():
            check_time()
            path = sources[int(seed)]
            raw = path.read_bytes()
            terminal = TERMINAL.search(raw[-1024:])
            if hashlib.sha256(raw).hexdigest() != digest or terminal is None:
                raise ValueError(f'{path}: invalid sealed legacy outcome')
            missing_winner = terminal[1] == b'null'
            if missing_winner != (terminal[2] == b'true'):
                raise ValueError(f'{path}: inconsistent legacy outcome')
            if missing_winner:
                truncated.add(int(seed))
    return truncated


def load_corpus(root, declaration, split, check_time):
    done = json.loads((root / 'DONE.json').read_bytes())
    if any(done['config'][key] != declaration[key] for key in DATA_KEYS):
        raise ValueError(f'{root}: receipt differs from the committed data declaration')
    data = shards(root, split)
    start, count = declaration['split'][split]
    expected = set(range(start, start + count))
    if 'truncated_games' in done:
        truncated = expected.intersection(done['truncated_games'])
    else:
        truncated = legacy_truncations(root, declaration, split, check_time)
        if truncated:
            keep = ~np.isin(data['game'], list(truncated))
            for key in ('x', 'y', 'game'):
                data[key] = data[key][keep]
    observed = set(map(int, np.unique(data['game'])))
    if observed != expected - truncated:
        raise ValueError(f'{root}: games in {split} do not match the completed games')
    if (data['x'].shape != (len(data['y']), size())
            or not np.all(np.isin(data['y'], (0, 1)))):
        raise ValueError(f'{root}: invalid feature or label array')
    stats = {'games': len(observed), 'truncations': len(truncated), 'rows': len(data['y']),
             'sidecars_sha256': data['identity'], 'arrays_sha256': data['arrays_sha256']}
    return data, stats


def fit(model, corpora, cfg, check_time):
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'])
    rng = np.random.default_rng(cfg['seed'])
    batch_size = cfg['batch_size']
    for epoch in range(cfg['epochs']):
        order = [rng.permutation(len(data['y'])) for data in corpora]
        chunks = [(corpus, offset) for corpus, indices in enumerate(order)
                  for offset in range(0, len(indices), batch_size)]
        for corpus, offset in rng.permutation(chunks):
            check_time()
            data = corpora[corpus]
            indices = order[corpus][offset:offset + batch_size]
            x = torch.from_numpy(data['x'][indices].astype(np.float32))
            y = torch.from_numpy(data['y'][indices].astype(np.float32))
            loss = binary_cross_entropy_with_logits(snapshot_logits(model, x), y)
            if not torch.isfinite(loss):
                raise ValueError('nonfinite training loss')
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(json.dumps({'epoch': epoch + 1, 'rows': sum(map(len, order))}), flush=True)


@torch.inference_mode()
def evaluate(candidate, baseline, data, cfg, check_time):
    losses = {'candidate': [], 'initial': []}
    for start in range(0, len(data['y']), cfg['batch_size']):
        check_time()
        stop = start + cfg['batch_size']
        x = torch.from_numpy(data['x'][start:stop].astype(np.float32))
        y = torch.from_numpy(data['y'][start:stop].astype(np.float32))
        for name, model in [('candidate', candidate), ('initial', baseline)]:
            loss = binary_cross_entropy_with_logits(snapshot_logits(model, x), y, reduction='none')
            losses[name].append(loss.numpy())
    losses = {name: np.concatenate(values).astype(np.float64) for name, values in losses.items()}
    delta = losses['initial'] - losses['candidate']
    if not np.all(np.isfinite(delta)):
        raise ValueError('nonfinite test loss')
    _, game = np.unique(data['game'], return_inverse=True)
    totals = np.bincount(game, weights=delta)
    counts = np.bincount(game)
    rng = np.random.default_rng(cfg['seed'])
    samples = []
    for _ in range(cfg['bootstrap_repetitions']):
        ids = rng.integers(len(counts), size=len(counts))
        samples.append(totals[ids].sum() / counts[ids].sum())
    return {**{name + '_bce': float(values.mean()) for name, values in losses.items()},
            'bce_improvement': float(delta.mean()),
            'improvement_ci95': np.quantile(samples, [.025, .975]).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--initial', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_bytes())
    start = time.monotonic()

    def check_time():
        if time.monotonic() - start > cfg['compute_budget_seconds']:
            raise TimeoutError('declared pretraining budget exceeded')

    if sha256(args.initial) != cfg['initial_sha256']:
        raise ValueError('initial checkpoint does not match the declaration')
    provenance = producer_provenance()
    if provenance['engine_backend'] != 'cython' or provenance['dirty_paths'] != []:
        raise ValueError('run from a clean committed checkout through cython_run.py')
    declarations = {}
    seed_blocks = set()
    for entry in cfg['corpora']:
        name = entry['shards']
        declaration = json.loads((ROOT / 'experiments' / entry['declaration']).read_bytes())
        for lo, n in declaration['split'].values():
            block = set(range(lo, lo + n))
            if seed_blocks.intersection(block):
                raise ValueError('overlapping seed blocks across corpora or splits')
            seed_blocks.update(block)
        declarations[name] = declaration

    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(cfg['seed'])
    torch.set_num_threads(cfg['threads'])
    torch.use_deterministic_algorithms(True)
    baseline, candidate = UnifiedReadout().eval(), UnifiedReadout()
    weights = torch.load(args.initial, map_location='cpu', weights_only=True)
    baseline.load_state_dict(weights)
    candidate.load_state_dict(weights)
    corpora, receipt = [], {}
    for name, declaration in declarations.items():
        check_time()
        rows, stats = load_corpus(args.runs / name, declaration, 'train', check_time)
        corpora.append({'x': rows['x'], 'y': rows['y']})
        receipt[name] = {'train': stats}
        del rows
        print(json.dumps({'corpus': name, 'train': stats}), flush=True)
    fit(candidate, corpora, cfg, check_time)
    del corpora
    candidate.eval()
    for name, declaration in declarations.items():
        check_time()
        data, stats = load_corpus(args.runs / name, declaration, 'test', check_time)
        receipt[name]['test'] = stats | evaluate(candidate, baseline, data, cfg, check_time)
    check_time()
    out = args.output / 'readout.pt'
    publish(out, lambda path: torch.save(candidate.state_dict(), path))
    passed = all(value['test']['bce_improvement'] >= cfg['minimum_bce_improvement_each_corpus']
                 and value['test']['improvement_ci95'][0] > 0 for value in receipt.values())
    summary = {'config': cfg, 'provenance': provenance, 'corpora': receipt, 'pass': passed,
               'weights_sha256': sha256(out), 'elapsed_seconds': time.monotonic() - start}
    publish(args.output / 'DONE.json', lambda path: path.write_text(json.dumps(summary, indent=2)))
    print(json.dumps({'pass': passed, 'corpora': receipt}), flush=True)


if __name__ == '__main__':
    main()
