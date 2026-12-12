"""Count per-source policy exposure under the pinned unweighted scale sampler."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import io
import json
from pathlib import Path
import random
import time

import numpy as np

from catan_ai.engine import BACKEND
from scripts.artifact_guard import publish, refuse_existing
from scripts.joint_fit import inventory, select
from scripts.joint_inputs import KINDS
from tools.openhex.arena import source_revision


def count_kinds(data, indices, counts):
    target = data['labels'][indices, 0]
    keep = target >= 0
    actions = data['actions'][data['offsets'][indices[keep]] + target[keep]]
    counts.update(KINDS[k] for k in actions[:, 1])


def coverage(archives, train, cfg):
    # Preserve the exact shuffle and RNG consumption of joint_fit.batches.
    # Each set is keyed by game, so repeated decisions in different games
    # remain distinct. Retain only selected row indices between epochs.
    seen = defaultdict(set)
    counts = defaultdict(lambda: defaultdict(Counter))
    sampled_rows = Counter()
    for epoch in range(1, cfg['epochs'] + 1):
        rng = random.Random(cfg['seed'] + epoch)
        entries = list(train)
        rng.shuffle(entries)
        for name, seed in entries:
            source = name.split('-')[0]
            with np.load(io.BytesIO(archives[name].read(str(seed))), allow_pickle=False) as game:
                data = {k: game[k] for k in ('labels', 'offsets', 'actions')}
            if epoch == 1:
                count_kinds(data, np.arange(len(data['labels'])), counts[source]['eligible'])
            picks = select(data, cfg, rng)
            sampled_rows[str(epoch)] += len(picks)
            prior = seen[name, seed]
            fresh = [i for i in picks if i not in prior]
            prior.update(picks)
            count_kinds(data, np.asarray(picks, dtype=int), counts[source][f'epoch_{epoch}'])
            count_kinds(data, np.asarray(fresh, dtype=int), counts[source]['unique'])
    return dict(policy=counts, sampled_rows_including_masked=sampled_rows)


def run(root, out):
    refuse_existing(out)
    start = time.monotonic()
    revision = source_revision()
    if BACKEND != 'cython' or revision['dirty']:
        raise ValueError('clean Cython checkout required')
    cfg = json.loads(Path('experiments/joint-172-scale.json').read_bytes())
    with ExitStack() as stack:
        archives, hashes, roles = inventory(root, cfg, stack)
        report = coverage(archives, roles['train'], cfg)
        _, final, _ = inventory(root, cfg, stack)
    if hashes != final or revision != source_revision():
        raise ValueError('inputs changed during audit')
    report.update(config=cfg, revision=revision, backend=BACKEND, inputs=hashes,
                  games={k: len(v) for k, v in roles.items()}, elapsed_s=time.monotonic() - start)
    publish(out, lambda path: path.write_text(json.dumps(report, indent=2, allow_nan=False)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    run(args.root, args.out)
