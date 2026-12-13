"""#172 teacher-value ablation on exact replay matches (issue comment 7666329409)."""
from contextlib import ExitStack
import hashlib
import io
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np
import torch

from scripts import joint_counter_ablation as cache
from scripts import joint_scale_value as ref

PILOT = '94632b49e86bfe1771b60e3189cfa03b85b995875d2c56683b93b8a35042c5b2'
AUDIT = '690fb1d3ef4e47fce29c39de3383846d45452a685b5aca3fd13fdceb9d07d773'
OBS = '50f6172f6f39c85d618001de5f45986977643f7562706874cb2d58fe442d1359'
TRAIN = 'greedy-4'
DEV = {f'greedy-{i}' for i in range(21, 31)}


def read(path, pin):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError(f'changed input {path}')
    return raw


def targets(game, winners):
    """Only a pre-action END_TURN value is comparable with the cached handoff."""
    colors = game['colors']
    winner = colors.index(game['outcome']['winner'])
    rows = []
    for poll in game['polls']:
        if not any(a['type'] == 'endTurn' for a in poll['actions']):
            continue
        label, = [r for r in poll['records'] if r['kind'] == 'policy']
        actor = colors.index(poll['color'])
        if (label['menu'][label['ids'].index(label['pick'])][0] != 'END_TURN'
                or label['seats'] != [(actor+i) % 4 for i in range(4)]
                or len(rows) >= len(winners) or (winner-actor) % 4 != int(winners[len(rows)])):
            raise ValueError('wrong handoff or relative seat')
        rows.append(label['values'])
    q = torch.tensor(rows, dtype=torch.float32)
    if (q.shape != (len(winners), 4) or not torch.isfinite(q).all()
            or (q < 0).any() or (q > 1).any() or (q.sum(1) <= 0).any()):
        raise ValueError('missing or invalid teacher values')
    return q / q.sum(1, keepdim=True)


def entries(done, seeds):
    train = [(TRAIN, s) for s in seeds]
    dev = [(n, s) for n, s in done['roles']['dev'] if n in DEV]
    if (len(train) != 252 or len(dev) != 1013 or len({s for _, s in train+dev}) != len(train)+len(dev)
            or not set(seeds) <= {s for n, s in done['roles']['train'] if n == TRAIN}):
        raise ValueError('wrong split')
    return train, dev


def compare(parent, control, mixed):
    if (not np.isfinite([parent, control, mixed]).all() or min(control[:, 0]) <= 0
            or not np.array_equal(parent[:, 0], control[:, 0])
            or not np.array_equal(parent[:, 0], mixed[:, 0])):
        raise ValueError('unmatched DEV')
    report = ref.compare(np.column_stack([control, mixed[:, 1:]]))
    report['gain'] = report['brier'][0] - report['brier'][1]
    totals = parent.sum(0)
    report['parent_brier'], report['parent_nll'] = (totals[1:]/totals[0]).tolist()
    report['advance'] = (report.pop('passed') and report['gain'] >= .0005
                         and report['brier'][1] <= report['parent_brier'])
    return report


def run(root, pilot, audit_file, obs_file, out):
    started = time.monotonic()
    rev = ref.source_revision()
    if rev['dirty'] or ref.BACKEND != 'cython':
        raise ValueError('requires clean Cython')
    torch.set_num_threads(1)
    torch.manual_seed(ref.SEED)
    done = json.loads(read(root/'fit/DONE.json', ref.PARENT))
    seal = json.loads(read(pilot/'DONE.json', PILOT))
    audit = json.loads(read(audit_file, AUDIT))
    obs = json.loads(read(obs_file, OBS))
    seeds = seal['matching_traces']
    if (audit['input_sha256'] != PILOT or obs['pilot'] != PILOT or audit['trace_matches'] != len(seeds)
            or list(map(int, obs['games'])) != seeds or seal['use'] != 'training-only'):
        raise ValueError('unverified pilot')
    train, dev = entries(done, seeds)
    checkpoint = done['epochs'][0]['sha256']
    saved = torch.load(io.BytesIO(read(root/'fit/epoch-1.pt', checkpoint)), map_location='cpu', weights_only=True)
    model = ref.JointModel(ref.board_layout(), width=saved['width']).eval().requires_grad_(False)
    model.load_state_dict(saved['state_dict'])
    out.mkdir()
    with ExitStack() as stack:
        archives, pins = {}, {}
        for name in sorted(DEV | {TRAIN}):
            folder = root/'input'/name
            digest = json.loads(read(folder/'DONE.json', done['inputs'][name]))['archive_sha256']
            path = folder/'games.zip'
            if ref.sha256(path) != digest or (name == TRAIN and digest != obs['archive']):
                raise ValueError('wrong archive')
            pins[path] = digest
            archives[name] = stack.enter_context(ZipFile(path))
        _, x, y, counts = cache.panel(model, archives, train, train=True)
        soft = []
        for seed, labels in zip(seeds, y.split(counts), strict=True):
            name = f'{seed}.json'
            game = json.loads(read(pilot/name, seal['files'][name]))
            if game['seed'] != seed or len(labels) != obs['games'][str(seed)]['ends']:
                raise ValueError('wrong game')
            soft.append(targets(game, labels))
        if len(y) != 16199:
            raise ValueError('wrong coverage')
        hard = torch.nn.functional.one_hot(y, 4).float()
        layers = {'parent': model.value}
        hashes = {}
        for arm, target in [('control', hard), ('mixed', (hard+torch.cat(soft))*.5)]:
            artifact = out/f'{arm}.pt'
            ref.publish(artifact, lambda p, target=target: torch.save((x, target), p))
            hashes[arm] = ref.sha256(artifact)
            layers[arm] = ref.train(model.value, [(artifact, hashes[arm])])
        _, xdev, ydev, lengths = cache.panel(model, archives, dev, train=False)
    ids = np.repeat(np.arange(len(dev)), lengths)
    scores = {arm: ref.measure(layer, (xdev, ydev, ids)) for arm, layer in layers.items()}
    result = compare(**scores)
    if ref.source_revision() != rev or any(ref.sha256(k) != v for k, v in pins.items()):
        raise ValueError('producer or input changed')
    result.update(source=rev, parent=ref.PARENT, checkpoint=checkpoint, pilot=PILOT, audit=AUDIT, obs=OBS,
                  status='exploratory', train=train, counts=counts, dev=dev, cache=hashes, seed=ref.SEED,
                  optimizer=ref.CONFIG, teacher_weight=.5, encoder_batch=cache.WIDTH, backend=ref.BACKEND,
                  torch=str(torch.__version__), scores={k: v.tolist() for k, v in scores.items()},
                  elapsed_s=time.monotonic()-started)
    ref.publish(out/'DONE.json', lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print(ref.sha256(out/'DONE.json'), result['advance'])


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
