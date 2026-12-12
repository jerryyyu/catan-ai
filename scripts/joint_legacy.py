"""Recover T10 training examples by deterministic replay. Actions are reconstructed."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
import time
from zipfile import ZipFile

from catan_ai.engine import BACKEND
from catan_ai.value_model import value_features
from scripts.artifact_guard import publish, sha256
from scripts.joint_cache import fold
from scripts.reencode_v2 import _row, replay
from tools.openhex.arena import source_revision


def inputs(root, index):
    if not 0 <= index < 950:
        raise ValueError('outside T10 train split')
    pins = json.loads(Path('experiments/joint-172-t10.json').read_bytes())
    manifest = root / 'manifest.json'
    shard = index // 50
    sidecar = root / f'train-{shard:04d}.json'
    digest = pins['train_sidecars'][shard]
    if sha256(manifest) != pins['manifest_sha256'] or sha256(sidecar) != digest:
        raise ValueError('unexpected T10 manifest or sidecar')
    meta = json.loads(manifest.read_bytes())
    if sha256(Path('checkpoints/value_tiles_va_t9.npz')) != meta['value_net_sha256']:
        raise ValueError('unexpected T9 weights')
    hashes = json.loads(sidecar.read_bytes())['source_sha256']
    start = 3500000 + 100 * index
    return meta, digest, {s: hashes[str(s)] for s in range(start, start + 100)}


def original(record, meta, producer):
    """Isolate old engine imports and verify every original field except elapsed time."""
    producer = producer.resolve()
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=producer, text=True).strip()
    if head != meta['source_revision'] or subprocess.check_output(
            ['git', 'status', '--porcelain', '--', 'src', 'scripts'], cwd=producer):
        raise ValueError('wrong or dirty producer checkout')
    env = dict(os.environ, PYTHONPATH='src:.', CATAN_PARAMETER_MODEL=str(
        producer / 'checkpoints/planner_parameter.cython.json'))
    worker = Path(__file__).resolve().with_name('joint_t10_worker.py')
    payload = json.dumps(meta) + '\n' + json.dumps(record) + '\n'
    output = subprocess.check_output([sys.executable, '-P', str(worker)], cwd=producer,
                                     text=True, input=payload, env=env)
    provenance, response = map(json.loads, output.splitlines())
    seed, actions = response
    if seed != record['seed'] or not actions or provenance['source_revision'] != head:
        raise ValueError('invalid original replay')
    return actions, provenance


def recover(path, seed, digest, meta, producer=None):
    if sha256(path) != digest:
        raise ValueError(f'corrupt T10 game {seed}')
    record = json.loads(path.read_bytes())
    if (record['seed'] != seed or record['identity'] != meta['identity_sha256']
            or record['truncated_game'] != (record['winner'] is None)):
        raise ValueError('inconsistent T10 game')
    if record['truncated_game']:
        return None
    rolls = [r for r in record['value_rows'] if r['point'] == 'roll']
    seen, actions = set(), []

    def capture(game, view, bot, action):
        seat = game.current
        if game.phase == 'roll' and (game.turn, seat) not in seen:
            _row(len(seen), set(), rolls, game, seat, view, bot, [], [], [], None, value_features)
            seen.add((game.turn, seat))
        # Two fields deliberately trigger the conservative exploration mask in native_rows.
        actions.append((seat, action.copy()))

    policy = meta['config']['policy']
    args = (seed, path, record['identity'], 'end_turn', 3, meta['config']['max_turns'],
            policy, meta.get('tiles_dtype', 'float64'))
    provenance = None
    try:
        result = replay(args, on_decision=capture)
        if len(seen) != len(rolls) or result[-2:] != (digest, False):
            raise ValueError(f'incomplete T10 replay {seed}')
    except ValueError:
        if producer is None or sha256(path) != digest:
            raise
        actions, provenance = original(record, meta, producer)
    return dict(seed=seed, actions=actions, original_producer=provenance,
                players=[f'{policy}-{i}' for i in range(4)],
                turns=record['turns'], winner=record['winner'])


def build(root, index, out, producer=None):
    start = time.monotonic()
    revision = source_revision()
    if revision['dirty'] or BACKEND != 'cython':
        raise ValueError('clean Cython checkout required')
    meta, digest, seeds = inputs(root, index)
    out.mkdir(parents=True, exist_ok=False)
    archive = out / 'games.zip'
    outcomes, skipped = [], []
    with ZipFile(archive, 'x') as writer:
        for seed, expected in seeds.items():
            game = recover(root / 'games' / f'{seed}.json', seed, expected, meta, producer)
            if game is None:
                skipped.append(seed)
                continue
            # Use the native move format and validate terminal seat and turn again.
            info, raw = fold(('t13', game))
            if game['original_producer']:
                info['original_producer'] = game['original_producer']
            writer.writestr(str(seed), raw)
            outcomes.append(info)
    if not outcomes or source_revision() != revision or inputs(root, index) != (meta, digest, seeds):
        raise ValueError('empty cache or changed inputs')
    report = dict(schema='joint-cache-v1', source='t10', split='train', index=index,
                  reconstructed=True, revision=revision, workers=1, backend=BACKEND,
                  outcomes=outcomes, truncated_seeds=skipped, input_sha256=digest,
                  archive_sha256=sha256(archive), elapsed_s=time.monotonic()-start)
    publish(out / 'DONE.json', lambda p: p.write_text(json.dumps(report)+'\n'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('index', type=int)
    parser.add_argument('out', type=Path)
    parser.add_argument('--producer', type=Path, help='clean Cython-bound 75ec530 checkout for exact recovery')
    build(**vars(parser.parse_args()))
