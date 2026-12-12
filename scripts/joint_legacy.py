"""Recover T10 training examples by deterministic replay. Actions are reconstructed."""

import argparse
import json
import math
from pathlib import Path
import time
from zipfile import ZipFile

from catan_ai.engine import BACKEND
from catan_ai.value_model import value_features
from scripts.artifact_guard import publish, sha256
from scripts.joint_cache import fold
from scripts.reencode_v2 import replay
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


def check_roll(row, turn, seat, features, scores):
    """Require exact observation features. Only derived heuristic scores may round."""
    stored = row['features']
    if (row['turn'] != turn or row['seat'] != seat or len(stored) != 40
            or stored[:38] != features or len(scores) != 2):
        raise ValueError('different T10 roll observation')
    drift = 0
    for expected, actual in zip(stored[38:], scores, strict=True):
        if (not math.isfinite(expected) or not math.isfinite(actual)
                or math.nextafter(expected, actual) != actual):
            raise ValueError('different T10 roll score')
        drift += int(expected != actual)
    return drift


def recover(path, seed, digest, meta):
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

    rounded = []

    def capture(game, view, bot, action):
        seat = game.current
        if game.phase == 'roll' and (game.turn, seat) not in seen:
            world = bot._world(view)
            leaves = [bot._value(world, i) for i in range(4)]
            scores = [leaves[seat] / 100, max(leaves[i] for i in range(4) if i != seat) / 100]
            drift = check_roll(rolls[len(seen)], game.turn, seat, value_features(view), scores)
            if drift:
                rounded.append((game.turn, seat, drift))
            seen.add((game.turn, seat))
        # Two fields deliberately trigger the conservative exploration mask in native_rows.
        actions.append((seat, action.copy()))

    policy = meta['config']['policy']
    args = (seed, path, record['identity'], 'end_turn', 3, meta['config']['max_turns'],
            policy, meta.get('tiles_dtype', 'float64'))
    result = replay(args, on_decision=capture)
    if len(seen) != len(rolls) or result[-2:] != (digest, False):
        raise ValueError(f'incomplete T10 replay {seed}')
    return dict(seed=seed, actions=actions, players=[f'{policy}-{i}' for i in range(4)],
                turns=record['turns'], winner=record['winner'], rounded_roll_scores=rounded)


def build(root, index, out):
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
            game = recover(root / 'games' / f'{seed}.json', seed, expected, meta)
            if game is None:
                skipped.append(seed)
                continue
            # Use the native move format and validate terminal seat and turn again.
            info, raw = fold(('t13', game))
            info['rounded_roll_scores'] = game['rounded_roll_scores']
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
    build(**vars(parser.parse_args()))
