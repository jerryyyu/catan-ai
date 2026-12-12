"""Lossless per-game random access for joint training, with independent shard seals."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import io
import json
from pathlib import Path
import time
from zipfile import ZipFile, ZIP_STORED

import numpy as np

from catan_ai.engine import BACKEND
from scripts.artifact_guard import publish, sha256
from scripts.joint_inputs import BoardEncoder, ReplayEncoder
from scripts.joint_native import native_rows
from scripts.joint_openhex import check_tail_seals, continuation_games, continuation_tail, milestone_games, openhex_rows
from scripts.t13_policy_data import records
from tools.openhex.arena import source_revision

T13_SHA = 'bbed2a2f5146c31ad2e3e3852102d362af9c8f769c3e0e50ba31b86fd2d8f5ea'
LABELS = ('policy', 'value', 'placement_value')


def pack(rows):
    inputs, labels = zip(*rows)
    graph = np.asarray([x['graph'] for x in inputs], dtype=np.float32)
    # XOR preserves every float32 bit. Most board features are static between moves.
    bits = graph.view(np.uint32).reshape(len(rows), -1)
    bits[1:] = bits[1:] ^ bits[:-1]
    row, col = np.nonzero(bits)
    offsets = np.cumsum([0] + [len(x['actions']) for x in inputs], dtype=np.int32)
    actions = np.asarray([a for x in inputs for a in x['actions']], dtype=np.int32).reshape(-1, 16)
    if actions.size and (actions.min() < 0 or actions.max() > 255):
        raise ValueError('candidate field out of range')
    targets = np.asarray([[y.get(k, -100) for k in LABELS] for y in labels], dtype=np.int32)
    if not np.all((targets[:, 0] == -100) | ((targets[:, 0] >= 0) & (targets[:, 0] < np.diff(offsets)))):
        raise ValueError('bad policy label')
    buf = io.BytesIO()
    np.savez_compressed(buf, counts=np.bincount(row, minlength=len(rows)).astype(np.uint16),
                        columns=col.astype(np.uint16), changes=bits[row, col], offsets=offsets,
                        actions=actions.astype(np.uint8), labels=targets,
                        history=np.asarray([x['history'] for x in inputs], dtype=np.uint16),
                        belief=np.asarray([y.get('belief', [[0]*5]*3) for y in labels], dtype=np.uint8))
    return buf.getvalue()


def unpack(raw):
    from catan_ai.unified_graph_features import FEATURES, GLOBAL
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        rows = len(data['counts'])
        bits = np.zeros((rows, (GLOBAL + 1) * FEATURES), dtype=np.uint32)
        bits[np.repeat(np.arange(rows), data['counts']), data['columns']] = data['changes']
        np.bitwise_xor.accumulate(bits, axis=0, out=bits)
        return dict(graph=bits.view(np.float32).reshape(rows, GLOBAL + 1, FEATURES),
                    **{k: data[k] for k in ('actions', 'offsets', 'history', 'labels', 'belief')})


def fold(job, *, fast=True, board_cache=False, static=False, owned=False):
    source, game = job
    winner = game['winner'] if source in ('t13', 't14') else game['winnerBotId']
    encoder = BoardEncoder() if board_cache else ReplayEncoder() if fast else None
    rows = (native_rows(game, encoder=encoder) if source in ('t13', 't14')
            else openhex_rows(game, typed=True, encoder=encoder, static=static, owned=owned))
    if not rows or sum('placement_value' in y for _, y in rows) != 8:
        raise ValueError(f"incomplete replay {game['seed']}")
    return (dict(seed=game['seed'], winner=winner, rows=len(rows),
                 policy=sum(y.get('policy', -100) >= 0 for _, y in rows)), pack(rows))


def build(root, source, index, out, workers, *, board_cache=False, static=False, train_tail=False, owned=False):
    start = time.monotonic()
    revision = source_revision()
    if revision['dirty'] or BACKEND != 'cython':
        raise ValueError('clean Cython checkout required')
    if train_tail and source != 'greedy':
        raise ValueError('train tail requires greedy')
    native = source in ('t13', 't14')
    if owned and not static:
        raise ValueError("owned view requires static replay")
    if static and (native or not board_cache):
        raise ValueError('static reconstruction requires OpenHex with board cache')
    seal = root / f'train-{index:04d}.json' if source == 't14' else root / ('DONE.json' if native else f'shard-{index:05d}.receipt.json')
    digest = sha256(seal)
    if source == 't13' and digest != T13_SHA:
        raise ValueError('unexpected T13 inventory')
    if source == 't14':
        from scripts.joint_t14 import records as t14_records
        games = t14_records(root, index)
    elif train_tail:
        games, expected, boundary = continuation_tail(root, index)
    elif source == 'milestone':
        games, expected = milestone_games(root, index)
    else:
        games = records(root, 'train', index) if native else continuation_games(root, index)
    out.mkdir(parents=True, exist_ok=False)
    outcomes = []
    skipped = []
    def jobs():
        for game in games:
            if native and game['winner'] is None:
                skipped.append(game['seed'])
                continue
            yield source, game

    archive = out / 'games.zip'
    with ProcessPoolExecutor(max_workers=workers) as pool, ZipFile(archive, 'x', ZIP_STORED) as writer:
        for info, raw in pool.map(partial(fold, board_cache=board_cache, static=static, owned=owned), jobs(), buffersize=workers*2):
            writer.writestr(str(info['seed']), raw)
            outcomes.append(info)
            if len(outcomes) % 128 == 0:
                print(len(outcomes), round(time.monotonic() - start, 2), flush=True)
    if not outcomes or sha256(seal) != digest or source_revision() != revision:
        raise ValueError('empty fold or changed source')
    if source == 'greedy' and not train_tail:
        expected = [g['seed'] for g in json.loads(seal.read_bytes())['games']
                    if g['exported'] and g['native_fallbacks'] == 0]
    if not native:
        if expected != [r['seed'] for r in outcomes]:
            raise ValueError('eligible seed mismatch')
    done = dict(schema='joint-cache-v1', source=source, split='train', index=index, revision=revision,
                workers=workers, board_cache=board_cache, backend=BACKEND, outcomes=outcomes, truncated_seeds=skipped,
                input_sha256=digest, archive_sha256=sha256(archive), elapsed_s=time.monotonic()-start)
    if train_tail:
        check_tail_seals(root, boundary)
        done['train_boundary'] = boundary
    if owned:
        done["owned_view"] = True
    if static:
        done['static_reconstruction'] = True
    publish(out / 'DONE.json', lambda path: path.write_text(json.dumps(done) + '\n'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', choices=['t13', 't14', 'greedy', 'milestone'])
    parser.add_argument('root', type=Path)
    parser.add_argument('index', type=int)
    parser.add_argument('out', type=Path)
    parser.add_argument('--workers', type=int, required=True)
    parser.add_argument('--board-cache', action='store_true')
    parser.add_argument('--static', action='store_true')
    parser.add_argument('--owned', action='store_true')
    parser.add_argument('--train-tail', action='store_true',
                        help='verify all preceding Greedy shards and select only remaining train exports')
    args = parser.parse_args()
    build(args.root, args.source, args.index, args.out, args.workers,
          board_cache=args.board_cache, static=args.static, train_tail=args.train_tail, owned=args.owned)
