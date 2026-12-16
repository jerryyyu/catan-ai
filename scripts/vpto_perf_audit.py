"""Reconstruct smoke training arrays from logged actions with the Python rules backend.

Run python -m scripts.vpto_perf_audit PATH after the paired summary. Neither the
generator's game_rows nor its row selector nor its array writer is called here.
"""
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from catan_ai import engine
from catan_ai.encoding import encode
from catan_ai.observation import Observation
from scripts.catanrl_value_rows import native_replay, policy_world
from scripts.openhex_build import verify
from scripts.vpto_perf_bench import row_digest
from scripts.vpto_perf_identity import check_workload
from scripts.vpto_perf_summary import summary


def rebuild(replay, game):
    seed = game['seed']
    bots = [f'{name}-{i}' for i, name in enumerate(game['seats'])]
    by_color = {p['color']: p['botId'] for p in replay['players']}
    if replay['seed'] != seed or [by_color[c] for c in replay['turnOrder']] != bots:
        raise ValueError('replay seat or seed mismatch')
    world, stub = policy_world('planner_pv2_tiles_p1et_t12dev_explore')
    offset = hashlib.sha256(f'onpolicy-rows:{seed}'.encode()).digest()[7] % 4
    seen, selected = set(), []

    def visit(state, seat):
        key = state.turn, seat
        if state.phase != 'actions' or key in seen:
            return
        block, position = divmod(len(seen), 4)
        seen.add(key)
        if position == (offset + block) % 4:
            view = Observation.for_policy(state, seat, stub)
            selected.append((state.turn, seat, bots[seat], np.asarray(encode(view, world(view)), dtype='<f2')))

    final, seats = native_replay(replay, visit)
    if (final.winner != game['winner_position'] or by_color[seats.color(final.winner)] != replay['winnerBotId']
            or len(seen) != game['end_turns'] or len(selected) != game['rows']):
        raise ValueError('reconstructed outcome or handoff count mismatch')
    return [(*row, int(row[1] == final.winner)) for row in selected]


def compare_arrays(path, rows):
    expected = {'game': ('<i4', 0), 'turn': ('<i2', 1), 'seat': ('i1', 2),
                'bot': ('<i2', 3), 'x': ('<f2', 4), 'y': ('u1', 5)}
    with np.load(path, allow_pickle=False) as saved:
        if set(saved.files) != set(expected) | {'leaf', 'shared'}:
            raise ValueError('unexpected array fields')
        for key in saved.files:
            if key in expected:
                dtype, index = expected[key]
                want = np.asarray([row[index] for row in rows], dtype=dtype)
            else:
                want = np.full(len(rows), np.nan, dtype='<f4')
            actual = saved[key]
            if actual.shape != want.shape or actual.dtype != want.dtype or actual.tobytes() != want.tobytes():
                raise ValueError(f'{path} mismatched {key}')


def audit_shard(root, number, item):
    check_workload(item['games'], number)
    stem = root / f'smoke-{number:04d}'
    rows = []
    with gzip.open(str(stem) + '.replays.jsonl.gz', 'rb') as stream:
        for line, game, hashes in zip(stream, item['games'], item['individual'], strict=True):
            rebuilt = rebuild(json.loads(line), game)
            if [hashlib.sha256(line.removesuffix(b'\n')).hexdigest(), row_digest(rebuilt)] != hashes:
                raise ValueError('reconstructed row or replay digest mismatch')
            for turn, seat, bot, x, y in rebuilt:
                code = ('ours', 'gs', 'catanrl').index(bot.split('-')[0])
                rows.append((game['seed'], turn, seat, code, x, y))
    compare_arrays(stem.with_suffix('.npz'), rows)
    return len(rows)


def audit(root):
    result = summary(root)
    meta, *pairs, _ = map(json.loads, (root / 'pairs.jsonl').read_text().splitlines())
    if engine.BACKEND != 'python' or meta['field'] != 'data' or verify()['commit'] != meta['openhex']:
        raise ValueError('requires Python backend, data and matching OpenHex')
    # summary already verified identical archives for both arms.
    count = sum(audit_shard(root / f'base-{i}', i, pair['base']) for i, pair in enumerate(pairs))
    if count != result['rows']:
        raise ValueError('reconstructed total mismatch')
    return dict(result, python_rebuilt_rows=count)


if __name__ == '__main__':
    print(json.dumps(audit(Path(sys.argv[1]))))
