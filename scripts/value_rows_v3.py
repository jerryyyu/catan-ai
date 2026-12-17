"""Encoder-v3 value rows re-encoded from sealed sources, row for row the v2 rows (experiments/value-data-v3-*.json).

No game is replayed by a policy and no corpus is re-played through one: every v3 row comes from the same position as
a sealed v2 row, and the producer proves it by recomputing that v2 row bit for bit before writing the v3 row.

``records`` (native self-play roots T13, T14a, T14b): each source shard's ``*.actions.jsonl.gz`` move record
(``direct_shards``, #88) is applied to ``Game.new(players, seed)`` exactly as ``direct_shards.rebuild_rows`` does:
the declared policy's bots are loaded only for ``Observation.for_policy`` and their card-counted ``_world``;
``choose`` is never called. At each sampled end_turn (``direct_shards._walk``'s selection: first per (turn, seat),
every ``stride``-th from ``seed % stride``) the v2 row ``encode(view, world)`` must equal the source shard's stored
row (float16 bits), with the same game and label; the v3 row is ``encoding_v3.extend`` of that v2 row with the
view's public context. ``leaf``/``shared`` are copied from the source. The record must end where the game did and
the move-record file must match the source DONE.json's sealed digest.

``catanrl`` (value-data-catanrl-tiles, -all): the same corpus games through ``catanrl_value_rows``'s native replay of
the OpenHex archives (scripted dice and draws, every event checked against the log; no policy acts); at each sampled
end_turn the v2 row must equal the sealed v2 root's row, then the v3 row is written.

Output shards have the source's format, names and seed blocks; DONE.json's config is the source's data keys plus
``encoder: v3``, so ``value_arms`` admits the root only for an encoder-v3 arm.

    scripts/cython_run.py -- .venv/bin/python scripts/value_rows_v3.py --config experiments/value-data-v3-t14b.json \\
        --runs runs --out runs/value-data-v3-t14b-shards --workers 30
    scripts/cython_run.py -- .venv/bin/python scripts/value_rows_v3.py --config experiments/value-data-v3-catanrl-tiles.json \\
        --runs runs --corpus <corpus> --shards <corpus shards> --out runs/value-data-v3-catanrl-tiles --workers 30
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT))
from train_value_v2 import DATA_KEYS, expected_shards, file_sha256  # noqa: E402

ENCODER = 'v3'
MODES = ('records', 'catanrl')


def load_config(path):
    cfg = json.loads(Path(path).read_text())
    if cfg.get('producer') != 'scripts/value_rows_v3.py' or cfg.get('encoder') != ENCODER or cfg.get('mode') not in MODES:
        raise ValueError('not an encoder-v3 re-encode declaration')
    return cfg


def bind_source(cfg, runs):
    """(source root, its DONE.json) after the sealed digest and the matched data keys check out."""
    src = Path(runs) / cfg['source']['shards']
    done_path = src / 'DONE.json'
    if file_sha256(done_path) != cfg['source']['done_sha256']:
        raise ValueError(f'{done_path} differs from the declared source digest')
    done = json.loads(done_path.read_text())
    name = cfg['source'].get('declaration')
    decl = json.loads((ROOT / 'experiments' / name).read_text()) if name else done['config']
    for key in DATA_KEYS:
        if cfg.get(key) != done['config'].get(key) or cfg.get(key) != decl.get(key):
            raise ValueError(f'{key}: the v3 declaration must select exactly the source rows')
    return src, done


def source_shard(src, done, stem):
    """(sidecar, arrays) of one source shard, its NPZ bound to the sealed DONE.json digest.

    The sealed inventory is the only authority: a shard with no ``DONE.shards`` entry is refused (the mutable
    sidecar never supplies the digest; Codex HOLD on #461), and the NPZ and its sidecar must both match it."""
    sealed = (done.get('shards') or {}).get(stem)
    if not isinstance(sealed, str):
        raise ValueError(f'{stem}: not in the sealed shard inventory (DONE.json shards)')
    meta = json.loads((src / f'{stem}.json').read_text())
    npz = src / f'{stem}.npz'
    if file_sha256(npz) != sealed or meta.get('npz_sha256') != sealed:
        raise ValueError(f'{stem}: source NPZ differs from its sealed digest')
    with np.load(npz) as data:
        return meta, {k: data[k] for k in data.files}


def _by_game(arrays):
    out = {}
    for i, g in enumerate(arrays['game'].tolist()):
        out.setdefault(g, []).append(i)
    return out


def _verified(stem, game_id, v2_rows, ys, arrays, index):
    rows = index.get(game_id, [])
    if len(rows) != len(v2_rows):
        raise ValueError(f'{stem} game {game_id}: {len(v2_rows)} rebuilt rows, the source has {len(rows)}')
    if not rows:   # a game with no sampled row (or a truncated one) in both: nothing to compare
        return rows
    got = np.asarray(v2_rows, dtype=np.float16).reshape(len(rows), -1)
    if (not np.array_equal(got.view(np.uint16), arrays['x'][rows].view(np.uint16))
                      or not np.array_equal(np.asarray(ys, dtype=np.uint8), arrays['y'][rows])):
        raise ValueError(f'{stem} game {game_id}: rebuilt v2 rows differ from the source rows')
    return rows


# ------------------------------------------------------------------------------------------------ native records
def source_policy(done_cfg):
    return done_cfg.get('selected_policy') or done_cfg['policy']


def rebuild_game(record, policy, stride, max_turns, tiles_dtype=None):
    """(game, [(v2 row, v3 row, seat, turn)]) of one move record at end_turn, with no policy decision."""
    import direct_shards
    from catan_ai.bots import make_policy
    from catan_ai.encoding import encode
    from encoding_v3 import context, extend
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    from catan_ai.tiles_value import resolve_dtype_name, use_tiles_dtype
    seed = record['seed']
    with use_tiles_dtype(resolve_dtype_name(tiles_dtype) if tiles_dtype is not None else 'float64'):
        bots = [make_policy(policy, seed * 17 + i + 1) for i in range(4)]
    game = Game.new(record['players'], seed)
    offset, seen, k, rows = seed % stride, set(), 0, []
    moves = direct_shards.record_moves(record)
    while game.winner is None and game.turn < max_turns:
        seat = game.current
        view = Observation.for_policy(game, seat, bots[seat])
        recorded, action, _flags = next(moves, (None, None, None))
        if action is None or recorded != seat:
            raise ValueError(f'seed {seed}: the move record does not match the game')
        if game.phase == 'actions' and action['type'] == 'end_turn' and (game.turn, seat) not in seen:
            seen.add((game.turn, seat))
            if k % stride == offset:
                x2 = encode(view, bots[seat]._world(view))
                rows.append((x2, extend([x2], context(view))[0], seat, game.turn))
            k += 1
        game.apply(seat, action)
    if next(moves, None) is not None or (game.winner, game.turn) != (record['winner'], record['turns']):
        raise ValueError(f'seed {seed}: the move record does not end where the game did')
    return game, rows


def records_shard(args):
    import direct_shards
    from reencode_v2 import write_shard
    src, done, out, stem, seeds, cfg = args
    meta, arrays = source_shard(src, done, stem)
    actions = src / meta['actions_file']
    sealed = (done.get('shard_actions_sha256') or {}).get(stem)
    if not isinstance(sealed, str):
        raise ValueError(f'{stem}: no sealed move-record digest (DONE.json shard_actions_sha256)')
    if file_sha256(actions) != sealed or meta.get('actions_sha256') != sealed:
        raise ValueError(f'{stem}: move record differs from its sealed digest')
    records = direct_shards.read_action_records(actions)
    if [r['seed'] for r in records] != list(range(seeds[0], seeds[1] + 1)):
        raise ValueError(f'{stem}: move records do not cover the shard seed block')
    index, results, started = _by_game(arrays), [], time.perf_counter()
    for record in records:
        game, rows = rebuild_game(record, source_policy(done['config']), cfg['stride'], cfg['max_turns'],
                                  done['config'].get('tiles_dtype'))
        truncated = game.winner is None
        ys = [] if truncated else [int(game.winner == r[2]) for r in rows]
        kept = [] if truncated else rows
        at = _verified(stem, record['seed'], [r[0] for r in kept], ys, arrays, index)
        keys = [(r[3], r[2], float(arrays['leaf'][i]), float(arrays['shared'][i])) for r, i in zip(kept, at)]
        results.append((record['seed'], [r[1] for r in kept], ys, keys,
                        meta['source_sha256'][str(record['seed'])], truncated))
    if sum(len(r[1]) for r in results) != len(arrays['y']):
        raise ValueError(f'{stem}: the source holds rows no record rebuilt')
    name = write_shard(out, meta['split'], int(stem.split('-')[1]), seeds, results)
    return stem, file_sha256(name), len(arrays['y']), time.perf_counter() - started


# ------------------------------------------------------------------------------------------------ catanrl corpus
def catanrl_game_rows(replay, stride, world_of, policy_stub):
    """``catanrl_value_rows.game_rows`` with each sampled row given as (turn, seat, bot, v3 row, won, v2 row)."""
    from catan_ai.encoding import encode
    from encoding_v3 import context, extend
    from catan_ai.observation import Observation
    import catanrl_value_rows as crl
    offset, seen, raw, k = replay['seed'] % stride, set(), [], 0

    def on_end_turn(game, seat):
        nonlocal k
        if game.phase != 'actions' or (game.turn, seat) in seen:
            return
        seen.add((game.turn, seat))
        if k % stride == offset:
            view = Observation.for_policy(game, seat, policy_stub)
            x2 = encode(view, world_of(view))
            raw.append((game.turn, seat, x2, extend([x2], context(view))[0]))
        k += 1

    game, seats = crl.native_replay(replay, on_end_turn)
    bots = {p['color']: p['botId'] for p in replay['players']}
    if bots[seats.color(game.winner)] != replay['winnerBotId']:
        raise crl.NativeReplayError('native winner is not the logged winner bot')
    return [(turn, seat, bots[seats.color(seat)], np.asarray(x3, dtype=np.float16), int(seat == game.winner), x2)
            for turn, seat, x2, x3 in raw]


def catanrl_shard(args):
    import catanrl_value_rows as crl
    src, done, out, split, number, block, items, cfg = args
    stem = f'{split}-{number:04d}'
    meta, arrays = source_shard(src, done, stem)
    world_of, stub = crl.policy_world(cfg['world_policy'])
    index, results, started = _by_game(arrays), [], time.perf_counter()
    for game_id, record, raw in items:
        replay = json.loads(raw)
        if replay['seed'] != record['seed'] or hashlib.sha256(raw).hexdigest() != record['sha256']:
            raise ValueError(f'{record["id"]}: replay differs from its index record')
        rows = catanrl_game_rows(replay, cfg['stride'], world_of, stub)
        _verified(stem, game_id, [r[5] for r in rows], [r[4] for r in rows], arrays, index)
        results.append({'index': game_id, 'id': record['id'], 'sha256': record['sha256'], 'skip': None,
                        'rows': [r[:5] for r in rows]})
    if sum(len(r['rows']) for r in results) != len(arrays['y']):
        raise ValueError(f'{stem}: the source holds rows no replay rebuilt')
    sidecar = crl.write_shard(np, out, split, number, block, results, crl.SEAT_BOTS, compressed=True)
    return stem, sidecar['npz_sha256'], sidecar['rows'], time.perf_counter() - started


def catanrl_jobs(cfg, src, done, out, corpus, shards):
    import catanrl_value_rows as crl
    pending = crl.selected(cfg, Path(corpus), Path(shards))
    size = cfg['shard_games']
    for split in [s for s in ('train', 'test') if s in cfg['split']]:
        lo, n = cfg['split'][split]
        for start in range(0, n, size):
            block = (lo + start, lo + min(start + size, n) - 1)
            items = [next(pending) for _ in range(block[1] - block[0] + 1)]
            if [g for g, _, _ in items] != list(range(block[0], block[1] + 1)):
                raise ValueError(f'{split}: games out of declared order at {block}')
            yield (src, done, out, split, start // size, block, items, cfg)
    if next(pending, None) is not None:
        raise ValueError('surplus corpus games')


# ------------------------------------------------------------------------------------------------ driver
def run(cfg, runs, out, workers, corpus=None, shards=None):
    from artifact_guard import producer_provenance
    if cfg.get('status') != 'ready':
        raise ValueError(f'declaration status is {cfg.get("status")!r}; only "ready" may produce rows')
    src, done = bind_source(cfg, runs)
    started, provenance = time.monotonic(), producer_provenance()
    out.mkdir(parents=True, exist_ok=False)
    if cfg['mode'] == 'records':
        jobs = ((src, done, out, stem, seeds, cfg) for split in cfg['split']
                for stem, seeds in expected_shards(cfg, split).items())
        fn = records_shard
    else:
        jobs, fn = catanrl_jobs(cfg, src, done, out, corpus, shards), catanrl_shard
    written, rows, cpu = {}, 0, 0.0
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        running = set()
        for job in jobs:
            running.add(pool.submit(fn, job))
            if len(running) >= workers:
                finished, running = concurrent.futures.wait(running, return_when=concurrent.futures.FIRST_COMPLETED)
                for f in finished:
                    stem, digest, n, seconds = f.result()
                    written[stem], rows, cpu = digest, rows + n, cpu + seconds
        for f in concurrent.futures.as_completed(running):
            stem, digest, n, seconds = f.result()
            written[stem], rows, cpu = digest, rows + n, cpu + seconds
    if producer_provenance()['source_files'] != provenance['source_files']:
        raise ValueError('source changed while producing; not sealing this shard set')
    config = {**{k: cfg.get(k) for k in DATA_KEYS}, 'encoder': ENCODER}
    sealed = {'kind': 'value-rows-v3', 'config': config, 'declaration': cfg, 'source_done_sha256': cfg['source']['done_sha256'],
              'shards': written, 'rows': rows, 'cpu_s': cpu, 'elapsed_s': time.monotonic() - started,
              'arrays_sha256': hashlib.sha256(''.join(written[k] for k in sorted(written)).encode()).hexdigest(),
              'provenance': provenance}
    with (out / 'DONE.json').open('x') as stream:
        json.dump(sealed, stream, indent=1)
    return sealed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--corpus', type=Path)
    parser.add_argument('--shards', type=Path)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if cfg['mode'] == 'catanrl' and not (args.corpus and args.shards):
        parser.error('--corpus and --shards are required for a catanrl root')
    done = run(cfg, args.runs, args.out, args.workers, args.corpus, args.shards)
    print(json.dumps({k: done[k] for k in ('rows', 'arrays_sha256', 'elapsed_s')}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
