"""Public OpenHex 4p replays of strong-bot tables as native tiles value rows and P1/P15 setup rows.

Declaration: experiments/openhex-replay-data.json. Input: a harvest directory written by
``scripts/openhex_replay_harvest.py`` (``<id>.json`` replays, ``manifest.jsonl`` + ``MANIFEST.json`` with every
replay's SHA-256). Every replay used is re-hashed against the manifest first.

(``scripts/openhex_replay_rows.py`` is the older encoder-v2 path through the bridge's ``reconstruct``, made for the
T9-era OH1 rows; it is unchanged. This producer makes the rows the current nets train on.)

Native replay. Each replay runs through ``catanrl_value_rows.native_replay``: the pinned reference engine re-executes
every logged action (scripted dice, draws and steals; every emitted event must equal the log) and, in lockstep, the
native engine plays the same game through ``Game.apply`` (full legality). After every OpenHex action the two states
must agree on every hand, piece, development card, knight count, award, robber hex, deck and winner. Public games
differ from catanrl self-play in one way the native side must absorb: OpenHex lets the seats owing a discard discard
in any order, the native engine asks them in seat order. ``PublicTable`` moves the discarding seat to the front of
the native discard queue (simultaneous decisions; the resulting state is the same). A game the lockstep cannot
replay (e.g. ``playerLeft``) keeps its index, gives no rows and is listed with its reason; no game is dropped
silently.

Rows (both from the native filtered view, ``Observation.for_policy(game, seat, policy)``, and the declared policy's
card-counted ``_world``; opponents' hands and development cards never enter; test: scrambling them leaves rows equal):

* value (``catanrl_value_rows`` / ``direct_shards`` at ``point=end_turn``, the t15c/t16 root format): at every native
  ``end_turn`` (first per (turn, seat)), the ending seat's view, stride 1; label 1 if the seat won.
* setup (``value-data-catanrl-setup`` / P15 format, ``direct_shards`` at ``point=setup``): after each of the 8 setup
  settlements, the placing seat's view (turn 0); label 1 if the seat won. Extra arrays: ``setup_round`` (0 first,
  1 second settlement) and ``vertex`` (the chosen native vertex: the policy target).

Every row carries ``seat``, ``turn`` and ``bot`` (index into DONE.json ``bots``); all seats are kept, our own bots
(``catanai-*``) included and tagged, so a consumer can drop them by bot id.

Split. Selected games sorted by id; a game is a test game when ``sha256(id)[0] < test_first_byte_below`` (38, the
openhex-rows-v1 rule, so a game held out there is held out here). Train games take ``index_offset ..`` in id order and
test games follow. Shards of ``shard_games`` games; sidecars bind every source replay's SHA-256; ``DONE.json`` binds
every shard's SHA-256, the declaration, per-bot counts and the skipped games (``train_value_v2.iter_shards`` reads
the roots).

    scripts/cython_run.py -- .venv/bin/python scripts/openhex_replay_native_rows.py \\
        --config experiments/openhex-replay-data.json --root pilot --replays runs/openhex-replays --runs runs
    .venv/bin/python scripts/openhex_replay_native_rows.py --config ... --root pilot --replays ... --plan
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts import catanrl_value_rows as cvr  # noqa: E402
from scripts.openhex_replay_harvest import CONFIG_4P, is_strong, verify_manifest  # noqa: E402

PRODUCER = 'scripts/openhex_replay_native_rows.py'
WORLD_POLICY = 'planner_pv2_tiles_p1et_t12dev_explore'
KINDS = {'value': 'openhex-public-native-value-v1', 'setup': 'openhex-public-native-setup-v1'}
POINTS = {'value': 'end_turn', 'setup': 'setup'}
SETUP_DECISIONS = 8
ROW_ERRORS = (cvr.FoldError, cvr.NativeReplayError, ValueError, KeyError)


def text_sha256(lines) -> str:
    return hashlib.sha256('\n'.join(lines).encode()).hexdigest()


def is_test(game_id: str, threshold: int) -> bool:
    return hashlib.sha256(game_id.encode()).digest()[0] < threshold


class PublicTable(cvr.NativeTable):
    """The native lockstep table, accepting OpenHex's any-order discards."""

    def event(self, e, on_end_turn):
        g = self.game
        if e['type'] == 'resourcesDiscarded' and g.phase == 'discard':
            seat = self.seat(e['player'])
            if seat in g.discard_remaining and g.current != seat and not self.discards.get(g.current):
                g.discard_remaining = {seat: g.discard_remaining[seat],
                                       **{s: n for s, n in g.discard_remaining.items() if s != seat}}
                g.current = seat
        return super().event(e, on_end_turn)


def native_replay(replay, on_end_turn=None, on_compared=None):
    return cvr.native_replay(replay, on_end_turn, on_compared, table_type=PublicTable)


def game_rows(replay, world_of, stub):
    """(value rows, setup rows, stats) of one replay. Value rows: (turn, seat, botId, x, won); setup rows add
    (setup_round, vertex)."""
    from catan_ai.encoding import encode
    from catan_ai.observation import Observation
    value, setup, seen, placed = [], [], set(), Counter()

    def features(game, seat):
        view = Observation.for_policy(game, seat, stub)
        return np.asarray(encode(view, world_of(view)), dtype=np.float16)

    def on_end_turn(game, seat):
        if game.phase != 'actions' or (game.turn, seat) in seen:
            return
        seen.add((game.turn, seat))
        value.append((game.turn, seat, features(game, seat)))

    def on_compared(table, _state, j):
        event = replay['events'][j]
        if event['type'] != 'setupSettlementPlaced':
            return
        seat, game = table.seat(event['player']), table.game
        if game.phase != 'setup_road' or game.current != seat:
            raise cvr.NativeReplayError(f'event {j}: setup settlement left native phase {game.phase} seat {game.current}')
        setup.append((0, seat, features(game, seat), placed[seat], table.vertex(event['vertex'])))
        placed[seat] += 1

    started = time.perf_counter()
    game, seats = native_replay(replay, on_end_turn, on_compared)
    if len(setup) != SETUP_DECISIONS or set(placed.values()) != {2}:
        raise cvr.NativeReplayError(f'{len(setup)} setup settlements')
    bots = {p['color']: p['botId'] for p in replay['players']}
    if bots[seats.color(game.winner)] != replay['winnerBotId']:
        raise cvr.NativeReplayError('native winner is not the logged winner bot')

    def bot(seat):
        return bots[seats.color(seat)]
    value_rows = [(t, s, bot(s), x, int(s == game.winner)) for t, s, x in value]
    setup_rows = [(t, s, bot(s), x, int(s == game.winner), k, v) for t, s, x, k, v in setup]
    return value_rows, setup_rows, {'end_turns': len(value), 'turns': game.turn, 'winner': game.winner,
                                    'seconds': time.perf_counter() - started}


# ------------------------------------------------------------------------------------------------- selection
def selection_reason(replay: dict, gid: str):
    """None when the replay is a declared game, else why not."""
    if replay.get('gameId') != gid:
        return f'gameId {replay.get("gameId")!r}'
    if replay.get('status') != 'completed' or not replay.get('winnerBotId'):
        return f'status {replay.get("status")!r} winner {replay.get("winnerBotId")!r}'
    if replay.get('config') != CONFIG_4P or len(replay.get('turnOrder') or []) != 4 or len(replay.get('players') or []) != 4:
        return 'not a 4-seat game under the declared config'
    if not any(is_strong(p.get('name', '')) for p in replay['players']):
        return 'no strong bot at the table'
    return None


def select(replays: Path, threshold: int, ids=None) -> dict:
    """The declared games among the harvest (or among ``ids``): train then test, sorted by id, plus exclusions."""
    kept = verify_manifest(replays, ids)
    chosen, excluded = [], {}
    for gid in sorted(ids if ids is not None else kept):
        why = selection_reason(json.loads((replays / f'{gid}.json').read_bytes()), gid)
        if why:
            excluded[gid] = why
        else:
            chosen.append(gid)
    train = [g for g in chosen if not is_test(g, threshold)]
    test = [g for g in chosen if is_test(g, threshold)]
    return {'train': train, 'test': test, 'sha256': {g: kept[g]['sha256'] for g in chosen},
            'game_ids_sha256': text_sha256(chosen), 'test_ids_sha256': text_sha256(test), 'excluded': excluded}


def declared_ids(root: dict):
    """The root's declared game ids (train + test), or None before they are declared (the whole harvest)."""
    ids = root.get('game_ids') or {}
    return (ids['train'] + ids['test']) if ids else None


def check_root(cfg: dict, root: dict, sel: dict) -> dict:
    """The root's declared ids, hashes and split must be the selection's; returns {split: [first, count]}."""
    if root.get('game_ids') and (root['game_ids'].get('train') != sel['train'] or root['game_ids'].get('test') != sel['test']):
        raise ValueError('the harvest selection differs from the declared game id lists')
    got = {'games': len(sel['train']) + len(sel['test']), 'game_ids_sha256': sel['game_ids_sha256'],
           'test_ids_sha256': sel['test_ids_sha256']}
    differ = {k: (root.get(k), v) for k, v in got.items() if root.get(k) != v}
    lo = root['index_offset']
    split = {'train': [lo, len(sel['train'])], 'test': [lo + len(sel['train']), len(sel['test'])]}
    if differ or root.get('split') != split:
        raise ValueError(f'selection differs from the declaration: {differ} split {split} vs {root.get("split")}')
    return split


# ------------------------------------------------------------------------------------------------- output
def write_shard(out: Path, kind: str, split: str, number: int, block, results, bot_ids):
    """One shard (``train_value_v2`` format: x, y, game, leaf/shared NaN, plus seat, turn, bot; setup adds
    setup_round and vertex) and its sidecar binding the NPZ and every source replay."""
    from catan_ai.encoding import size
    from train_value_v2 import file_sha256, shard_stats
    rows = [(r['index'], row) for r in results for row in r[kind]]
    n = len(rows)
    width = size()   # explicit: a shard whose games were all skipped has no row to infer it from
    x = np.asarray([row[3] for _, row in rows], dtype=np.float16) if n else np.zeros((0, width), dtype=np.float16)
    if x.shape != (n, width):
        raise ValueError(f'{kind} rows have shape {x.shape}, encoder width {width}')
    arrays = {'x': x,
              'y': np.asarray([row[4] for _, row in rows], dtype=np.uint8),
              'game': np.asarray([g for g, _ in rows], dtype=np.int32),
              'leaf': np.full(n, np.nan, dtype=np.float32), 'shared': np.full(n, np.nan, dtype=np.float32),
              'seat': np.asarray([row[1] for _, row in rows], dtype=np.int8),
              'turn': np.asarray([row[0] for _, row in rows], dtype=np.int16),
              'bot': np.asarray([bot_ids[row[2]] for _, row in rows], dtype=np.int16)}
    if kind == 'setup':
        arrays['setup_round'] = np.asarray([row[5] for _, row in rows], dtype=np.int8)
        arrays['vertex'] = np.asarray([row[6] for _, row in rows], dtype=np.int16)
    name = out / f'{split}-{number:04d}.npz'
    with name.open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    sidecar = {'split': split, 'seeds': list(block), **shard_stats(arrays), 'npz_sha256': file_sha256(name),
               'source_sha256': {str(r['index']): r['sha256'] for r in results},
               'game_ids': {str(r['index']): r['id'] for r in results},
               'skipped_games': {str(r['index']): r['skip'] for r in results if r['skip']}}
    with name.with_suffix('.json').open('x') as stream:
        json.dump(sidecar, stream, sort_keys=True)
    return sidecar


def convert(job, world_of, stub):
    index, gid, path, sha = job
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f'{gid}: replay bytes differ from the harvest manifest')
    replay = json.loads(raw)
    base = {'index': index, 'id': gid, 'sha256': sha, 'players': [(p['botId'], p['name']) for p in replay['players']],
            'winner_bot': replay['winnerBotId']}
    try:
        value, setup, stats = game_rows(replay, world_of, stub)
    except ROW_ERRORS as exc:
        return {**base, 'value': [], 'setup': [], 'skip': f'{type(exc).__name__}: {exc}'[:400]}
    return {**base, 'value': value, 'setup': setup, 'skip': None, 'stats': stats}


def bot_table(results) -> tuple[dict, list]:
    names, seats, wins, rows = {}, Counter(), Counter(), {k: Counter() for k in KINDS}
    for r in results:
        for bot, name in r['players']:
            names[bot] = name
            if not r['skip']:
                seats[bot] += 1
                wins[bot] += int(bot == r['winner_bot'])
        for kind in KINDS:
            for row in r[kind]:
                rows[kind][row[2]] += 1
    ids = {b: k for k, b in enumerate(sorted(names))}
    table = [{'bot': ids[b], 'botId': b, 'name': names[b], 'seats': seats[b], 'wins': wins[b],
              'value_rows': rows['value'][b], 'setup_rows': rows['setup'][b]} for b in sorted(names)]
    return ids, table


def run(cfg: dict, root_name: str, replays: Path, runs: Path, log=print, require_clean=True) -> dict:
    """Convert the declared root into ``runs/<out.value>`` and ``runs/<out.setup>`` (neither may exist)."""
    from artifact_guard import producer_provenance
    from catan_ai.engine import BACKEND
    from scripts.openhex_build import verify
    from tools.openhex.arena import source_revision
    if cfg.get('producer') != PRODUCER or cfg.get('world_policy') != WORLD_POLICY:
        raise ValueError('not an openhex_replay_native_rows declaration')
    root = cfg['roots'][root_name]
    if root.get('status') != 'ready':
        raise ValueError(f'root {root_name} status is {root.get("status")!r}; only "ready" may produce rows')
    source = source_revision()
    if require_clean and (BACKEND != 'cython' or source['dirty']):
        raise ValueError('a clean Cython producer is required')
    engine = verify()
    if engine['commit'] != cfg['openhex_commit']:
        raise ValueError('reference engine differs from the declared OpenHex commit')
    sel = select(replays, cfg['test_first_byte_below'], declared_ids(root))
    split = check_root(cfg, root, sel)
    outs = {kind: runs / root['out'][kind] for kind in KINDS}
    for path in outs.values():
        path.mkdir(parents=True, exist_ok=False)
    started, provenance = time.monotonic(), producer_provenance()
    world_of, stub = cvr.policy_world(WORLD_POLICY)
    order = sel['train'] + sel['test']
    jobs = [(split['train'][0] + k, g, str(replays / f'{g}.json'), sel['sha256'][g]) for k, g in enumerate(order)]
    results = []
    for n, job in enumerate(jobs):
        results.append(convert(job, world_of, stub))
        if (n + 1) % 25 == 0:
            log(json.dumps({'games': n + 1, 'of': len(jobs), 'seconds': round(time.monotonic() - started)}))
    bot_ids, table = bot_table(results)
    size = cfg['shard_games']
    written = {kind: {} for kind in KINDS}
    rows = {kind: {} for kind in KINDS}
    for name, (lo, n) in split.items():
        for kind in KINDS:
            rows[kind][name] = 0
        for start in range(0, n, size):
            block = (lo + start, lo + min(start + size, n) - 1)
            chunk = results[block[0] - split['train'][0]: block[1] - split['train'][0] + 1]
            if [r['index'] for r in chunk] != list(range(block[0], block[1] + 1)):
                raise ValueError(f'{name}: games out of order at {block}')
            for kind in KINDS:
                side = write_shard(outs[kind], kind, name, start // size, block, chunk, bot_ids)
                written[kind][f'{name}-{start // size:04d}'] = side['npz_sha256']
                rows[kind][name] += side['rows']
    if source_revision() != source:
        raise ValueError('the producer changed during conversion; not sealing')
    skipped = {r['id']: r['skip'] for r in results if r['skip']}
    pin = {k: root[k] for k in ('games', 'game_ids_sha256', 'test_ids_sha256', 'index_offset')}
    pin.update(manifest_sha256=hashlib.sha256((replays / 'MANIFEST.json').read_bytes()).hexdigest(),
               replays_sha256=text_sha256(f'{g} {sel["sha256"][g]}' for g in order))
    done = {}
    for kind in KINDS:
        doc = {'kind': KINDS[kind], 'config': {'roots': [pin], 'point': POINTS[kind], 'stride': 1, 'max_turns': None,
                                               'shard_games': size, 'split': split},
               'declaration': cfg, 'root': root_name, 'world_policy': WORLD_POLICY, 'openhex': engine,
               'shards': written[kind], 'rows': rows[kind], 'games': len(results),
               'games_with_rows': sum(1 for r in results if not r['skip']), 'skipped_games': skipped,
               'excluded_games': sel['excluded'], 'bots': table,
               'arrays_sha256': hashlib.sha256(''.join(written[kind][k] for k in sorted(written[kind])).encode()).hexdigest(),
               'replay_cpu_s': sum((r.get('stats') or {}).get('seconds', 0.0) for r in results),
               'elapsed_s': time.monotonic() - started, 'backend': BACKEND, 'provenance': provenance}
        with (outs[kind] / 'DONE.json').open('x') as stream:
            json.dump(doc, stream, indent=1)
        done[kind] = doc
    return done


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--config', type=Path, default=ROOT / 'experiments' / 'openhex-replay-data.json')
    parser.add_argument('--root', required=True)
    parser.add_argument('--replays', type=Path, required=True, help='harvest directory (openhex_replay_harvest.py)')
    parser.add_argument('--runs', type=Path, default=ROOT / 'runs')
    parser.add_argument('--plan', action='store_true', help='print the selection a declaration must record; write nothing')
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text())
    if args.plan:
        sel = select(args.replays, cfg['test_first_byte_below'], declared_ids(cfg['roots'][args.root]))
        print(json.dumps({'games': len(sel['train']) + len(sel['test']), 'train': len(sel['train']),
                          'test': len(sel['test']), 'game_ids_sha256': sel['game_ids_sha256'],
                          'test_ids_sha256': sel['test_ids_sha256'], 'excluded': sel['excluded'],
                          'game_ids': {'train': sel['train'], 'test': sel['test']}}, indent=1))
        return 0
    done = run(cfg, args.root, args.replays, args.runs)
    print(json.dumps({k: {f: d[f] for f in ('games', 'games_with_rows', 'rows', 'arrays_sha256', 'elapsed_s')}
                      for k, d in done.items()}, indent=1))
    print(json.dumps({'skipped': done['value']['skipped_games']}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
