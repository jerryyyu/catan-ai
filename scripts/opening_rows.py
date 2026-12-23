"""Positions of the opening, as one more value-training root, taken from recorded games of our own data batches.

Every other root starts at the end of a seat's first turn, so no net has learned from the sixteen placements before it, and
Release 23 needs a separate placement net (P1) to rank settlements. This root holds every kind of position the setup rule
without P1 (``net_placement``) asks a net about, in the form it asks for them:

    settled     a settlement was placed, its road is still to come     the placing seat's view, marked OPEN
    road placed the road was placed, another seat goes on              the placing seat's view, marked WAIT
    set up      all sixteen pieces are placed, nobody has rolled       every seat's view, marked END as at any end of a turn

so 8 + 8 + 4 rows a game. They are positions and results of all four seats, GoodSettler's included, exactly as in the ends of
turns the plan net already learned from. No row says which move a seat should choose.

``y`` is the game's result. ``target`` is what the net is taught: the lambda-return along the seat's own first ``ENDS`` ends of
turns (the batch's own rows, read by the plan net of Release 23), closing on the result. The opening positions themselves are
left out of the chain, because the plan net knows nothing about them.

The games are ones the batch holds and ``turn_rows`` does not. The batch must be sealed first.

    opening_rows.py extract --config experiments/opening-rows-r22-370k.json --root BATCH --out OUT --workers 28
    opening_rows.py seal    --config experiments/opening-rows-r22-370k.json --root BATCH --out OUT
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import multiprocessing
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import turn_rows as tr  # noqa: E402

ENDS = 20            # ends of turns in the target; the result keeps 0.95 ** 20 = 36% of it
CODE = (*tr.CODE, 'opening_rows.py', 'value_placement.py', 'net_placement.py')
MOMENTS = ('settled', 'road placed', 'set up')


class Setter:
    """Sits in a seat's bridge during setup: answers with the recorded placement and keeps the position after it."""

    needs_history = True

    def __init__(self):
        self.queue, self.rows, self.last = [], [], None

    def choose(self, view, seat):
        from catan_ai.encoding import encode_world
        from catan_ai.unified_planner import UnifiedPlanner
        from encoding_v3 import V3Rows
        from scripts.value_placement import setup_world, spot_row
        from scripts.net_placement import road_row
        from turn_phase import OPEN, WAIT, pose
        action = self.queue.pop(0)
        world = setup_world(type('Counted', (), {'_world': staticmethod(lambda v: UnifiedPlanner._world(None, v))}), view)
        if view.phase == 'setup_settlement':
            row, moment = spot_row(world, seat, action['vertex'], encode_world), OPEN
        else:
            row, moment = road_row(world, seat, tuple(sorted(action['edge'])), encode_world), WAIT
        self.rows.append((seat, int(view.phase == 'setup_road'), pose(V3Rows(view)([row]), moment)[0]))
        self.last = view, world, action
        return action

    def set_up(self):
        """The finished setup from every seat's view, once this seat has placed the last road."""
        from catan_ai.encoding import encode_world
        from encoding_v3 import V3Rows
        view, world, action = self.last
        world.apply(view.seat, action)
        if world.phase.startswith('setup'):
            raise ValueError('setup is not over')
        return [(s, 2, V3Rows(view, s)([encode_world(world, s)])[0]) for s in range(4)]


def positions(replay, watch=None):
    """[(seat, moment number, x)] of one recorded game, in the order the positions came up. ``watch``: a ``Setter`` to use."""
    from scripts import replay_table
    from tools.openhex.board import board_map
    from tools.openhex.decide_counted import R14_POLICY, CountedBridge, local_events
    from tools.openhex.state import Seats, pending_decision
    table = replay_table.open_table(replay)
    board = table.static_board()['board']
    m, seats = board_map(board), Seats(table.colors)
    watch = watch or Setter()
    bridge = {c: CountedBridge(R14_POLICY, seed=0, factory=lambda _s: watch, events_for=local_events(table.client(c)))
              for c in table.colors}
    for entry in replay['actionLog']:
        c, action = entry['color'], entry['action']
        if not action['type'].startswith('placeInitial'):
            break
        if entry['success']:
            state = table.view(c)['state']
            decision, _ = pending_decision(state, c, set())
            watch.queue = tr.engine_steps(action, m, seats)
            bridge[c].decide(state, c, board, game_id='rows', decision=decision, offer=None, trade_answers={})
        replay_table.step(table, entry)
    rows = watch.rows + watch.set_up()
    if [k for _, k, _ in rows] != [0, 1] * 8 + [2] * 4:
        raise ValueError(f'{len(rows)} positions of a setup, not the twenty expected')
    return rows


def _work(job):
    line, ends = job
    import numpy as np
    from vpto_perf_v3_columns import extend_columns
    replay = json.loads(line)
    try:
        plan_value = tr._values()[0]
        rows = positions(replay)
        x = np.concatenate([extend_columns(e['x'], e['ctx']).astype(np.float32) for e in ends])
        value = np.split(plan_value(x), np.cumsum([len(e['turn']) for e in ends])[:-1])
        target = [tr.returns(np, np.r_[0., v], e['y'])[0] for v, e in zip(value, ends)]
        seat = np.array([s for s, *_ in rows])

        def of(values, kind):
            return np.array(values, kind)[seat]
        return replay['seed'], {
            'x': np.stack([r[2] for r in rows]).astype(np.float16), 'y': of([e['y'] for e in ends], np.uint8),
            'target': of(target, np.float32), 'seat': seat.astype(np.int8), 'turn': np.zeros(len(rows), np.int16),
            'moment': np.array([k for _, k, _ in rows], np.uint8), 'final_vp': of([e['final_vp'] for e in ends], ends[0]['final_vp'].dtype),
            'rank': of([e['rank'] for e in ends], ends[0]['rank'].dtype)}, None
    except Exception as exc:  # noqa: BLE001 (named with its game; the shard is then refused as a whole)
        return replay['seed'], None, f'{type(exc).__name__}: {exc}'


def one_shard(np, pool, config, root, out, stem, seeds, ran=None):
    path = out / f'{stem}.npz'
    want = {'inputs_sha256': {k: tr.sha(root / f'{stem}.{k}') for k in tr.INPUTS},
            'code_sha256': {c: tr.sha(ROOT / 'scripts' / c) for c in CODE}, 'lambda': tr.LAMBDA, 'ends': ENDS}
    if path.exists():
        have = json.loads((out / f'{stem}.json').read_text())
        if any(have.get(k) != v for k, v in want.items()) or have['npz_sha256'] != tr.sha(path):
            raise ValueError(f'{path}: made from other inputs or code; use a fresh folder')
        return None
    t0 = time.time()
    producer = json.loads((root / f'{stem}.json').read_text())
    if producer['seeds'] != seeds or producer['npz_sha256'] != want['inputs_sha256']['npz']:
        raise ValueError(f'{stem}: not the declared producer shard')
    with np.load(root / f'{stem}.npz') as z:
        d = {k: z[k] for k in ('x', 'ctx', 'y', 'game', 'seat', 'turn', 'final_vp', 'rank', 'lineup')}
    where = {int(g): np.flatnonzero(d['game'] == g) for g in np.unique(d['game'])}
    jobs, lineup = [], {}
    with gzip.open(root / f'{stem}.replays.jsonl.gz', 'rt') as f:
        for line in f:
            seed = json.loads(line)['seed']
            at, ends = where[seed], []
            for s in range(4):
                i = at[d['seat'][at] == s]
                if not len(i) or (np.diff(d['turn'][i]) <= 0).any():
                    raise ValueError(f'{stem}, game {seed}: the ends of turns of seat {s} are missing or out of order')
                ends.append({**{k: d[k][i[:ENDS]] for k in ('x', 'ctx', 'turn')}, **{k: d[k][i[0]] for k in ('y', 'final_vp', 'rank')}})
            lineup[seed] = d['lineup'][at[0]]
            jobs.append((line, ends))
    if [seeds[0], seeds[1]] != [min(lineup), max(lineup)] or len(lineup) != config['shard_games']:
        raise ValueError(f'{stem}: {len(lineup)} games, not the declared ones')
    parts, bad = [], []
    for seed, rows, error in pool.map(_work, jobs, chunksize=8):
        if error:
            bad.append(f'{seed}: {error}')
            continue
        n = len(rows['y'])
        parts.append({**rows, 'game': np.full(n, seed, np.int64), 'lineup': np.full(n, lineup[seed], np.uint8),
                      'bot': np.zeros(n, np.int16)})
    if bad:
        raise ValueError(f'{stem}: {len(bad)} games could not be re-played: {bad[:3]}')
    arrays = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    arrays['leaf'] = arrays['shared'] = np.full(len(arrays['y']), np.nan, np.float32)
    tmp = out / f'{stem}.tmp.npz'
    np.savez_compressed(tmp, **arrays)
    tmp.rename(path)
    meta = {'split': stem.split('-')[0], 'seeds': seeds, 'rows': len(arrays['y']),
            'row_games': [int(arrays['game'].min()), int(arrays['game'].max())], 'npz_sha256': tr.sha(path),
            'source_sha256': producer['source_sha256'], **want, 'made_by': ran,
            'by_moment': {m: int((arrays['moment'] == i).sum()) for i, m in enumerate(MOMENTS)}}
    (out / f'{stem}.json').write_text(json.dumps(meta))
    return {'shard': stem, 'games': len(jobs), 'rows': meta['rows'], 'seconds': round(time.time() - t0)}


def extract(args, config):
    import numpy as np
    args.out.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ProcessPoolExecutor(args.workers, multiprocessing.get_context('spawn')) as pool:
        ran = pool.submit(tr.engines).result()
        print(json.dumps({'values': ran, 'workers': args.workers}), flush=True)
        for stem, seeds in tr.shard_list(config):
            if args.shards is not None and stem not in args.shards:
                continue
            if (args.out / 'STOP').exists():
                print('stopped by STOP')
                return
            done = one_shard(np, pool, config, args.root, args.out, stem, seeds, {'values': ran, 'workers': args.workers})
            if done:
                print(json.dumps(done), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('do', choices=['extract', 'seal'])
    for name in ('config', 'root', 'out'):
        ap.add_argument(f'--{name}', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--shards', nargs='+')
    args = ap.parse_args(argv)
    {'extract': extract, 'seal': tr.seal}[args.do](args, json.loads(args.config.read_text()))


if __name__ == '__main__':
    main()
