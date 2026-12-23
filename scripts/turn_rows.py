"""Positions inside turns, as one more value-training root, taken from recorded games of our own data batches.

The batches store the end of every turn. The turn net (``two_nets``) also needs the positions our seats decided from inside
turns. Each recorded game is re-played on a fresh table (``replay_table``: the event log must match exactly), and before
every decision of one of OUR seats after setup its own card-counted view is encoded, marked with its moment
(``turn_phase``): a turn in progress is ACT, and a refused offer adds a WAIT row, the same position with the offer gone.
Other decisions keep their own phase (roll, discard, robber, steal, free roads, a reply). GoodSettler's decisions are never
read.

``y`` is the game's result, as in every root. ``target`` is what the net is taught: the lambda-return along the seat's
chain of positions (its ends of turns included, taken from the batch's own rows), with the value of each position read by
the net that serves it in Release 23: the plan net at ends of turns, the turn net inside turns.

The output is an ordinary sealed root (``row_stream``): encoder-v3 rows, one shard per producer shard, same stems and
seeds. ``extract`` works on finished producer shards while the batch still runs. A shard is finished when the batch has
written its ``ok/`` record, the last thing it writes; the files must be the ones that record names. ``seal`` runs once the
batch is sealed, and refuses unless every input byte is still the one the batch's DONE.json names (a shard the batch
quarantined and played again is not).

    turn_rows.py extract --config experiments/turn-rows-r22-100k.json --root BATCH --out OUT --workers 2 [--follow]
    turn_rows.py seal    --config experiments/turn-rows-r22-100k.json --root BATCH --out OUT
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

LAMBDA = 0.95        # a position, about three own turns: as the turn net's own training (#662)
INPUTS = ('npz', 'json', 'games.jsonl.gz', 'replays.jsonl.gz')
CODE = ('turn_rows.py', 'turn_phase.py', 'replay_table.py', 'encoding_v3.py', 'two_nets.py')
SKIP = ('cancelTrade', 'withdrawTradeAnswer', 'counterTrade', 'leaveGame')
END = 'end of turn'
WAIT_S = 60          # --follow: how often to look for newly finished shards


# ------------------------------------------------------------------------------------------------ one game
def engine_steps(action, m, seats):
    """The engine actions a recorded OpenHex action stands for, in the order the bridge asks for them."""
    from tools.openhex.board import RESOURCE, cube, pair_of
    t = action['type']

    def res(bundle):
        return {RESOURCE[r].value: int(n) for r, n in bundle.items() if n}
    if t in ('placeInitialSettlement', 'buildSettlement'):
        return [{'type': 'build_settlement', 'vertex': m.vertex_to_engine[cube(action['vertex'])]}]
    if t == 'buildCity':
        return [{'type': 'build_city', 'vertex': m.vertex_to_engine[cube(action['vertex'])]}]
    if t in ('placeInitialRoad', 'buildRoad', 'placeFreeRoad'):
        return [{'type': 'build_road', 'edge': list(m.edge(pair_of(action)))}]
    if t == 'moveRobber':
        return [{'type': 'move_robber', 'tile': m.hex_to_tile[cube(action['hex'])]}]
    if t == 'playKnight':
        return [{'type': 'play_development', 'card': 'knight'},
                {'type': 'move_robber', 'tile': m.hex_to_tile[cube(action['hex'])]}]
    if t == 'stealFromPlayer':
        return [{'type': 'steal', 'victim': seats.engine(action['target'])}]
    if t == 'playMonopoly':
        return [{'type': 'play_development', 'card': 'monopoly', 'resource': RESOURCE[action['resource']].value}]
    if t == 'playYearOfPlenty':
        return [{'type': 'play_development', 'card': 'year_of_plenty',
                 'resources': [RESOURCE[r].value for r in action['resources']]}]
    if t == 'playRoadBuilding':
        return [{'type': 'play_development', 'card': 'road_building'}]
    if t == 'discardResources':
        return [{'type': 'discard', 'resource': r} for r, n in res(action['resources']).items() for _ in range(n)]
    if t == 'tradeWithBank':
        (give, _), = res(action['offering']).items()
        (get, _), = res(action['requesting']).items()
        return [{'type': 'bank_trade', 'give': give, 'receive': get}]
    if t == 'proposeTrade':
        return [{'type': 'offer_trade', 'give': res(action['offering']), 'receive': res(action['requesting'])}]
    simple = {'rollDice': 'roll', 'endTurn': 'end_turn', 'buyDevCard': 'buy_development', 'acceptTrade': 'accept_trade',
              'confirmTrade': 'accept_trade', 'rejectTrade': 'reject_trade'}
    return [{'type': simple[t]}]


class Watcher:
    """Sits in the seat's bridge: answers with the recorded moves and keeps a row of every position it is asked about."""

    needs_history = True

    def __init__(self):
        self.queue, self.rows = [], []

    def choose(self, view, seat):
        import numpy as np
        from catan_ai.encoding import encode
        from catan_ai.unified_planner import UnifiedPlanner
        from encoding_v3 import context, extend
        import turn_phase as tp
        action = self.queue.pop(0)
        if action['type'] == 'offer_trade':
            action = {**action, 'recipient': min(s for s in range(4) if s != seat)}
        if not view.phase.startswith('setup'):
            x = extend([encode(view, UnifiedPlanner._world(None, view))], context(view)).astype(np.float32)
            if view.phase == 'actions':
                tp.pose(x, tp.ACT)
            self.rows.append((view.turn, view.phase, x[0]))
            if action['type'] == 'reject_trade':
                self.rows.append((view.turn, 'waiting', tp.pose(x.copy(), tp.WAIT)[0]))
        return action


def positions(replay, ours):
    """{seat: [(turn, moment, x)]} in the order each of ``ours`` (seat numbers) met them."""
    from scripts import replay_table
    from tools.openhex.board import board_map
    from tools.openhex.decide_counted import R14_POLICY, CountedBridge, local_events
    from tools.openhex.state import Seats, pending_decision, standing_offer
    table = replay_table.open_table(replay)
    board = table.static_board()['board']
    m, seats = board_map(board), Seats(table.colors)
    watch = {table.colors[s]: Watcher() for s in ours}
    bridge = {c: CountedBridge(R14_POLICY, seed=0, factory=lambda _s, c=c: watch[c], events_for=local_events(table.client(c)))
              for c in watch}
    for entry in replay['actionLog']:
        c, action = entry['color'], entry['action']
        if c in watch and entry['success'] and action['type'] not in SKIP:
            ask(table, c, action, bridge[c], watch[c], board, m, seats, pending_decision, standing_offer)
        replay_table.step(table, entry)
    replay_table.finish(table, replay)
    return {table.colors.index(c): w.rows for c, w in watch.items()}


def ask(table, c, action, bridge, watcher, board, m, seats, pending_decision, standing_offer):
    t = action['type']
    me = next(p for p in table.state.players if p.color.value == c)
    if t == 'rollDice' and not any(me.dev_cards.values()):
        return   # one legal move
    offer = None
    if t in ('acceptTrade', 'rejectTrade', 'confirmTrade'):
        trade = next(x for x in table.state.trades if x.trade_id == action['tradeId'])
        if t == 'confirmTrade' and trade.counter_to is None:
            return   # the driver's confirmation of our own offer
        if any(me.hand.get(r, 0) < n for r, n in trade.requesting.items()):
            return   # only a rejection is legal
    state = table.view(c)['state']
    if t in ('acceptTrade', 'rejectTrade', 'confirmTrade'):
        decision = 'trade_response'
        offer = standing_offer(next(x for x in state['trades'] if x['tradeId'] == action['tradeId']))
    else:
        decision, _ = pending_decision(state, c, {x['tradeId'] for x in state.get('trades') or []})
    watcher.queue = engine_steps(action, m, seats)
    bridge.decide(state, c, board, game_id='rows', decision=decision, offer=offer, trade_answers={})
    if watcher.queue:
        raise ValueError(f'{t}: {len(watcher.queue)} recorded steps were not asked for')


def returns(np, value, result, lam=LAMBDA):
    """The lambda-return of each position of one seat's chain: what followed, closing on the game's result."""
    out, after = np.empty(len(value)), float(result)
    for k in range(len(value) - 1, -1, -1):
        out[k] = after
        after = (1 - lam) * value[k] + lam * after
    return out


def chain(np, rows, ends):
    """(order over rows then ends, is-end) of one seat: a turn's decisions as they were made, then its end."""
    turn = np.r_[[t for t, *_ in rows], ends['turn']].astype(np.int64)
    is_end = np.r_[np.zeros(len(rows), bool), np.ones(len(ends['turn']), bool)]
    order = np.lexsort((np.arange(len(turn)), is_end, turn))
    return order, is_end[order]


def game_rows(np, replay, ours, ends, plan_value, turn_value):
    """Arrays of one game's rows. ``ends``: {seat: the batch's end-of-turn rows of that seat (v3 x, turn, y, final_vp,
    rank)}; ``plan_value`` / ``turn_value``: rows -> P(win)."""
    parts = []
    for seat, rows in sorted(positions(replay, ours).items()):
        e = ends[seat]
        if not rows:
            continue
        x = np.stack([r[2] for r in rows])
        order, is_end = chain(np, rows, e)
        value = np.r_[turn_value(x), plan_value(e['x'])][order]
        target = returns(np, value, e['y'][0])
        back = np.empty(len(order))
        back[order] = target
        n = len(rows)
        parts.append({'x': x.astype(np.float16), 'y': np.full(n, e['y'][0], np.uint8), 'target': back[:n].astype(np.float32),
                      'seat': np.full(n, seat, np.int8), 'turn': np.array([r[0] for r in rows], np.int16),
                      'moment': np.array([MOMENTS.index(r[1]) for r in rows], np.uint8),
                      'final_vp': np.repeat(e['final_vp'][:1], n, 0), 'rank': np.repeat(e['rank'][:1], n)})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


MOMENTS = ('roll', 'actions', 'discard', 'robber', 'steal', 'trade_response', 'free_roads', 'waiting')
_NETS = {}


def _values():
    """(plan net, turn net) of Release 23 as rows -> P(win), the pinned pair, once per worker."""
    if not _NETS:
        import numpy as np
        from tiles_value_v3 import TilesValueNetV3
        from two_nets import PAIR, PLAN, TURN, check_pair
        check_pair(PAIR[PLAN][0])
        nets = {net: TilesValueNetV3(str(ROOT / PAIR[net][0]), dtype='float32') for net in (PLAN, TURN)}
        _NETS['loaded'] = nets
        _NETS['pair'] = tuple(lambda x, net=net: 1 / (1 + np.exp(-net.logits(x).astype(np.float64))) for net in nets.values())
    return _NETS['pair']


def engines():
    """What reads the values in a worker: each net's weights, precision and kernel, and the thread budget. Refused unless
    both run float32 on Accelerate, as Release 23's screened seat."""
    import os
    import platform
    _values()
    out = {'host': platform.node(), 'threads': {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')},
           'nets': {name: {'npz_sha256': net.meta['npz_sha256'], 'dtype': net.dtype_name,
                           'kernel': 'accelerate' if net._native_engine is not None else 'numpy'}
                    for name, net in _NETS['loaded'].items()}}
    wrong = {n: v for n, v in out['nets'].items() if (v['dtype'], v['kernel']) != ('float32', 'accelerate')}
    if wrong:
        raise ValueError(f'the values must come from float32 Accelerate nets, not {wrong}')
    return out


def _work(job):
    line, ours, ends = job
    import numpy as np
    from vpto_perf_v3_columns import extend_columns
    replay = json.loads(line)
    for e in ends.values():
        e['x'] = extend_columns(e['x'], e.pop('ctx')).astype(np.float32)
    try:
        return replay['seed'], game_rows(np, replay, ours, ends, *_values()), None
    except Exception as exc:  # noqa: BLE001 (named with its game; the shard is then refused as a whole)
        return replay['seed'], None, f'{type(exc).__name__}: {exc}'


# ------------------------------------------------------------------------------------------------ shards
def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def shard_list(config):
    """[(stem, [first seed, last seed])] the declaration asks for: whole producer shards, stems and seeds unchanged."""
    size = config['shard_games']
    out = []
    for split, (first, n) in config['split'].items():
        base = config['producer_split'][split]
        if (first - base) % size or n % size:
            raise ValueError(f'{split}: rows come in whole producer shards')
        out += [(f'{split}-{(s - base) // size:04d}', [s, s + size - 1]) for s in range(first, first + n, size)]
    return out


def finished(root, stem):
    """Whether the batch has recorded this shard as finished. Files alone prove nothing: until then they may be deleted."""
    return (root / 'ok' / f'{stem}.json').exists()


def one_shard(np, pool, config, root, out, stem, seeds, ran=None):
    path = out / f'{stem}.npz'
    recorded = json.loads((root / 'ok' / f'{stem}.json').read_text())['sha256']
    want = {'inputs_sha256': {k: sha(root / f'{stem}.{k}') for k in INPUTS},
            'code_sha256': {c: sha(ROOT / 'scripts' / c) for c in CODE}, 'lambda': LAMBDA}
    differ = [k for k in INPUTS if want['inputs_sha256'][k] != recorded[k]]
    if differ:
        raise ValueError(f'{stem}: its {differ} are not the files the batch recorded')
    if path.exists():
        have = json.loads((out / f'{stem}.json').read_text())
        if any(have.get(k) != v for k, v in want.items()) or have['npz_sha256'] != sha(path):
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
    with gzip.open(root / f'{stem}.replays.jsonl.gz', 'rt') as f, gzip.open(root / f'{stem}.games.jsonl.gz', 'rt') as g:
        for line, row in zip(f, g, strict=True):
            row = json.loads(row)
            ours = [s for s, bot in enumerate(row['seats']) if bot == 'ours']
            at = where[row['seed']]
            lineup[row['seed']] = d['lineup'][at[0]]
            ends = {}
            for s in ours:
                i = at[d['seat'][at] == s]
                ends[s] = {k: d[k][i] for k in ('x', 'ctx', 'y', 'turn', 'final_vp', 'rank')}
            if ours:
                jobs.append((line, ours, ends))
    parts, bad = [], []
    for seed, rows, error in pool.map(_work, jobs, chunksize=2):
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
            'row_games': [int(arrays['game'].min()), int(arrays['game'].max())], 'npz_sha256': sha(path),
            'source_sha256': producer['source_sha256'], **want, 'made_by': ran,
            'by_moment': {m: int((arrays['moment'] == i).sum()) for i, m in enumerate(MOMENTS)}}
    (out / f'{stem}.json').write_text(json.dumps(meta))
    return {'shard': stem, 'games': len(jobs), 'rows': meta['rows'], 'seconds': round(time.time() - t0)}


def extract(args, config):
    import numpy as np
    args.out.mkdir(parents=True, exist_ok=True)
    todo = [s for s in shard_list(config) if args.shards is None or s[0] in args.shards]
    with concurrent.futures.ProcessPoolExecutor(args.workers, multiprocessing.get_context('spawn')) as pool:
        ran = pool.submit(engines).result()
        print(json.dumps({'values': ran, 'workers': args.workers}), flush=True)
        while todo:
            if (args.out / 'STOP').exists():   # looked at before every shard and at every poll, also when idle
                print('stopped by STOP')
                return
            ready = next((s for s in todo if finished(args.root, s[0])), None)
            if ready is None:
                if not args.follow:
                    raise SystemExit(f'{len(todo)} shards are not finished yet, first {todo[0][0]} (--follow waits)')
                time.sleep(WAIT_S)
                continue
            done = one_shard(np, pool, config, args.root, args.out, *ready, {'values': ran, 'workers': args.workers})
            if done:
                print(json.dumps(done), flush=True)
            todo.remove(ready)


def seal(args, config):
    """Bind the finished rows to the finished batch, and write the root's DONE.json."""
    batch = json.loads((args.root / 'DONE.json').read_text())
    shards, code = {}, set()
    for stem, seeds in shard_list(config):
        meta = json.loads((args.out / f'{stem}.json').read_text())
        sealed = batch['shard_files_sha256'][stem]
        differ = [k for k in INPUTS if meta['inputs_sha256'][k] != sealed[k]]
        if differ or meta['seeds'] != seeds or sha(args.out / f'{stem}.npz') != meta['npz_sha256']:
            raise ValueError(f'{stem}: its inputs {differ} are not the sealed batch\'s, or its rows changed')
        shards[stem] = meta['npz_sha256']
        code.add(json.dumps([meta['code_sha256'], meta['made_by']['values']['nets']], sort_keys=True))
    if len(code) != 1:
        raise ValueError('the shards were made by different code or nets')
    if {p.stem for p in args.out.glob('*.npz')} != set(shards):
        raise ValueError(f'{args.out} holds other shards as well')
    code_sha256, nets = json.loads(code.pop())
    done = {'config': config, 'shards': shards, 'code_sha256': code_sha256, 'nets': nets,
            'batch_done_sha256': sha(args.root / 'DONE.json'),
            'arrays_sha256': hashlib.sha256(''.join(shards[s] for s in sorted(shards)).encode()).hexdigest()}
    (args.out / 'DONE.json').write_text(json.dumps(done, indent=1))
    print(json.dumps({'shards': len(shards), 'done_sha256': sha(args.out / 'DONE.json')}))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('do', choices=['extract', 'seal'])
    for name in ('config', 'root', 'out'):
        ap.add_argument(f'--{name}', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--shards', nargs='+')
    ap.add_argument('--follow', action='store_true', help='wait for shards the batch has not finished yet')
    args = ap.parse_args(argv)
    {'extract': extract, 'seal': seal}[args.do](args, json.loads(args.config.read_text()))


if __name__ == '__main__':
    main()
