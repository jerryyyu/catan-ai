"""Decision rows for the joint policy + value network from recorded OpenHex games.

Each replay is re-played action by action in a fresh ``LocalTable(seed)`` (its event log must reproduce the recorded
one). Before every successful action of a seat our planner played, the recorded move is asked back through that
seat's own ``CountedBridge`` with a teacher policy, so a row is built from exactly the filtered, card-counted view the
seat had. A row is one decision with at least two legal options:

    x        float16 [1797 + EXTRA]  ``joint_pv.input_row``
    legal    packed bits [324]       ``joint_pv.options`` (an offer already made this turn is not legal)
    label    int16                   the search's final move
    played   int16                   the move on the board (differs from ``label`` only where relabelled)
    win      uint8                   the seat won the game
    game, seat, turn, phase, lineup

Relabelling. The recordings are Release 20's; Release 21 adds the closer, leader denial, no offers at 8 public points
and value-net discards (``r20_closer_dc`` arm C). ``--relabel`` asks an arm C planner at every decision those rules own:
a discard, an answerable trade offer, and any own-turn decision at 7+ victory points, where the closer's winning line
replaces the recorded move. An offer recorded at 8+ public points has no Release 21 counterpart short of a full search,
so it is dropped. Every other recorded move is the search's final move already.

One output folder belongs to one request (``EXTRACT.json``: producer root, shards, games per shard, settings and code): the
two hosts' roots share shard names, and a smaller request would leave the larger one's parts behind. ``DONE.json`` lists
the finished request's parts, and the trainer takes a folder only when it holds exactly those. A finished part is reused only when its receipt names the same source files, slice, settings and code
and its own bytes; anything else is refused, never overwritten.

    python scripts/cython_run.py -- env CATAN_TILES_ACCEL=1 python scripts/joint_pv_extract.py \\
        --root ROOT --shards train-0000 --games 1000 --out OUT --workers 5 --relabel
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import multiprocessing
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import joint_pv as jp  # noqa: E402

STEM = 'checkpoints/value-c01vm'
CHUNK = 250                # games per output file
SOURCES = ('replays.jsonl.gz', 'games.jsonl.gz')
CODE = ('joint_pv.py', 'joint_pv_extract.py', 'r20_closer_dc.py')   # what decides a row
LINEUPS = ('self', 'gs3', 'mix_2v2')
SKIP = ('cancelTrade', 'withdrawTradeAnswer', 'counterTrade', 'leaveGame')


def engine_steps(action, m, seats, view_offer=None):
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
        order = sorted((RESOURCE[r].value for r in action['resources']), key=jp.RES.index)
        return [{'type': 'play_development', 'card': 'year_of_plenty', 'resources': order}]
    if t == 'playRoadBuilding':
        return [{'type': 'play_development', 'card': 'road_building'}]
    if t == 'tradeWithBank':
        give, = res(action['offering'])
        want, = res(action['requesting'])
        return [{'type': 'bank_trade', 'give': give, 'receive': want}]
    if t == 'discardResources':
        return [{'type': 'discard', 'resource': r} for r, n in res(action['resources']).items() for _ in range(n)]
    if t == 'proposeTrade':
        return [{'type': 'offer_trade', 'recipient': None, 'give': res(action['offering']),
                 'receive': res(action['requesting'])}]
    return [{'type': {'rollDice': 'roll', 'endTurn': 'end_turn', 'buyDevCard': 'buy_development',
                      'acceptTrade': 'accept_trade', 'confirmTrade': 'accept_trade',
                      'rejectTrade': 'reject_trade'}[t]}]


class Teacher:
    """One seat's policy: answers with the queued recorded moves and keeps a row per real decision."""

    def __init__(self, bot, relabel):
        self.bot, self.relabel = bot, relabel
        self.queue, self.rows, self.turn, self.made = [], [], None, []
        self.counts = {}

    def count(self, name):
        self.counts[name] = self.counts.get(name, 0) + 1

    def choose(self, view, seat):
        if view.turn != self.turn:
            self.turn, self.made = view.turn, []
        action = self.queue.pop(0)
        if action['type'] == 'offer_trade':
            low = min(s for s in range(4) if s != seat)
            action = {**action, 'recipient': low}
        opts = jp.options(view, seat, self.made)
        played = jp.action_index(action, seat)
        if played is None or played not in opts:
            self.count(f'unrepresented:{action["type"]}')
        elif len(opts) > 1:
            label, why = self.teach(view, seat, action, played, opts)
            if label is None:
                self.count(f'dropped:{why}')
            else:
                if label != played:
                    self.count(f'relabelled:{why}')
                x = jp.input_row(view, self.bot._world(view), self.made)
                self.rows.append((x, sorted(opts), label, played, seat, view.turn, jp.PHASES.index(view.phase)))
        if action['type'] == 'offer_trade' and played is not None:
            self.made.append(played - jp.OFFER)
        return action

    def teach(self, view, seat, action, played, opts):
        """(label, rule) of Release 21's final move, given Release 20's recorded one."""
        if not self.relabel:
            return played, None
        from scripts.r20_closer_dc import STOP_OFFERS_POINTS, closer_plan
        if view.phase in ('discard', 'trade_response'):
            label = jp.action_index(self.bot.choose(view, seat), seat)
            return (label if label in opts else played), view.phase
        if view.phase in ('actions', 'roll', 'free_roads'):
            plan, _, _ = closer_plan(view, seat)
            if plan:
                label = jp.action_index(plan[0], seat)
                return (label if label in opts else played), 'closer'
            if action['type'] == 'offer_trade' and view.players[seat].public_points >= STOP_OFFERS_POINTS:
                return None, 'offer at 8+'
        return played, None


def play(line, seats_spec, ours, relabel):
    """All rows of one replay (raises when the re-played table disagrees with the recording)."""
    from scripts.r20_closer_dc import make_closer_planner
    from tools.openhex.client import LocalTable, reference
    from tools.openhex.decide_counted import R14_POLICY, CountedBridge, local_events
    from tools.openhex.state import Seats, pending_decision, standing_offer
    from tools.openhex.board import board_map
    reference()
    replay = json.loads(line)
    seed = replay['seed']
    table = LocalTable(seed)
    if table.colors != replay['turnOrder']:
        raise ValueError('turn order differs')
    colors = [c for c, spec in zip(table.colors, seats_spec) if spec == ours]
    table.client(table.colors[0]).enable_events()
    board = table.static_board()['board']
    m, seats = board_map(board), Seats(table.colors)
    teachers, bridges = {}, {}
    for c in colors:
        teachers[c] = Teacher(make_closer_planner(STEM, random.Random(seed), 'float32', 'C'), relabel)
        bridges[c] = CountedBridge(R14_POLICY, seed=seed, factory=lambda _s, c=c: teachers[c],
                                   events_for=local_events(table.client(c)))
    for entry in replay['actionLog']:
        c, action = entry['color'], entry['action']
        if c in teachers and entry['success'] and action['type'] not in SKIP:
            ask(table, c, action, bridges[c], teachers[c], board, m, seats, pending_decision, standing_offer)
        if bool(table.submit(c, action)['success']) != bool(entry['success']):
            raise ValueError(f'{action["type"]} disagrees with the log')
    if table._events != replay['events']:
        raise ValueError('events differ from the recording')
    winner = table.state.winner.value if table.state.winner else None
    counts = {}
    rows = []
    for c, t in teachers.items():
        rows += [(*r, int(c == winner)) for r in t.rows]
        for k, v in t.counts.items():
            counts[k] = counts.get(k, 0) + v
    return seed, rows, counts


def ask(table, c, action, bridge, teacher, board, m, seats, pending_decision, standing_offer):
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
    teacher.queue = engine_steps(action, m, seats)
    bridge.decide(state, c, board, game_id='extract', decision=decision, offer=offer, trade_answers={})
    if teacher.queue:
        raise ValueError(f'{t}: {len(teacher.queue)} recorded steps were not asked for')


def _work(job):
    line, spec, ours, lineup, relabel = job
    t0 = time.perf_counter()
    try:
        seed, rows, counts = play(line, spec, ours, relabel)
    except Exception as exc:  # noqa: BLE001 (a refused game is counted with its reason, never dropped silently)
        return {'error': f'{json.loads(line)["seed"]}: {type(exc).__name__}: {exc}'}
    return {'data': pack(rows, seed, lineup), 'counts': counts, 'seconds': time.perf_counter() - t0}


def pack(rows, game, lineup):
    import numpy as np
    n = len(rows)
    legal = np.zeros((n, jp.N_ACTIONS), bool)
    for i, r in enumerate(rows):
        legal[i, r[1]] = True
    return {'x': np.asarray([r[0] for r in rows], np.float16).reshape(n, jp.V3_WIDTH + jp.EXTRA),
            'legal': np.packbits(legal, 1),
            'label': np.asarray([r[2] for r in rows], np.int16), 'played': np.asarray([r[3] for r in rows], np.int16),
            'seat': np.asarray([r[4] for r in rows], np.int8), 'turn': np.asarray([r[5] for r in rows], np.int16),
            'phase': np.asarray([r[6] for r in rows], np.int8), 'win': np.asarray([r[7] for r in rows], np.uint8),
            'game': np.full(n, game, np.int64), 'lineup': np.full(n, lineup, np.int8)}


def save(path, parts):
    import numpy as np
    tmp = Path(f'{path}.tmp.npz')
    np.savez_compressed(tmp, **{k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
    tmp.rename(path)


def file_sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def sealed(root, shard):
    """The producer's DONE.json digests of the two files a shard is read from, checked against the disk."""
    want = json.loads((root / 'DONE.json').read_text())['shard_files_sha256'][shard]
    for name in SOURCES:
        got = file_sha256(root / f'{shard}.{name}')
        if got != want[name]:
            raise ValueError(f'{root.name}/{shard}.{name}: sha256 {got} differs from DONE.json')
    return {name: want[name] for name in SOURCES}


def settings(root, relabel, shards, games):
    """The request an output folder belongs to."""
    if len(set(shards)) != len(shards) or games < 1:
        raise ValueError('shards must be distinct and games positive')
    return {'root': root.name, 'shards': sorted(shards), 'request_games': games, 'done_sha256': file_sha256(root / 'DONE.json'), 'relabel': relabel, 'chunk': CHUNK,
            'code_sha256': {name: file_sha256(ROOT / 'scripts' / name) for name in CODE}}


def bind(out, want):
    """Create ``out`` for these settings, or refuse a folder made with others."""
    path = out / 'EXTRACT.json'
    if path.exists():
        have = json.loads(path.read_text())
        if have != want:
            differ = sorted(k for k in want.keys() | have.keys() if have.get(k) != want.get(k))
            raise ValueError(f'{out} was made with different {differ}; use a fresh folder')
        return
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'{out} holds files but no EXTRACT.json; use a fresh folder')
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(want, indent=1))


def reusable(path, want):
    """True for a finished part made from exactly ``want``; False when there is none; refuses everything else."""
    receipt = path.with_suffix('.json')
    if not path.exists() and not receipt.exists():
        return False
    if not (path.exists() and receipt.exists()):
        raise ValueError(f'{path}: a part without its receipt, or a receipt without its part')
    have = json.loads(receipt.read_text())
    differ = sorted(k for k in want if have.get(k) != want[k])
    if differ:
        raise ValueError(f'{path}: made from different {differ}; use a fresh folder')
    if have.get('output_sha256') != file_sha256(path):
        raise ValueError(f'{path}: its bytes differ from its receipt')
    return True


def folder_parts(out):
    return sorted(p.stem for p in out.glob('*.npz') if not p.name.endswith('.tmp.npz'))


def finish(out, names):
    """Seal a finished request; refuses a folder holding any other part."""
    if folder_parts(out) != sorted(names):
        raise ValueError(f'{out}: holds {sorted(set(folder_parts(out)) ^ set(names))} beside or short of this request')
    (out / 'DONE.json').write_text(json.dumps({
        'request_sha256': file_sha256(out / 'EXTRACT.json'),
        'parts': {n: json.loads((out / f'{n}.json').read_text())['output_sha256'] for n in sorted(names)}}, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--shards', nargs='+', required=True)
    ap.add_argument('--games', type=int, default=1000, help='games read from the front of each shard')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--relabel', action='store_true')
    args = ap.parse_args(argv)
    common = settings(args.root, args.relabel, args.shards, args.games)
    bind(args.out, common)
    names = []
    ours = json.loads((args.root / 'RUN.json').read_text())['identity']['seats']['ours']
    with concurrent.futures.ProcessPoolExecutor(args.workers, multiprocessing.get_context('spawn')) as pool:
        for shard in args.shards:
            source = sealed(args.root, shard)
            jobs = []
            with gzip.open(args.root / f'{shard}.replays.jsonl.gz', 'rt') as f, \
                    gzip.open(args.root / f'{shard}.games.jsonl.gz', 'rt') as g:
                for line, row in zip(f, g):
                    if len(jobs) >= args.games:
                        break
                    row = json.loads(row)
                    spec = [ours if s in ('ours', ours) else s for s in row['seats']]
                    jobs.append((line, spec, ours, LINEUPS.index(row['lineup']), args.relabel))
            for lo in range(0, len(jobs), CHUNK):   # bounded memory: one file per CHUNK games
                batch = jobs[lo:lo + CHUNK]
                names.append(f'{shard}-{lo // CHUNK:02d}')
                part(pool, args.out, names[-1], batch,
                     {**common, 'source': source, 'slice': [lo, lo + len(batch)]})
    finish(args.out, names)


def part(pool, out_dir, name, jobs, want, work=None):
    path = out_dir / f'{name}.npz'
    if reusable(path, want):
        return
    t0 = time.time()
    parts, counts, errors, seconds = [], {}, [], 0.
    for out in pool.map(work or _work, jobs, chunksize=4):
        if 'error' in out:
            errors.append(out['error'])
            continue
        parts.append(out['data'])
        seconds += out['seconds']
        for k, v in out['counts'].items():
            counts[k] = counts.get(k, 0) + v
    save(path, parts)
    if want.keys() & {'part', 'games', 'errors', 'rows', 'counts'}:
        raise ValueError('a request field would overwrite a part\'s own count')
    receipt = {'part': name, 'games': len(jobs), 'errors': errors, 'rows': sum(len(p['label']) for p in parts),
               'counts': counts, 'game_seconds': round(seconds, 1), 'wall_s': round(time.time() - t0, 1),
               **want, 'output_sha256': file_sha256(path)}
    path.with_suffix('.json').write_text(json.dumps(receipt, indent=1))
    print(json.dumps({**receipt, 'errors': errors[:3], 'n_errors': len(errors)}), flush=True)


if __name__ == '__main__':
    main()
