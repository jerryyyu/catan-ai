"""Ends of turns inside playouts, with how each playout ended: what the judge of look-ahead (``lookahead``) is asked about.

Recorded test games supply the positions, so nothing is played for this. At up to ``PER_GAME`` of our own decisions per game a
Release 24 seat plans its turn as it would in play. Where it would look ahead, every close plan is played on ``DEALS`` times, first
to the end of our next turn, which is the row the judge reads, and then from the same deal and dice to the end of the game, which
is that row's result. The first part of both playouts is the same, because the length changes nothing before it. All four seats
are the small playout network, so a result says who wins such a playout, not who wins the recorded game. No move is recorded or used.

    cython_run.py -- env CATAN_TILES_ACCEL=1 CATAN_ARENA_TILES_DTYPE=float32 python scripts/playout_ends.py --root BATCH --games 10000 --out F.npz --workers 28
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import itertools
import json
import multiprocessing
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

PER_GAME, DEALS = 3, 8
TO_THE_END = 250         # our turns; no playout comes near it


class Planner:
    """Sits in a seat's bridge: answers with the recorded moves, and at the wanted decisions lets the real seat plan first."""

    needs_history = True

    def __init__(self, bot, wanted):
        self.bot, self.wanted, self.queue, self.seen, self.rows = bot, wanted, [], 0, []
        bot.look_hook = self.look

    def look(self, view, seat, pick, plans):
        from scripts import lookahead as la
        import numpy as np
        plans, seed = [p for p, _ in plans], la.stream(view)
        x, done, _, _ = self.bot._bridge.run(plans, DEALS, seed)
        _, result, _, _ = self.bot._bridge.run(plans, DEALS, seed, horizon=TO_THE_END)
        live = done < 0
        if (result < 0).any() or not np.array_equal(result[~live], done[~live]):
            raise ValueError('a playout did not end, or ended differently when played on')
        self.rows.append((x[live].astype(np.float16), result[live].astype(np.uint8)))
        return pick

    def choose(self, view, seat):
        if view.phase == 'actions':
            if self.seen in self.wanted:
                self.bot.choose(view, seat)
            self.seen += 1
        action = self.queue.pop(0)
        if action['type'] == 'offer_trade':
            action = {**action, 'recipient': min(s for s in range(4) if s != seat)}
        return action


def one_game(job):
    line, ours = job
    import numpy as np
    from scripts import lookahead as la, replay_table, turn_rows as tr
    from tools.openhex.board import board_map
    from tools.openhex.decide_counted import R14_POLICY, CountedBridge, local_events
    from tools.openhex.state import Seats, pending_decision, standing_offer
    replay = json.loads(line)
    rng = random.Random(f'playout ends {replay["seed"]}')
    seat = rng.choice(ours)
    table = replay_table.open_table(replay)
    color, board = table.colors[seat], table.static_board()['board']
    m, seats = board_map(board), Seats(table.colors)
    turns = sum(e['success'] and e['color'] == color and e['action']['type'] == 'endTurn' for e in replay['actionLog'])
    watch = Planner(la.make_look_planner(la.STEM, random.Random(0), arm='R23'), set(rng.sample(range(2 * turns), PER_GAME)))
    bridge = CountedBridge(R14_POLICY, seed=0, factory=lambda _s: watch, events_for=local_events(table.client(color)))
    try:
        for entry in replay['actionLog']:
            if entry['color'] == color and entry['success'] and entry['action']['type'] not in tr.SKIP:
                tr.ask(table, color, entry['action'], bridge, watch, board, m, seats, pending_decision, standing_offer)
            replay_table.step(table, entry)
    except Exception as exc:  # noqa: BLE001 (named with its game)
        raise RuntimeError(f'game {replay["seed"]}: {type(exc).__name__}: {exc}') from exc
    if not watch.rows:
        return None
    x, y = (np.concatenate(p) for p in zip(*watch.rows))
    return replay['seed'], x, y, len(watch.rows)


def jobs(root, games):
    """((replay line, our seats), whether it is a GoodSettler table as ``one_net_check`` counts them) of the first ``games`` test games, from shards whose bytes are the sealed ones."""
    import turn_rows as tr
    sealed = json.loads((root / 'DONE.json').read_text())['shard_files_sha256']
    left = games
    for stem in sorted(s for s in sealed if s.startswith('test-')):
        if left <= 0:
            return
        for kind in ('games.jsonl.gz', 'replays.jsonl.gz'):
            if tr.sha(root / f'{stem}.{kind}') != sealed[stem][kind]:
                raise ValueError(f'{stem}.{kind} differs from its seal')
        with gzip.open(root / f'{stem}.replays.jsonl.gz', 'rt') as f, gzip.open(root / f'{stem}.games.jsonl.gz', 'rt') as g:
            for line, row in itertools.islice(zip(f, g, strict=True), left):
                row = json.loads(row)
                ours = [s for s, bot in enumerate(row['seats']) if bot == 'ours']
                left -= 1
                if ours:
                    yield (line, ours), int(row['lineup'] == 'gs3')
    if left > 0:
        raise ValueError(f'{left} test games are missing')


def main(argv=None):
    import numpy as np
    from scripts import lookahead as la
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--games', type=int, required=True)
    ap.add_argument('--workers', type=int, default=1)
    args = ap.parse_args(argv)
    la.check_release(la.STEM)
    parts, looks = {k: [] for k in ('x', 'y', 'game', 'lineup')}, 0
    with concurrent.futures.ProcessPoolExecutor(args.workers, multiprocessing.get_context('spawn')) as pool:
        work, tables = itertools.tee(jobs(args.root, args.games))
        for got, (_, table) in zip(pool.map(one_game, (j for j, _ in work), chunksize=8), tables):
            if got:
                seed, x, y, n = got
                looks += n
                for k, v in (('x', x), ('y', y), ('game', np.full(len(y), seed)), ('lineup', np.full(len(y), table, np.uint8))):
                    parts[k].append(v)
    np.savez_compressed(args.out, **{k: np.concatenate(v) for k, v in parts.items()})
    print(json.dumps({'games': len(parts['game']), 'decisions': looks, 'rows': int(sum(map(len, parts['y']))),
                      'sha256': hashlib.sha256(args.out.read_bytes()).hexdigest()}))


if __name__ == '__main__':
    main()
