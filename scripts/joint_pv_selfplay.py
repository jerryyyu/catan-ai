"""One round of policy self-play: games of a policy that samples its moves, for outcome-weighted training from itself.

The learner plays without search and draws every move from its own policy (temperature 1), so good moves it rarely makes
do get tried. Half the tables are four learners; at the other half two learners meet two past policies, which play their
best move. Seats and past policies follow from the seed. Only the learner's decisions are kept, as
``joint_pv_extract`` rows whose label is the move it played.

Sampled from the learner itself, a decision's plain copy loss has zero gradient there on average. Weighting it by how
things went after the move (``joint_pv_policy`` weigh, group, train ``--init``) therefore leaves only the improvement.

The declaration names the policies by digest, the seeds of each split and the temperature. Nothing here plays
GoodSettler. New games need Jerry's yes.

    python scripts/cython_run.py -- python scripts/joint_pv_selfplay.py experiments/jpv4-selfplay-data.json \\
        --split train --out runs/jpv4/train --workers 28
"""
from __future__ import annotations

import argparse
import concurrent.futures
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
import joint_pv_extract as extract  # noqa: E402
from joint_pv_seats import PolicyOnly  # noqa: E402

TABLES = ('four learners', 'two learners and two past policies')   # the rows' ``lineup``
SEATINGS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))        # the learners' seats at a mixed table
CODE = ('joint_pv.py', 'joint_pv_extract.py', 'joint_pv_seats.py', 'joint_pv_selfplay.py')


class Learner(PolicyOnly):
    """The policy sampling its moves; keeps a row for every decision with a choice."""

    def __init__(self, path, rng, temperature):
        super().__init__(path, rng, temperature)
        self.rows = []

    def scored(self, view, seat):
        opts, logp = super().scored(view, seat)
        self.legal = sorted(opts)
        return opts, logp

    def choose(self, view, seat):
        action = super().choose(view, seat)
        if len(self.legal) > 1:
            k = self.picked
            self.rows.append((self.row, self.legal, k, k, seat, view.turn, jp.PHASES.index(view.phase)))
        return action


def table_of(seed, past):
    """(index into ``TABLES``, the policy at each seat: None is the learner)."""
    rng = random.Random(f'jpv4-table-{seed}')
    if seed % 2 == 0:
        return 0, [None] * 4
    learners = SEATINGS[seed // 2 % len(SEATINGS)]
    return 1, [None if s in learners else rng.choice(past) for s in range(4)]


def play(learner, past, temperature, seed):
    from tools.openhex.client import LocalTable
    from tools.openhex.decide_counted import R14_POLICY, policy_seat
    lineup, seats = table_of(seed, past)
    table, bots = LocalTable(seed), {}
    for k, c in enumerate(table.colors):
        rng = random.Random(f'jpv4-move-{seed}-{k}')
        bots[c] = Learner(learner, rng, temperature) if seats[k] is None else PolicyOnly(seats[k], rng)
        table.seats[c] = policy_seat(R14_POLICY, client=table.client(c), color=c, seed=seed,
                                     factory=lambda _s, c=c: bots[c])
    outcome = table.play()
    errors = sum(table.seats[c].stats.get('errors', 0) + table.seats[c].stats['rejected'] for c in table.colors)
    if errors or outcome['winner'] is None:
        raise ValueError(f'{errors} errors, winner {outcome["winner"]}')
    rows = [(*r, int(c == outcome['winner'])) for c, b in bots.items() if isinstance(b, Learner) for r in b.rows]
    return rows, lineup, {'turns': outcome['turns'], f'games:{TABLES[lineup]}': 1,
                          f'learner wins:{TABLES[lineup]}': int(isinstance(bots[outcome['winner']], Learner))}


def _work(job):
    learner, past, temperature, seed = job
    t0 = time.perf_counter()
    try:
        rows, lineup, counts = play(learner, past, temperature, seed)
    except Exception as exc:  # noqa: BLE001 (a refused game is counted with its reason, never dropped silently)
        return {'error': f'{seed}: {type(exc).__name__}: {exc}'}
    return {'data': extract.pack(rows, seed, lineup), 'counts': counts, 'seconds': time.perf_counter() - t0}


def pinned(entry):
    """An artifact stem, refused unless its weights are the declared ones."""
    if jp.artifact_sha256(entry['stem']) != entry['npz_sha256']:
        raise ValueError(f'{entry["stem"]}: not the declared weights')
    return entry['stem']


def request(config, split):
    """What an output folder belongs to; ``source`` is one name for all self-play, so overlapping seeds are refused."""
    return {'declaration': config['name'], 'split': split, 'learner': config['learner'], 'past': config['past'],
            'temperature': config['temperature'], 'seeds': config['split'][split], 'chunk': extract.CHUNK,
            'code_sha256': {name: extract.file_sha256(ROOT / 'scripts' / name) for name in CODE}}


def declared(np, config, split, files):
    """Refuse unless ``files`` are exactly the declared ``split``: made for it, covering its seeds once, with rows of
    every one of its games and of no other, and no failed game."""
    want = {k: v for k, v in request(config, split).items() if k not in ('code_sha256', 'chunk')}
    spans = []
    for path in files:
        r = json.loads(path.with_suffix('.json').read_text())
        differ = sorted(k for k in want if r.get(k) != want[k])
        if differ:
            raise ValueError(f'{path}: not the declared {split} split (different {differ})')
        spans.append(tuple(r['slice']))
        if r['errors'] or r['games'] != r['slice'][1] - r['slice'][0]:
            raise ValueError(f'{path}: {len(r["errors"])} failed games, {r["games"]} asked for in {r["slice"]}')
        with np.load(path) as z:
            games = np.unique(z['game'])
        if not np.array_equal(games, np.arange(*r['slice'])):
            raise ValueError(f'{path}: its {len(games)} games are not exactly the seeds {r["slice"]}')
    first, count = config['split'][split]
    spans.sort()
    if not spans or [spans[0][0], *(b for _, b in spans)] != [*(a for a, _ in spans), first + count] or spans[0][0] != first:
        raise ValueError(f'the parts do not cover the declared {split} seeds exactly once')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('declaration', type=Path)
    ap.add_argument('--split', required=True, choices=['train', 'held'])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=2)
    args = ap.parse_args(argv)
    config = json.loads(args.declaration.read_text())
    if config['status'] != 'ready':
        raise SystemExit(f'{args.declaration}: status is {config["status"]!r}; new games need Jerry\'s yes first')
    learner, past = pinned(config['learner']), [pinned(p) for p in config['past']]
    want = request(config, args.split)
    extract.bind(args.out, want)
    first, count = config['split'][args.split]
    names = []
    with concurrent.futures.ProcessPoolExecutor(args.workers, multiprocessing.get_context('spawn')) as pool:
        for lo in range(first, first + count, extract.CHUNK):
            hi = min(lo + extract.CHUNK, first + count)
            names.append(f'{args.split}-{lo}')
            extract.part(pool, args.out, names[-1], [(learner, past, config['temperature'], s) for s in range(lo, hi)],
                         {**want, 'source': {'replays.jsonl.gz': 'policy self-play'}, 'slice': [lo, hi]}, _work)
            failed = json.loads((args.out / f'{names[-1]}.json').read_text())['errors']
            if failed:   # training and the held-out check need every game: stop now, not after the last one
                raise SystemExit(f'{names[-1]}: {len(failed)} failed games, first {failed[0]}')
    extract.finish(args.out, names)


if __name__ == '__main__':
    main()
