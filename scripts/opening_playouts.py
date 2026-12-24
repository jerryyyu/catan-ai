"""Rows "same board, same earlier placements, another spot" with how often each spot wins (Jerry's yes, 2026-12-23, if recorded
games alone do not teach ranking of spots).

A recorded game shows one spot per choice. Here a choice from a recorded setup is taken up again: ``SPOTS`` legal spots, the
``BEST`` the plan net likes most one step ahead and others at random, are each played ``PLAYOUTS`` times to the end from the
same dice and draws. All four seats are Release 24's small playout network, so a label says which spot wins when that network
plays on, later placements included. The engine is Release 24's pinned one; only its entry (native/openings) is new.

Boards and earlier placements come from games of our own four seats only. No GoodSettler game is touched.

    opening_playouts.py build
    opening_playouts.py extract --config experiments/opening-playouts-62k.json --root BATCH --out OUT --workers 28
    opening_playouts.py seal    --config ... --root BATCH --out OUT
    opening_playouts.py compare --placements placement-data-v1 --out F.json      its best spots on 4,000 older choices, against P1's
"""
from __future__ import annotations

import argparse
import concurrent.futures
import ctypes as C
from functools import lru_cache
import gzip
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts import lookahead as la  # noqa: E402
import turn_rows as tr  # noqa: E402

SOURCE = ROOT / 'native' / 'openings' / 'openings.cpp'
LIBRARY = SOURCE.parent / 'build' / 'libopenings.dylib'
SPOTS, BEST, PLAYOUTS = 16, 10, 4
CODE = (*tr.CODE, 'opening_playouts.py', 'opening_rows.py', 'value_placement.py', 'net_placement.py', 'lookahead.py')


# ------------------------------------------------------------------------------------------------ the engine
def sources():
    """What the library is made of: this entry and Release 24's pinned playout sources, which must be as screened."""
    if la.sources() != la.SOURCES_SHA256:
        raise ValueError(f'{la.SOURCE}: not the pinned playout sources')
    return hashlib.sha256(SOURCE.read_bytes() + la.SOURCES_SHA256.encode()).hexdigest()


def build():
    import subprocess
    made = sources()
    LIBRARY.parent.mkdir(exist_ok=True)
    tmp = LIBRARY.with_suffix(f'.{os.getpid()}.tmp')
    subprocess.run(['clang++', *la.FLAGS, str(SOURCE), '-framework', 'Accelerate', '-o', str(tmp)], check=True)
    os.replace(tmp, LIBRARY)
    LIBRARY.with_suffix('.json').write_text(json.dumps({'sources': made, 'binary': tr.sha(LIBRARY)}))


@lru_cache(maxsize=1)
def library():
    if json.loads(LIBRARY.with_suffix('.json').read_text()) != {'sources': sources(), 'binary': tr.sha(LIBRARY)}:
        raise RuntimeError('the library was not built from these sources; run scripts/opening_playouts.py build')
    lib, p, i = C.CDLL(str(LIBRARY)), C.c_void_p, C.c_int
    for name, out, args in (('la_new', p, [C.c_char_p]), ('la_free', None, [p]), ('la_board', None, [p] * 6),
                            ('op_play', i, [p, p, i, p, i, i, C.c_uint64, p])):
        f = getattr(lib, name)
        f.restype, f.argtypes = out, args
    return lib


class Player(la.Bridge):
    """Release 24's playout network and board, with the entry that starts inside a setup."""

    library = staticmethod(library)

    def play(self, board, placed, options, playouts, seed):
        """won [options, playouts] of the seat that places next. ``placed``: vertex, edge, vertex, ... so far, in order. ``options``:
        vertices, or edges if a settlement still waits for its road."""
        import numpy as np
        self.set_board(board)
        at = {tuple(sorted(e)): i for i, e in enumerate(board.edges)}
        code = lambda i, x: at[tuple(sorted(x))] if i % 2 else x  # noqa: E731
        flat, chosen = [code(i, x) for i, x in enumerate(placed)], [code(len(placed), x) for x in options]
        won = np.empty((len(chosen), playouts), np.uint8)
        turns = self.library().op_play(self.handle, (C.c_int * max(1, len(flat)))(*flat), len(flat), (C.c_int * len(chosen))(*chosen),
                                       len(chosen), playouts, seed, won.ctypes.data)
        if turns < 0:
            raise ValueError(f'opening playouts: {({-1: "an illegal placement", -2: "an illegal option", -3: "a playout without end"})[turns]} '
                             f'after {placed}')
        return won


def seed_of(*what):
    return int.from_bytes(hashlib.sha256(repr(('opening playouts', *what)).encode()).digest()[:8], 'big') >> 1


# ------------------------------------------------------------------------------------------------ rows
def choice(replay, index):
    """(the view at settlement ``index`` of the recorded setup, the placements before it, the recorded spot)."""
    import opening_rows as op
    setter = op.Setter()
    seen, take = [], setter.choose

    def choose(view, seat):
        if view.phase == 'setup_settlement':
            seen.append((view, setter.queue[0]['vertex']))
        else:
            made.extend((view.pending_setup_vertex, tuple(sorted(setter.queue[0]['edge']))))
        return take(view, seat)
    made, setter.choose = [], choose
    op.positions(replay, setter)
    view, spot = seen[index]
    return view, made[:2 * index], spot


def spot_rows(view, spots):
    """The row of each spot as the seat asks about it (``net_placement``), and as the plan net reads one."""
    import numpy as np
    from catan_ai.encoding import encode_world
    from catan_ai.unified_planner import UnifiedPlanner
    from encoding_v3 import V3Rows
    from scripts.value_placement import setup_world, spot_row
    world = setup_world(type('Counted', (), {'_world': staticmethod(lambda v: UnifiedPlanner._world(None, v))}), view)
    return V3Rows(view)(np.array([spot_row(world, view.seat, v, encode_world) for v in spots])).astype(np.float32)


_PLAYER = []


def _work(line):
    import numpy as np
    from turn_phase import OPEN, pose
    replay = json.loads(line)
    try:
        if not _PLAYER:
            _PLAYER.append(Player())
        rng = random.Random(seed_of('choice', replay['seed']))
        view, steps, _ = choice(replay, rng.randrange(8))
        spots = [a['vertex'] for a in view.legal_actions(view.seat)]
        x = spot_rows(view, spots)
        order = np.argsort(-tr._values()[0](x), kind='stable').tolist()
        keep = sorted(order[:BEST] + rng.sample(order[BEST:], min(SPOTS, len(order)) - BEST))
        won = _PLAYER[0].play(view.board, steps, [spots[i] for i in keep], PLAYOUTS, seed_of('play', replay['seed']))
        n = len(keep)
        return replay['seed'], {'x': pose(x[keep], OPEN).astype(np.float16), 'y': won[:, 0], 'target': won.mean(1).astype(np.float32),
                                'seat': np.full(n, view.seat, np.int8), 'turn': np.zeros(n, np.int16),
                                'moment': np.zeros(n, np.uint8)}, None
    except Exception as exc:  # noqa: BLE001 (named with its game; the shard is then refused as a whole)
        return replay['seed'], None, f'{type(exc).__name__}: {exc}'


def one_shard(np, pool, config, root, out, stem, seeds, ran):
    path = out / f'{stem}.npz'
    want = {'inputs_sha256': {k: tr.sha(root / f'{stem}.{k}') for k in tr.INPUTS}, 'code_sha256': {c: tr.sha(ROOT / 'scripts' / c) for c in CODE},
            'engine_sha256': sources(), 'spots': SPOTS, 'best': BEST, 'playouts': PLAYOUTS}
    if path.exists():
        have = json.loads((out / f'{stem}.json').read_text())
        if any(have.get(k) != v for k, v in want.items()) or have['npz_sha256'] != tr.sha(path):
            raise ValueError(f'{path}: made from other inputs or code; use a fresh folder')
        return None
    producer = json.loads((root / f'{stem}.json').read_text())
    if producer['seeds'] != seeds:
        raise ValueError(f'{stem}: not the declared producer shard')
    t0, lines, parts, bad = time.time(), [], [], []
    with gzip.open(root / f'{stem}.replays.jsonl.gz', 'rt') as f, gzip.open(root / f'{stem}.games.jsonl.gz', 'rt') as g:
        for line, row in zip(f, g, strict=True):
            if json.loads(row)['seats'] == ['ours'] * 4:
                lines.append(line)
    for seed, rows, error in pool.map(_work, lines, chunksize=4):
        if error:
            bad.append(f'{seed}: {error}')
        else:
            n = len(rows['y'])
            parts.append({**rows, 'game': np.full(n, seed, np.int64), 'lineup': np.zeros(n, np.uint8), 'bot': np.zeros(n, np.int16)})
    if bad:
        raise ValueError(f'{stem}: {len(bad)} choices could not be played: {bad[:3]}')
    arrays = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    arrays['leaf'] = arrays['shared'] = np.full(len(arrays['y']), np.nan, np.float32)
    tmp = out / f'{stem}.tmp.npz'
    np.savez_compressed(tmp, **arrays)
    tmp.rename(path)
    meta = {'split': stem.split('-')[0], 'seeds': seeds, 'rows': len(arrays['y']), 'choices': len(lines),
            'row_games': [int(arrays['game'].min()), int(arrays['game'].max())], 'npz_sha256': tr.sha(path),
            'source_sha256': producer['source_sha256'], **want, 'made_by': ran}
    (out / f'{stem}.json').write_text(json.dumps(meta))
    return {'shard': stem, 'choices': len(lines), 'rows': meta['rows'], 'win rate': round(float(arrays['target'].mean()), 4),
            'seconds': round(time.time() - t0)}


def extract(args, config):
    import numpy as np
    args.out.mkdir(parents=True, exist_ok=True)
    library()
    with concurrent.futures.ProcessPoolExecutor(args.workers, multiprocessing.get_context('spawn')) as pool:
        ran = {'values': pool.submit(tr.engines).result(), 'workers': args.workers, 'playout net': la.NET_SHA256}
        for stem, seeds in tr.shard_list(config):
            if (args.out / 'STOP').exists():
                print('stopped by STOP')
                return
            done = one_shard(np, pool, config, args.root, args.out, stem, seeds, ran)
            if done:
                print(json.dumps(done), flush=True)


# ------------------------------------------------------------------------------------------------ check 1: against P1
FIRST, MORE, TOP = 8, 56, 4        # playouts of every spot, then of the best few: 64 where it matters


def older_choice(record, decision):
    """(board, placements before the choice) of one placement-data-v1 choice, rebuilt from its rows and checked against them."""
    import itertools
    import numpy as np
    from catan_ai.encoding import encode_world
    from catan_ai.engine import Game
    from encoding_v3 import E0, V0
    from scripts.value_placement import spot_row
    seat, index = decision['seat'], decision['setup_index']
    first = decision['candidates'][0]
    x, board = np.asarray(first['x']), Game.new(list('abcd'), record['seed']).board
    order = [0, 1, 2, 3, 3, 2, 1, 0]
    edges = [tuple(sorted(e)) for e in board.edges]
    pieces = []
    for s in range(4):
        k = (s - seat) & 3
        homes = [v for v in range(54) if x[V0 + 14 * v + 2 * k] and not (s == seat and v == first['vertex'])]
        roads = [e for i, e in enumerate(edges) if x[E0 + 4 * i + k]]
        pieces.append([list(zip(homes, r)) for r in itertools.permutations(roads) if all(v in e for v, e in zip(homes, r))])
    for chosen in itertools.product(*pieces):
        for flip in itertools.product((False, True), repeat=4):
            own = [list(reversed(p)) if f else list(p) for p, f in zip(chosen, flip)]
            if any(f and len(p) < 2 for p, f in zip(chosen, flip)):
                continue
            game, steps = Game.new(list('abcd'), record['seed']), []
            for s in order[:index]:
                v, e = own[s].pop(0)
                game.apply(s, {'type': 'build_settlement', 'vertex': v})
                game.apply(s, {'type': 'build_road', 'edge': list(e)})
                steps += [v, e]
            if np.allclose(spot_row(game, seat, first['vertex'], encode_world), x, rtol=0, atol=1e-5):    # stored to five digits
                return board, steps
    raise ValueError(f'game {record["seed"]}, choice {index}: no setup gives the recorded rows')


def _older(path):
    import numpy as np
    if not _PLAYER:
        _PLAYER.append(Player())
    record = json.loads(Path(path).read_text())
    out = []
    for d in record['decisions']:
        board, steps = older_choice(record, d)
        spots = [c['vertex'] for c in d['candidates']]
        won = _PLAYER[0].play(board, steps, spots, FIRST, seed_of('older', record['seed'], d['setup_index'])).mean(1)
        best = np.argsort(-won, kind='stable')[:TOP]
        more = _PLAYER[0].play(board, steps, [spots[i] for i in best], MORE, seed_of('older again', record['seed'], d['setup_index'])).mean(1)
        # the choice is by all playouts, its place among the first ones; later playouts are new, so luck does not carry over
        score = won - 1
        score[best] = (FIRST * won[best] + MORE * more) / (FIRST + MORE)
        out.append((won, score))
    return record['seed'], out


def stop_rule(gain):
    """Check 1 of the declaration, from unrounded [mean, one-sided 99% low, 99% high]: stop if the one-sided 95% upper bound of the
    gain over P1 is below 0."""
    from one_net_check import SURE
    high = gain[0] + 1.6449 * (gain[2] - gain[0]) / SURE
    return {'one-sided 95% upper bound': high, 'stop': high < 0}


def compare(args):
    """Its best spot per choice against P1's favourite, both judged by the old bots' playouts, which chose neither. And the other
    way round: how the favourites of P1 and of the plan net do when the playout network plays on."""
    import numpy as np
    import one_net_check as oc
    from turn_phase import END
    library()
    x, won, game = oc.placements(np, args.placements)
    x = x[:128 * args.games]
    files = sorted((args.placements / 'games').glob('*.json'))[:args.games]
    n = 8 * len(files)
    with concurrent.futures.ProcessPoolExecutor(args.workers, multiprocessing.get_context('spawn')) as pool:
        got = [r for _, rows in pool.map(_older, files) for r in rows]
    first, score = (np.array(v) for v in zip(*got))
    old = oc.p1()[0](x[:16 * n]).reshape(n, 16)
    won, game = won[:n], game[:n]
    plan = tr._values()[0](np.concatenate([oc.as_opened(np, x[i:i + 4096], END) for i in range(0, 16 * n, 4096)]).astype(np.float32)).reshape(n, 16)

    def against(new, other, judge):
        found = oc.picks(np, new, other, judge, game)
        return {k: found[k] for k in ('gain', 'wins', 'against', 'any spot')}
    main = against(score, old, won)
    out = {'choices': n, 'check 1': stop_rule(main['gain']), 'judged by the old bots': {'playout network against P1': main,
                                                    'plan net against P1': against(plan, old, won)},
           'judged by the playout network': {'plan net against P1': against(plan, old, first)}}
    inside = lambda a, b: float(((a - a.mean(1, keepdims=True)) * (b - b.mean(1, keepdims=True))).sum(1).mean() / 15)  # noqa: E731
    noise = lambda p, k: float((p * (1 - p) / (k - 1)).mean())  # noqa: E731
    spread = [inside(won, won) - noise(won, 8), inside(first, first) - noise(first, FIRST)]
    out['agreement of true win chances within a board'] = inside(won, first) / (spread[0] * spread[1]) ** .5
    out['true spread between spots'] = {'old bots': spread[0] ** .5, 'playout network': spread[1] ** .5}
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('do', choices=['build', 'extract', 'seal', 'compare'])
    for name in ('config', 'root', 'out', 'placements'):
        ap.add_argument(f'--{name}', type=Path)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--games', type=int, default=500, help='compare: how many of the older games')
    args = ap.parse_args(argv)
    if args.do == 'build':
        return build()
    if args.do == 'compare':
        return compare(args)
    {'extract': extract, 'seal': tr.seal}[args.do](args, json.loads(args.config.read_text()))


if __name__ == '__main__':
    main()
