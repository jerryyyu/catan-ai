"""Synthetic sealed roots in the producer's shard format, for tests and the streaming memory/throughput bench.

Format (``claude/gen500k-search-rec`` writer as of 2026-12-17, ``onpolicy_rows.write_value_shard`` /
``write_search`` / ``seal``): ``<split>-NNNN.npz`` (x float16, y, game, leaf, shared, seat, turn, bot, plus the
EXTRA_COLUMNS ctx uint8[19], final_vp uint8[4], rank, turns_total, lineup) with its ``.json`` sidecar;
``search/<split>-NNNN.npz`` (afterstate x float16, game, decision, plan (-1: the root row), weight and the per-plan
``p_*`` arrays) and ``search/<split>-NNNN.jsonl.gz`` (one record per searched decision); one ``DONE.json`` per host
slice binding every file's sha256. Rows are synthetic (small integers with a few k/5 fractions, near-duplicate
within a game or decision), sized like the real ones; no game is played.

    stream_synth.py --out /tmp/synth --games-per-shard 1000 --shards 50 --rows-per-game 70 --hosts ultra mini
"""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np

LINEUPS = {'self': 2, 'gs3': 1, 'mixed': 1}
CTX = 19


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def declaration(name, train_games, test_games, shard_games, lo=10_000_000):
    return {'name': name, 'roots': [{'root': name}], 'point': name, 'stride': 1, 'max_turns': 1000,
            'shard_games': shard_games, 'split': {'train': [lo, train_games], 'test': [lo + train_games, test_games]},
            'lineups': {k: {'share': v} for k, v in LINEUPS.items()}, 'lineup_cycle': sum(LINEUPS.values())}


def value_rows(rng, seeds, rows_per_game, width, dup=0., frac=40):
    """Arrays of one value shard (producer columns); ``dup``: share of rows that repeat the previous row exactly."""
    n = len(seeds) * rows_per_game
    game = np.repeat(np.asarray(seeds, np.int32), rows_per_game)
    j = np.tile(np.arange(rows_per_game), len(seeds))
    base = (rng.random((len(seeds), width)) < .12) * rng.integers(1, 4, (len(seeds), width))
    x = np.repeat(base, rows_per_game, 0).astype(np.float16)
    flip = rng.random((n, width)) < .02
    x[flip] = rng.integers(0, 6, int(flip.sum())).astype(np.float16)
    frac = np.arange(width - frac, width)   # a block of k/5 fractions (v2: 106 such columns, v3: 363)
    x[:, frac] = (rng.integers(0, 6, (n, len(frac))) / 5).astype(np.float16)
    winner = rng.integers(0, 4, len(seeds))
    seat = (j % 4).astype(np.int8)
    y = (seat == np.repeat(winner, rows_per_game)).astype(np.uint8)
    if dup:
        again = np.flatnonzero((rng.random(n) < dup) & (j > 0))
        x[again], y[again] = x[again - 1], y[again - 1]
    lineup = np.repeat(np.asarray([s % len(LINEUPS) for s in seeds], np.uint8), rows_per_game)
    return {'x': x, 'y': y, 'game': game, 'leaf': np.full(n, np.nan, np.float32),
            'shared': np.full(n, np.nan, np.float32), 'seat': seat, 'turn': (j // 4).astype(np.int16),
            'bot': np.zeros(n, np.int16), 'ctx': rng.integers(0, 3, (n, CTX)).astype(np.uint8),
            'final_vp': rng.integers(2, 11, (n, 4)).astype(np.uint8), 'rank': rng.integers(1, 5, n).astype(np.uint8),
            'turns_total': np.repeat(np.full(len(seeds), rows_per_game // 4, np.int16), rows_per_game),
            'lineup': lineup}


V3_CONTEXT = {'played': [[0, 0, 0]] * 4, 'phase': 'actions', 'rolled': True, 'played_development': False,
              'free_roads': 0, 'offer': None, 'pending_vertex': None, 'bought': [0] * 5, 'root_own': None,
              'root_knights': None}


def search_rows(rng, seeds, decisions_per_game, plans_per_decision, width, teacher_share=.05, v3=False):
    """Arrays and sidecar lines of one search shard (``write_search`` layout)."""
    xs, meta, plans, lines = [], [], [], []
    for g in seeds:
        base = ((rng.random(width) < .12) * rng.integers(1, 4, width)).astype(np.float16)
        for d in range(decisions_per_game):
            k = max(2, int(rng.integers(plans_per_decision - 2, plans_per_decision + 3)))
            n_first = max(2, k // 2)
            first = np.sort(rng.integers(0, n_first, k)).astype(np.int16)
            first[:2] = (0, 1)
            raw = rng.normal(0, .6, k).astype(np.float32)
            prior = np.log(rng.dirichlet(np.ones(n_first)))[first].astype(np.float32)
            final = raw - .1 * (prior.max() - prior)
            chosen = int(np.argmax(final))
            teach = rng.random() < teacher_share
            t_raw = rng.normal(0, .6, 2).astype(np.float32) if teach else np.zeros(0, np.float32)
            n_rows = 0
            for p in [-1, *range(k + len(t_raw))]:
                r = 1 if p < 0 or rng.random() > .1 else 3   # ~10% purchases: several weighted rows
                row = np.repeat(base[None], r, 0)
                row[:, rng.integers(0, width, (r,))] = rng.integers(0, 4, r).astype(np.float16)
                xs.append(row)
                meta.extend((g, d, p, w) for w in ([0. if p < 0 else 1.] if r == 1 else [.5, .3, .2]))   # root: weight 0
                n_rows += r
            for i in range(k):
                plans.append((g, d, i, int(first[i]), raw[i], 0., prior[i], final[i], i == chosen, False))
            for j, v in enumerate(t_raw):
                plans.append((g, d, k + j, int(n_first + j), v, np.nan, np.nan, np.nan, False, True))
            lines.append(json.dumps({'schema': 'catan-search-record-v1', 'game': int(g), 'decision': d, 'seat': d % 4,
                                     'turn': d // 4, 'kind': 'plan', 'contested': True, 'chosen': chosen,
                                     'encoder': 'v3' if v3 else 'v2', 'v3_context': V3_CONTEXT if v3 else None,
                                     'prior_source': 'search',
                                     'teacher': {'plans': [{'raw': float(v)} for v in t_raw]} if teach else None},
                                    sort_keys=True, separators=(',', ':')))
    cols = list(zip(*plans))
    names = ('game', 'decision', 'plan', 'first_move', 'raw', 'road_bias', 'log_prior', 'final', 'chosen', 'teacher')
    dts = ('int64', 'int32', 'int16', 'int16', 'float32', 'float32', 'float32', 'float32', 'bool', 'bool')
    arrays = {'x': np.concatenate(xs), 'game': np.asarray([m[0] for m in meta], np.int64),
              'decision': np.asarray([m[1] for m in meta], np.int32), 'plan': np.asarray([m[2] for m in meta], np.int16),
              'weight': np.asarray([m[3] for m in meta], np.float32),
              **{f'p_{k}': np.asarray(c, dt) for k, c, dt in zip(names, cols, dts)}}
    return arrays, lines


def write_root(out, name, *, train_games, test_games, shard_games, rows_per_game=70, width=1324, hosts=('ultra',),
               search=None, seed=0, lo=10_000_000, decl_dir=None, dup=0., frac=40):
    """Write one sealed root per host under ``out/<name>-<host>`` (or ``out/<name>`` for one host). ``search``:
    None, or {'decisions_per_game', 'plans_per_decision'} to also write the search recording. Returns
    (slice dirs, declaration path)."""
    out = Path(out)
    decl = declaration(name, train_games, test_games, shard_games, lo)
    if search:
        decl['search_record'] = {'contested_only': True, 'root_row': True}
    decl_path = Path(decl_dir or out) / f'{name}.decl.json'
    decl_path.parent.mkdir(parents=True, exist_ok=True)
    decl_path.write_text(json.dumps(decl))
    dirs = [out / (name if len(hosts) == 1 else f'{name}-{h}') for h in hosts]
    for d in dirs:
        d.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    sealed = [dict() for _ in hosts]
    files = [dict() for _ in hosts]
    for split, (a, n) in decl['split'].items():
        for number, start in enumerate(range(0, n, shard_games)):
            seeds = list(range(a + start, a + min(start + shard_games, n)))
            h = number % len(hosts)
            d, stem = dirs[h], f'{split}-{number:04d}'
            arrays = value_rows(rng, seeds, rows_per_game, width, dup, frac)
            with (d / f'{stem}.npz').open('xb') as f:
                np.savez_compressed(f, **arrays)
            digest = sha(d / f'{stem}.npz')
            side = {'split': split, 'seeds': [seeds[0], seeds[-1]], 'rows': len(arrays['y']),
                    'row_games': [int(arrays['game'].min()), int(arrays['game'].max())], 'npz_sha256': digest,
                    'source_sha256': {str(s): 'synthetic' for s in seeds}, 'game_ids': {}, 'skipped_games': {}}
            (d / f'{stem}.json').write_text(json.dumps(side))
            sealed[h][stem] = digest
            files[h][stem] = {'npz': digest, 'json': sha(d / f'{stem}.json')}
            if search:
                (d / 'search').mkdir(exist_ok=True)
                s_arrays, lines = search_rows(rng, seeds, search['decisions_per_game'],
                                              search['plans_per_decision'], search.get('width', 1324),
                                              search.get('teacher_share', .05), search.get('v3', False))
                with (d / 'search' / f'{stem}.npz').open('xb') as f:
                    np.savez_compressed(f, **s_arrays)
                buf = io.BytesIO()
                with gzip.GzipFile(fileobj=buf, mode='wb', mtime=0) as z:
                    z.write(''.join(line + '\n' for line in lines).encode())
                (d / 'search' / f'{stem}.jsonl.gz').write_bytes(buf.getvalue())
                files[h][stem].update({'search.npz': sha(d / 'search' / f'{stem}.npz'),
                                       'search.jsonl.gz': sha(d / 'search' / f'{stem}.jsonl.gz')})
    keys = ('roots', 'point', 'stride', 'max_turns', 'shard_games', 'split')
    for h, d in enumerate(dirs):
        done = {'kind': 'onpolicy-rows-v1', 'config': {k: decl[k] for k in keys}, 'declaration': decl,
                'host': hosts[h], 'shards': sealed[h], 'shard_files_sha256': files[h],
                'arrays_sha256': hashlib.sha256(''.join(sealed[h][k] for k in sorted(sealed[h])).encode()).hexdigest()}
        (d / 'DONE.json').write_text(json.dumps(done))
    return dirs, decl_path


def write_host_roots(out, name, *, hosts, shard_games, rows_per_game=8, width=1324, search=None, seed=0,
                     lo=10_000_000, decl_dir=None):
    """The ``onpolicy_rows`` two-host layout (value-data-r19-500k): one declaration whose ``hosts.<h>.split`` blocks
    are disjoint (no top-level split) and one independently sealed root per host at ``out/<name>-<h>``, each with its
    own stems from ``train-0000``, ``DONE.config.split`` specialized to that host, and the host named in ``DONE.host``,
    its identity and its declaration. ``hosts``: {host: (train_games, test_games)}. Returns ({host: dir}, decl path)."""
    out = Path(out)
    scratch = out / f'.{name}-decls'
    dirs, split, at = {}, {}, lo
    for i, (h, (train, test)) in enumerate(hosts.items()):
        got, _ = write_root(out, f'{name}-{h}', train_games=train, test_games=test, shard_games=shard_games,
                            rows_per_game=rows_per_game, width=width, search=search, seed=seed + i, lo=at,
                            decl_dir=scratch)
        dirs[h], split[h] = got[0], {'train': [at, train], 'test': [at + train, test]}
        at += train + test
    decl = {k: v for k, v in declaration(name, 1, 1, shard_games, lo).items() if k != 'split'}
    decl['hosts'] = {h: {'split': sp} for h, sp in split.items()}
    if search:
        decl['search_record'] = {'contested_only': True, 'root_row': True}
    for h, d in dirs.items():
        done = json.loads((d / 'DONE.json').read_text())
        done['config'] = {**{k: decl[k] for k in ('roots', 'point', 'stride', 'max_turns', 'shard_games')},
                          'split': split[h]}
        done.update(host=h, identity={'host': h, 'hostname': f'{h}.synthetic', 'split': split[h]},
                    declaration={**decl, 'host': h, 'split': split[h]})
        (d / 'DONE.json').write_text(json.dumps(done))
    for f in scratch.glob('*.decl.json'):
        f.unlink()
    scratch.rmdir()
    decl_path = Path(decl_dir or out) / f'{name}.decl.json'
    decl_path.parent.mkdir(parents=True, exist_ok=True)
    decl_path.write_text(json.dumps(decl))
    return dirs, decl_path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--name', default='synth')
    p.add_argument('--shards', type=int, default=50)
    p.add_argument('--test-shards', type=int, default=1)
    p.add_argument('--games-per-shard', type=int, default=1000)
    p.add_argument('--rows-per-game', type=int, default=70)
    p.add_argument('--width', type=int, default=1324)
    p.add_argument('--hosts', nargs='+', default=['ultra'])
    p.add_argument('--frac-columns', type=int, default=106, help='fractional columns (v2 106, v3 363)')
    p.add_argument('--search-decisions', type=int, default=0, help='searched decisions per game (0: none)')
    p.add_argument('--plans-per-decision', type=int, default=6)
    a = p.parse_args(argv)
    search = {'decisions_per_game': a.search_decisions, 'plans_per_decision': a.plans_per_decision} \
        if a.search_decisions else None
    dirs, decl = write_root(a.out, a.name, train_games=a.shards * a.games_per_shard,
                            test_games=a.test_shards * a.games_per_shard, shard_games=a.games_per_shard,
                            rows_per_game=a.rows_per_game, width=a.width, hosts=tuple(a.hosts), search=search,
                            frac=a.frac_columns)
    print(json.dumps({'slices': [str(d) for d in dirs], 'declaration': str(decl)}))


if __name__ == '__main__':
    main()
