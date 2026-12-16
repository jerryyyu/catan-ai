"""OpenHex-arena games as native tiles value rows, written during play (experiments/value-data-gs.json).

Each game is played live in the local OpenHex arena (``tools.openhex.arena.play_game``: the pinned reference engine,
the arena's own seat factories and ``max_actions``) by its declared lineup. In the same worker, as soon as that game
ends, its in-memory reference event log is replayed natively in lockstep (``catanrl_value_rows.native_replay``: every
hand, piece, development card, award, robber hex and the winner must agree after every action, else the run refuses)
and the value rows are taken at the strided native ``end_turn`` handoffs exactly as the catanrl root of t15c/t16 was
(``catanrl_value_rows.game_rows``: ``Observation.for_policy`` of the acting seat, the declared policy's ``_world``,
encoder v2, float16 features, label = that seat won). Rows come from every seat whoever plays it; the shard's ``bot``
array records which lineup label played it (``BOT_CODES``). A shard's rows are written before its games leave the
producer: no corpus is stored first and read back by a later pass (#88), and no policy chooses anything in the replay.

Hidden information: none beyond the native rows. ``Observation.for_policy`` is the actor-filtered native view (own hand
and development cards; opponents' hand sizes, public play and the native public history; steals and discards private,
drawn cards private, executed trades public), the same function the T14 producer (``direct_shards._walk``) and the
catanrl root use. The native ``Game`` holds every hand only because the lockstep check needs it; no encoder input reads
it except through that view.

Lineups (``lineup``): a game's lineup is fixed by its position in its split block, ``index % lineup_cycle``, so every
block of ``lineup_cycle`` games holds the declared shares exactly; the number of GoodSettler opponents, the opponent
order and the candidate's rotation come from ``random.Random(seed)``. Seat specs are wrapped (``seat``) only to switch
the table's reference event stream on before the first action; the wrapper returns the declared factory's own object.

Gating (``check_gate``): the producer refuses unless the declaration's ``status`` is ``ready`` AND its
``gating.goodsettler_strength`` is ``passed`` with an arena receipt on disk whose sha256 matches, produced from the
declared strength config on a clean tree and the declared OpenHex engine, whose per-game rows are exactly the declared
seeds x 4 rotations in the declared lineup within the declared acceptance, and whose GoodSettler win share and Wilson
95% lower bound, recomputed from those rows, clear the declared bar. ``--measure N`` plays the declared scratch games
of the measurement block for cost and replay fidelity and writes a report without any row array; it needs no gate, so it
is bounded instead (``measure_seeds``): N must be the declared positive ``measurement.games`` and the seeds it plays
must be exactly the declared ``measurement.seed_set`` (the sparse set the seed-block check reserves), else it refuses
before any worker starts. Codex HOLD on #456 @c373d38: an arbitrary N reached the tiles-qualification and strength
blocks.

    CATAN_TILES_ACCEL=1 uv run --group native --with numpy --with torch==2.15.0 python scripts/cython_run.py -- \\
        env CATAN_TILES_ACCEL=1 uv run --group native --with numpy --with torch==2.15.0 python \\
        scripts/arena_value_rows.py --config experiments/value-data-gs.json --out runs/value-data-gs --workers 30
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import importlib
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

PRODUCER = 'scripts/arena_value_rows.py'
DONE_KIND = 'arena-native-value-shards-v1'
LABELS = ('r15', 'gs', 'catanrl')
BOT_CODES = {label: code for code, label in enumerate(LABELS)}
WRAP = 'plugin:scripts.arena_value_rows:seat:'


class GateRefused(ValueError):
    pass


# ------------------------------------------------------------------------------------------------- declaration
def load_config(path):
    cfg = json.loads(Path(path).read_text())
    if cfg.get('producer') != PRODUCER or cfg.get('point') != 'end_turn':
        raise ValueError('not an arena native value-row declaration')
    if set(cfg['seats']) != set(LABELS):
        raise ValueError(f'seats must be exactly {LABELS}')
    lineups = cfg['lineups']
    if sum(x['share'] for x in lineups.values()) != cfg['lineup_cycle']:
        raise ValueError('lineup shares must sum to the cycle')
    for name, x in lineups.items():
        lo, hi = x['gs_opponents']
        if x['candidate'] not in LABELS or not 0 <= lo <= hi <= 3 or (lo < 3 and x.get('fill') not in LABELS):
            raise ValueError(f'{name}: bad lineup')
    for split, (_, n) in cfg['split'].items():
        if n % cfg['lineup_cycle'] or n % cfg['shard_games']:
            raise ValueError(f'{split}: block size must be a multiple of the lineup cycle and the shard size')
    measure_seeds(cfg, cfg['measurement']['games'])
    return cfg


def wilson_lower(wins, games, z=1.96):
    from tools.openhex.arena import wilson
    return wilson(wins, games, z)[0]


def check_gate(cfg, root=ROOT, *, need_ready=True):
    """Refuse unless the GoodSettler strength receipt passed its declared bar (and, to produce, status ready).

    Everything is recomputed from the receipt's per-game rows, never from its summary: the exact declared seed x
    rotation inventory (``arena.verify_inventory``: each once, none missing or extra, summaries agreeing with the
    rows), the declared lineup in every row, per-game health against the declaration's acceptance, a clean producing
    tree on the declared OpenHex commit, and the GoodSettler seat's wins (truncated or crashed games are losses)."""
    from tools.openhex.arena import PairingRefused, row_healthy, seat_assignment, verify_inventory
    if need_ready and cfg.get('status') != 'ready':
        raise GateRefused(f'declaration status is {cfg.get("status")!r}; only "ready" may produce rows')
    gate = cfg['gating']['goodsettler_strength']
    if gate.get('status') != 'passed':
        raise GateRefused(f'GoodSettler strength check is {gate.get("status")!r}, not passed')
    receipt = gate.get('receipt') or {}
    path = Path(root) / str(receipt.get('path') or '')
    if not receipt.get('path') or not path.is_file():
        raise GateRefused('the passed strength gate names no receipt on disk')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != receipt.get('sha256'):
        raise GateRefused('the strength receipt differs from its declared sha256')
    declared = Path(root) / 'experiments' / gate['declaration']
    strength = json.loads(declared.read_text())
    body = json.loads(raw)
    if body.get('config_sha256') != hashlib.sha256(declared.read_bytes()).hexdigest() or body.get('config') != strength:
        raise GateRefused('the strength receipt was not produced from the declared strength config')
    (matchup,) = [m for m in strength['matchups'] if m['name'] == gate['matchup']]
    specs = [matchup['candidate'], *matchup['opponents']]
    if (body.get('matchup') != {k: matchup[k] for k in ('name', 'candidate', 'opponents')}
            or list(body.get('shard') or ()) != [0, 1]):
        raise GateRefused('the strength receipt is another matchup or a partial shard')
    source = body.get('source') or {}
    if source.get('dirty') is not False or len(str(source.get('head') or '')) != 40:
        raise GateRefused('the strength receipt was not produced from a clean committed tree')
    if (body.get('openhex') or {}).get('commit') != cfg['openhex_commit']:
        raise GateRefused('the strength receipt was not played on the declared OpenHex engine')
    try:
        rows = verify_inventory(body, 'strength receipt')
    except (PairingRefused, KeyError, TypeError) as exc:
        raise GateRefused(f'strength receipt inventory: {exc}') from exc
    games = len(rows)
    if games != 4 * strength['seeds'][1]:
        raise GateRefused(f'the strength receipt has {games} games, not the declared {4 * strength["seeds"][1]}')
    if any(row.get('seats') != seat_assignment(specs, row['rotation']) for row in rows):
        raise GateRefused('a strength game was not seated with the declared lineup')
    accept = strength['acceptance']
    unhealthy = sum(not row_healthy(row) for row in rows)
    limits = {'rejected actions': (sum(sum(r.get('rejected') or []) for r in rows), accept['max_rejected_actions']),
              'bridge errors': (sum(sum(r.get('bridge_errors') or []) for r in rows), accept['max_bridge_errors']),
              'truncations': (sum(bool(r.get('truncated')) for r in rows), accept['max_truncations']),
              'unhealthy games': (unhealthy, accept['max_unhealthy_fraction'] * games)}
    over = {k: v for k, (v, limit) in limits.items() if v > limit}
    if over:
        raise GateRefused(f'the strength receipt exceeds its declared acceptance: {over}')
    wins = sum(row.get('winner_position') == row['rotation'] and row_healthy(row) and not row.get('truncated')
               for row in rows)
    bar = gate['bar']
    share, lower = wins / games, wilson_lower(wins, games)
    if not (share >= bar['min_win_share'] and lower > bar['wilson95_lower_gt']):
        raise GateRefused(f'GoodSettler win share {share:.4f} (Wilson lower {lower:.4f}) misses the bar {bar}')
    return {'receipt': receipt, 'source': source, 'wins': wins, 'games': games, 'win_share': share,
            'wilson95_lower': lower, 'unhealthy': unhealthy, 'bar': bar}


# ------------------------------------------------------------------------------------------------- lineups
def lineup(cfg, seed, index):
    """(lineup name, labels by spec slot [candidate, *opponents], candidate rotation) of the game at ``index``."""
    slot = index % cfg['lineup_cycle']
    names = iter(cfg['lineups'])
    name = next(names)
    while slot >= cfg['lineups'][name]['share']:
        slot -= cfg['lineups'][name]['share']
        name = next(names)
    x = cfg['lineups'][name]
    rng = random.Random(seed)
    lo, hi = x['gs_opponents']
    n_gs = rng.randint(lo, hi)
    opponents = ['gs'] * n_gs + [x.get('fill')] * (3 - n_gs)
    rng.shuffle(opponents)
    return name, [x['candidate'], *opponents], rng.randrange(4)


def seat(*, client, color, seed, arg):
    """Arena plugin: switch the reference event stream on, then return the declared seat ``arg`` (a plugin spec)."""
    from tools.openhex.arena import parse_seat
    client.enable_events()
    spec = parse_seat(arg)
    if spec['kind'] != 'plugin':
        raise ValueError(f'{arg}: the producer seats only plugin specs')
    factory = getattr(importlib.import_module(spec['module']), spec['factory'])
    return factory(client=client, color=color, seed=seed, arg=spec['arg'])


def replay_from_table(table, seed, labels_by_position):
    """The archive replay shape ``native_replay`` reads, built from the finished in-memory table."""
    from openhex.json_codec import game_log_to_json
    replay = game_log_to_json(table.config, table.board, table.state.turn_order, [])
    colors = table.colors
    players = [{'color': color, 'seat': s, 'name': labels_by_position[s], 'botId': f'{labels_by_position[s]}-{s}'}
               for s, color in enumerate(colors)]
    replay.update(gameId=f'arena-value-{seed}', seed=seed, mode='4p', status='completed', players=players,
                  winnerBotId=players[colors.index(table.state.winner.value)]['botId'],
                  events=table._events, actionLog=table.log)
    return replay


def bot_ids():
    return {f'{label}-{s}': code for label, code in BOT_CODES.items() for s in range(4)}


# ------------------------------------------------------------------------------------------------- one game
_WORLD = {}


def play(task):
    """Play one declared game and return its rows (or its skip reason); NativeReplayError propagates (fail closed)."""
    from catanrl_value_rows import game_rows, policy_world
    from tools.openhex.arena import play_game
    seed, index, cfg = task
    if 'w' not in _WORLD:
        _WORLD['w'] = policy_world(cfg['world_policy'])
    world_of, stub = _WORLD['w']
    name, labels, rotation = lineup(cfg, seed, index)
    specs = [WRAP + cfg['seats'][label] for label in labels]
    by_position = [labels[(p - rotation) % 4] for p in range(4)]
    captured = {}
    started = time.perf_counter()
    row, _ = play_game(seed, rotation, specs, cfg['max_actions'],
                       capture_replay=lambda table: captured.update(r=replay_from_table(table, seed, by_position)))
    game = {'seed': seed, 'lineup': name, 'rotation': rotation, 'seats': by_position, 'turns': row['turns'],
            'actions': row['actions'], 'winner_position': row['winner_position'], 'healthy': row['healthy'],
            'truncated': row['truncated'], 'crash': row['crash'], 'play_s': row['seconds'],
            'plugin_errors': sum(row['bridge_errors']), 'rejected': sum(row['rejected']),
            'gs_runtime': next((d.get('runtime') for d in (row.get('plugin_diagnostics') or {}).values()
                                if d.get('runtime')), None)}
    if 'r' not in captured:
        skip = 'truncated' if row['truncated'] else 'unhealthy'
        return {'index': seed, 'id': f'arena-value-{seed}', 'sha256': None, 'skip': skip, 'rows': [], 'game': game,
                'replay': None}
    replay = captured['r']
    raw = json.dumps(replay, sort_keys=True, separators=(',', ':')).encode()
    rows, stats = game_rows(replay, cfg['stride'], world_of, stub)
    game.update(rows=stats['rows'], end_turns=stats['end_turns'], rows_s=round(stats['seconds'], 3),
                total_s=round(time.perf_counter() - started, 3))
    return {'index': seed, 'id': f'arena-value-{seed}', 'sha256': hashlib.sha256(raw).hexdigest(), 'skip': None,
            'rows': rows, 'game': game, 'replay': raw}


def write_games(out, split, number, results):
    """Per-game records and replays beside the shard (gzip mtime 0), names the shard inventory never globs."""
    stem = out / f'{split}-{number:04d}'
    with open(f'{stem}.games.jsonl.gz', 'xb') as f, gzip.GzipFile(fileobj=f, mode='wb', mtime=0) as z:
        for r in results:
            z.write((json.dumps({**r['game'], 'replay_sha256': r['sha256'], 'skip': r['skip']}) + '\n').encode())
    with open(f'{stem}.replays.jsonl.gz', 'xb') as f, gzip.GzipFile(fileobj=f, mode='wb', mtime=0) as z:
        for r in results:
            if r['replay'] is not None:
                z.write(r['replay'] + b'\n')


def check_health(cfg, counts):
    played = counts['games']
    if played and counts['unhealthy'] > cfg['max_unhealthy_fraction'] * played:
        raise ValueError(f'{counts["unhealthy"]} unhealthy games of {played} exceed the declared bound')


# ------------------------------------------------------------------------------------------------- producer
def bind_r15_tiles(cfg):
    """The R15 seat's float32 Accelerate binding through the arena's own matched control (``bind_tiles``)."""
    from scripts.openhex_arena import TILES_FIELDS, bind_tiles
    return bind_tiles({'role': 'dev', **{k: cfg[k] for k in TILES_FIELDS},
                       'matchups': [{'candidate': cfg['seats']['r15'], 'opponents': []}]})


def external_identity(cfg):
    """The catanrl seat's pinned identity (as ``arena.run_matchup`` records it)."""
    from tools.openhex import catanrl
    from tools.openhex.arena import parse_seat
    arg = parse_seat(cfg['seats']['catanrl'])['arg']
    probed = catanrl.probe(arg)
    if catanrl.identity(ROOT / 'runs/external/catanrl', arg) != probed:
        raise ValueError('catanrl identity differs from its probe')
    return probed


def measure_indices(cfg, games):
    """Block positions of the declared measurement games, walking the lineups round-robin (each lineup's first slots in
    turn). Refuses any ``games`` but the declared positive ``measurement.games``."""
    declared = cfg['measurement'].get('games')
    if not isinstance(declared, int) or isinstance(declared, bool) or declared <= 0:
        raise GateRefused('measurement.games must be a declared positive count')
    if not isinstance(games, int) or isinstance(games, bool) or games != declared:
        raise GateRefused(f'--measure plays exactly the declared {declared} measurement games, not {games!r}')
    starts, at = [], 0
    for x in cfg['lineups'].values():
        starts.append((at, x['share']))
        at += x['share']
    out = []
    for i in range(games):
        first, share = starts[i % len(starts)]
        k = i // len(starts)
        out.append((k // share) * cfg['lineup_cycle'] + first + k % share)
    return out


def measure_seeds(cfg, games):
    """The seeds ``--measure games`` plays, refused unless they are exactly the declared ``measurement.seed_set``."""
    lo = cfg['measurement']['seed']
    seeds = [lo + i for i in measure_indices(cfg, games)]
    if seeds != cfg['measurement'].get('seed_set'):
        raise GateRefused('the measurement seeds differ from the declared measurement.seed_set')
    return seeds


def run(cfg, out, workers, *, measure=None):
    seeds = None if measure is None else measure_seeds(cfg, measure)   # refuse before any import, gate or worker
    import numpy as np
    from artifact_guard import producer_provenance
    from catan_ai.engine import BACKEND
    from openhex_replay_rows import write_shard
    from scripts.openhex_build import verify
    from tools.openhex.arena import source_revision
    gate = None if seeds else check_gate(cfg)
    source = source_revision()
    if BACKEND != 'cython' or (source['dirty'] and not seeds):
        raise ValueError('a clean Cython producer is required')
    engine = verify()
    if engine['commit'] != cfg['openhex_commit']:
        raise ValueError('reference engine differs from the declared OpenHex commit')
    tiles = bind_r15_tiles(cfg)
    catanrl_identity = external_identity(cfg)
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    counts = {'games': 0, 'unhealthy': 0, 'truncated': 0, 'rows': {}}
    written, lineups = {}, {}
    previous = os.environ.get('PYTHONHASHSEED')
    os.environ['PYTHONHASHSEED'] = '0'   # as arena.run_games: read by each spawned interpreter
    from scripts._worker_env import single_thread_blas
    ctx = multiprocessing.get_context('spawn')
    try:
        with single_thread_blas(workers), \
                concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            if seeds:
                lo = cfg['measurement']['seed']
                results = list(pool.map(play, [(s, s - lo, cfg) for s in seeds], chunksize=1))
                report = {'kind': 'arena-value-rows-measurement', 'games': [r['game'] for r in results],
                          'native_replay_failures': 0, 'workers': workers, 'tiles': tiles,
                          'catanrl': catanrl_identity, 'source': source, 'openhex': engine,
                          'elapsed_s': time.monotonic() - started, 'rows_written': 0}
                (out / 'measurement.json').write_text(json.dumps(report, indent=1))
                return report
            for split, (lo, n) in cfg['split'].items():
                size = cfg['shard_games']
                for start in range(0, n, size):
                    seeds = range(lo + start, lo + start + size)
                    results = list(pool.map(play, [(s, s - lo, cfg) for s in seeds], chunksize=1))
                    for r in results:
                        counts['games'] += 1
                        counts['unhealthy'] += r['skip'] == 'unhealthy'
                        counts['truncated'] += r['skip'] == 'truncated'
                        key = f'{split}:{r["game"]["lineup"]}'
                        lineups[key] = lineups.get(key, 0) + 1
                    check_health(cfg, counts)
                    number = start // size
                    sidecar = write_shard(np, out, split, number, (seeds[0], seeds[-1]), results, bot_ids(),
                                          compressed=True)
                    write_games(out, split, number, results)
                    written[f'{split}-{number:04d}'] = sidecar['npz_sha256']
                    counts['rows'][split] = counts['rows'].get(split, 0) + sidecar['rows']
    finally:
        if previous is None:
            os.environ.pop('PYTHONHASHSEED', None)
        else:
            os.environ['PYTHONHASHSEED'] = previous
    if source_revision() != source or external_identity(cfg) != catanrl_identity:
        raise ValueError('the producer or the catanrl seat changed during generation')
    from train_value_v2 import DATA_KEYS   # value_arms.check_roots compares these with the declaration
    keys = (*DATA_KEYS, 'max_actions', 'lineups', 'lineup_cycle', 'seats', 'world_policy')
    done = {'kind': DONE_KIND, 'config': {k: cfg.get(k) for k in keys}, 'declaration': cfg, 'gate': gate,
            'tiles': tiles, 'catanrl': catanrl_identity, 'openhex': engine, 'shards': written, 'rows': counts['rows'],
            'counts': counts, 'lineups': lineups, 'native_replay_failures': 0,
            'arrays_sha256': hashlib.sha256(''.join(written[k] for k in sorted(written)).encode()).hexdigest(),
            'elapsed_s': time.monotonic() - started, 'provenance': producer_provenance()}
    with (out / 'DONE.json').open('x') as stream:
        json.dump(done, stream, indent=1)
    return done


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--config', type=Path, default=ROOT / 'experiments' / 'value-data-gs.json')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--measure', type=int, default=None,
                        help='play the N (= measurement.games) declared scratch games; report cost, write no rows')
    parser.add_argument('--check', action='store_true', help='only check the gates (rc 2 when refused)')
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    try:
        if args.check:
            print(json.dumps(check_gate(cfg)))
            return 0
        if args.out is None:
            parser.error('--out is required')
        done = run(cfg, args.out, args.workers, measure=args.measure)
    except GateRefused as exc:
        print(f'refused: {exc}', file=sys.stderr)
        return 2
    print(json.dumps({k: done.get(k) for k in ('rows', 'counts', 'arrays_sha256', 'elapsed_s')}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
