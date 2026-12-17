"""On-policy value rows and full game records from the served stack, resumable shard by shard
(experiments/value-data-vpto-500k.json).

Each game is played live in the local OpenHex arena (``tools.openhex.arena.play_game``) by the lineup its block
position fixes: self-play (four seats of the declared generator), or one generator seat against three GoodSettler or
three catanrl seats. In the same worker, as the game ends, its in-memory reference event log is replayed natively in
lockstep and encoder-v2 value rows are taken as ``scripts/arena_value_rows.py`` (the gs root of t17) takes them
(``catanrl_value_rows.game_rows``: native end_turn handoffs, one per ``stride`` at a seed-hashed position that rotates
block by block (``row_selector``), ``Observation.for_policy`` of the acting seat,
the declared world policy's ``_world``, float16 features, label = that seat won). Rows come from every seat; the
shard's ``bot`` array records which label played it (``BOT_CODES``). Rows are written during generation (#88): no
corpus is stored first and read back by a later pass, and no policy chooses anything in the replay.

Records: every shard keeps ``<stem>.replays.jsonl.gz`` (the full OpenHex replay of each healthy game: board, seed,
turn order, events and action log; what ``catanrl_value_rows.native_replay`` and encoder v3's ``value_rows_v3.py``
catanrl mode read) and ``<stem>.games.jsonl.gz`` (per-game outcome, lineup, rotation, seats, timing, replay sha256).
Any encoder's rows can be rebuilt from these without a policy.

Resume: a shard is complete only when its ``ok/<stem>.json`` (written last, linked into place atomically) exists and
the sha256 of its npz, sidecar, games and replays files match it; a malformed or conflicting ok record, or a sealed
shard whose files differ, refuses (nothing sealed is deleted). On start, the files of a shard without an ok record are
removed and that shard is played again (every game is a function of its seed, so a replayed shard is identical). ``RUN.json`` pins the declaration,
source head, OpenHex engine, tiles binding, catanrl identity and GoodSettler runtime probe of the first session (every
GoodSettler seat of every game must report that probe before its shard is written); a later session refuses unless
all of them are equal. ``--max-shards`` / ``--hours`` end a session cleanly after a shard; the same command resumes.
``DONE.json`` and ``RUN.json`` are published atomically (temporary file + exclusive link); ``DONE.json`` is written
once every declared shard is complete, and an existing one counts only if ``check_seal`` verifies it.

    CATAN_TILES_ACCEL=1 uv run --group native --with numpy python scripts/cython_run.py -- \\
        env CATAN_TILES_ACCEL=1 uv run --group native --with numpy python \\
        scripts/onpolicy_rows.py --config experiments/value-data-vpto-500k.json --out runs/value-data-vpto-500k \\
        --workers 30 --hours 10
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import re
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

PRODUCER = 'scripts/onpolicy_rows.py'
DONE_KIND = 'onpolicy-arena-value-shards-v1'
LABELS = ('ours', 'gs', 'catanrl')
BOT_CODES = {label: code for code, label in enumerate(LABELS)}
WRAP = 'plugin:scripts.arena_value_rows:seat:'
SHARD_FILES = ('npz', 'json', 'games.jsonl.gz', 'replays.jsonl.gz')
REPLAY_GZIP_LEVEL = 6   # Codex 2026-12-16: ~69% less compression CPU than level 9 for ~7.7% larger replay files


class Refused(ValueError):
    pass


# ------------------------------------------------------------------------------------------------- declaration
def load_config(path, *, smoke_seat=None):
    """The declaration with ``seats.ours`` resolved to the selected generator seat.

    Production refuses unless ``status`` is ``ready`` and ``selected_seat`` names one of ``seat_options`` (the launch
    commit sets it by ``selection_rule``). ``smoke_seat`` (an option key) plays the declared ``smoke`` block only."""
    cfg = json.loads(Path(path).read_text())
    if cfg.get('producer') != PRODUCER or cfg.get('point') != 'end_turn':
        raise Refused('not an on-policy arena value-row declaration')
    if set(cfg['seats']) != set(LABELS) - {'ours'}:
        raise Refused(f'seats must declare exactly {sorted(set(LABELS) - {"ours"})} (ours comes from seat_options)')
    options = cfg['seat_options']
    if smoke_seat is not None:
        if smoke_seat not in options:
            raise Refused(f'--smoke-seat must be one of {sorted(options)}')
        selected = options[smoke_seat]
        block = cfg['smoke']
        cfg = {**cfg, 'split': {'smoke': [block['seed'], block['games']]}, 'shard_games': block['shard_games']}
    else:
        selected = cfg.get('selected_seat')
        if selected is None:
            raise Refused('selected_seat is null; the launch commit sets it by selection_rule, citing the receipt')
        if selected not in options.values():
            raise Refused(f'selected_seat {selected!r} is not one of the seat_options')
        if cfg.get('status') != 'ready':
            raise Refused(f'status is {cfg.get("status")!r}, not ready; no game may be produced yet')
    cfg = {**cfg, 'seats': {'ours': selected, **cfg['seats']}}
    lineups = cfg['lineups']
    if sum(x['share'] for x in lineups.values()) != cfg['lineup_cycle']:
        raise Refused('lineup shares must sum to the cycle')
    for name, x in lineups.items():
        if len(x['seats']) != 4 or x['seats'][0] != 'ours' or any(s not in LABELS for s in x['seats']):
            raise Refused(f'{name}: a lineup is four labels with ours first')
    for split, (_, n) in cfg['split'].items():
        if n % cfg['lineup_cycle'] or n % cfg['shard_games']:
            raise Refused(f'{split}: block size must be a multiple of the lineup cycle and the shard size')
    blocks = [set(range(lo, lo + n)) for lo, n in cfg['split'].values()]
    if any(a & b for i, a in enumerate(blocks) for b in blocks[i + 1:]):
        raise Refused('declared splits overlap')
    return cfg


def lineup(cfg, seed, index):
    """(lineup name, labels by spec slot [ours, *opponents], our rotation) of the game at block position ``index``."""
    slot, at = index % cfg['lineup_cycle'], 0
    name = next(n for n, x in cfg['lineups'].items() if slot < (at := at + x['share']))
    return name, list(cfg['lineups'][name]['seats']), random.Random(seed).randrange(4)


def row_selector(seed, stride):
    """``select(k)`` for the k-th first-per-(turn, seat) end_turn handoff: one handoff in each block of ``stride``,
    at in-block position ``(base + k // stride) % stride`` with ``base`` a hash of the seed.

    The gs root's ``k % stride == seed % stride`` aliases this declaration's lineup cycle (split starts and the cycle
    are multiples of 4 = stride, so ``seed % 4 == index % 4``): on ordinary cyclic turns each lineup would sample one
    fixed turn-order position (Codex pre-review of fabd773). Rotating the position block by block covers every
    position of every lineup at the same budget (one row per ``stride`` handoffs); the seed is unchanged."""
    base = int.from_bytes(hashlib.sha256(f'onpolicy-rows:{seed}'.encode()).digest()[:8], 'big') % stride

    def select(k):
        return k % stride == (base + k // stride) % stride
    return select


def bot_ids():
    return {f'{label}-{s}': code for label, code in BOT_CODES.items() for s in range(4)}


def shards_of(cfg):
    """[(split, number, first seed, block offset)] for every declared shard, in order."""
    out = []
    for split, (lo, n) in cfg['split'].items():
        for start in range(0, n, cfg['shard_games']):
            out.append((split, start // cfg['shard_games'], lo + start, start))
    return out


# ------------------------------------------------------------------------------------------------- one game
_WORLD = {}


def play(task):
    """One declared game: its rows and replay (or its skip reason). NativeReplayError propagates (fail closed)."""
    from arena_value_rows import replay_from_table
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
            'gs_runtimes': {p: d['runtime'] for p, d in sorted((row.get('plugin_diagnostics') or {}).items())
                            if isinstance(d, dict) and 'runtime' in d}}
    if 'r' not in captured:
        skip = 'truncated' if row['truncated'] else 'unhealthy'
        return {'index': seed, 'id': f'onpolicy-{seed}', 'sha256': None, 'skip': skip, 'rows': [], 'game': game,
                'replay': None}
    replay = captured['r']
    raw = json.dumps(replay, sort_keys=True, separators=(',', ':')).encode()
    rows, stats = game_rows(replay, cfg['stride'], world_of, stub, select=row_selector(seed, cfg['stride']))
    game.update(rows=stats['rows'], end_turns=stats['end_turns'], rows_s=round(stats['seconds'], 3),
                total_s=round(time.perf_counter() - started, 3))
    return {'index': seed, 'id': f'onpolicy-{seed}', 'sha256': hashlib.sha256(raw).hexdigest(), 'skip': None,
            'rows': rows, 'game': game, 'replay': raw}


# ------------------------------------------------------------------------------------------------- shards
def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stem_of(out, split, number):
    return Path(out) / f'{split}-{number:04d}'


def shard_paths(stem):
    return {kind: Path(f'{stem}.{kind}') for kind in SHARD_FILES}


def ok_path(stem):
    """``<out>/ok/<stem>.json``: outside the ``<split>-*.json`` names the shard inventory globs."""
    return Path(stem).parent / 'ok' / f'{Path(stem).name}.json'


def complete(stem, split=None, number=None):
    """The shard's ok record, or None when it has none (a partial shard). A malformed record, one for another shard,
    or a sealed shard whose files no longer match it refuses (fail closed; nothing sealed is deleted)."""
    ok = ok_path(stem)
    if not ok.is_file():
        return None
    try:
        rec = json.loads(ok.read_text())
        digests = {k: rec['sha256'][k] for k in SHARD_FILES}
    except (ValueError, KeyError, TypeError) as exc:
        raise Refused(f'{ok}: malformed ok record ({exc}); refusing to resume') from exc
    if (split, number) != (None, None) and (rec.get('split'), rec.get('number')) != (split, number):
        raise Refused(f'{ok}: the ok record names another shard')
    for k, p in shard_paths(stem).items():
        if not p.is_file() or file_sha(p) != digests[k]:
            raise Refused(f'{ok}: sealed shard file {p.name} is missing or differs from its ok record')
    return rec


def publish_json(final, obj):
    """Write ``obj`` to a temporary file, then link it into place exclusively (never torn, never replaced)."""
    final = Path(final)
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.parent / f'.{final.name}.{os.getpid()}.tmp'
    with tmp.open('x') as stream:
        json.dump(obj, stream)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(tmp, final)
    finally:
        tmp.unlink()


def publish_ok(stem, rec):
    publish_json(ok_path(stem), rec)


def invalid_sessions(out):
    return {p.stem for p in (Path(out) / 'invalid').glob('*.json')}


def quarantine(out, stem, sid):
    """Move a shard of an invalidated session (its files and ok record) to ``quarantine/<sid>/``; it is played again.
    Nothing is deleted."""
    dest = Path(out) / 'quarantine' / sid
    (dest / 'ok').mkdir(parents=True, exist_ok=True)
    moved = []
    for p in [*shard_paths(stem).values(), ok_path(stem)]:
        if p.exists():
            target = dest / p.relative_to(Path(out))
            if target.exists():
                raise Refused(f'{target} exists; refusing to overwrite quarantined output')
            p.rename(target)
            moved.append(p.name)
    return moved


def invalidate(out, sid, reason):
    """Persist that session ``sid`` failed a drift check (invalid/<sid>.json, before anything moves), then quarantine
    every shard it published, so no later session can count or seal them. Earlier verified sessions are kept."""
    publish_json(Path(out) / 'invalid' / f'{sid}.json', {'session': sid, 'reason': reason,
                                                         'at': time.strftime('%Y-%m-%dT%H:%M:%S%z')})
    for stem_ok in sorted((Path(out) / 'ok').glob('*.json')):
        if json.loads(stem_ok.read_text()).get('session') == sid:
            quarantine(out, Path(out) / stem_ok.stem, sid)


def clear_partial(stem):
    """Remove every file of an incomplete shard (it is played again from its seeds). Returns the names removed."""
    removed = []
    if ok_path(stem).exists():
        raise Refused(f'{ok_path(stem)} exists; a sealed shard is never cleared')
    for p in shard_paths(stem).values():
        if p.exists():
            p.unlink()
            removed.append(p.name)
    return removed


def write_games(out, split, number, results):
    """arena_value_rows.write_games's two files (same names and lines, gzip mtime 0), with the replay stream at
    ``REPLAY_GZIP_LEVEL`` instead of the default 9 (decompressed content identical)."""
    stem = Path(out) / f'{split}-{number:04d}'
    with open(f'{stem}.games.jsonl.gz', 'xb') as f, gzip.GzipFile(fileobj=f, mode='wb', mtime=0) as z:
        for r in results:
            z.write((json.dumps({**r['game'], 'replay_sha256': r['sha256'], 'skip': r['skip']}) + '\n').encode())
    with open(f'{stem}.replays.jsonl.gz', 'xb') as f, \
            gzip.GzipFile(fileobj=f, mode='wb', mtime=0, compresslevel=REPLAY_GZIP_LEVEL) as z:
        for r in results:
            if r['replay'] is not None:
                z.write(r['replay'] + b'\n')


def write_complete_shard(out, split, number, seeds, results, session):
    """npz + sidecar (openhex_replay_rows.write_shard), games + replays (``write_games``), then ok."""
    import numpy as np
    from openhex_replay_rows import write_shard
    sidecar = write_shard(np, Path(out), split, number, (seeds[0], seeds[-1]), results, bot_ids(), compressed=True)
    write_games(Path(out), split, number, results)
    stem = stem_of(out, split, number)
    counts = {'games': len(results), 'unhealthy': sum(r['skip'] == 'unhealthy' for r in results),
              'truncated': sum(r['skip'] == 'truncated' for r in results)}
    lineups, play_s = {}, {}
    for r in results:
        lineups[r['game']['lineup']] = lineups.get(r['game']['lineup'], 0) + 1
        play_s[r['game']['lineup']] = play_s.get(r['game']['lineup'], 0.0) + float(r['game']['play_s'] or 0.0)
    rec = {'split': split, 'number': number, 'session': session, 'seeds': [seeds[0], seeds[-1]],
           'rows': sidecar['rows'],
           'counts': counts, 'lineups': lineups, 'play_s': {k: round(v, 3) for k, v in play_s.items()},
           'sha256': {k: file_sha(p) for k, p in shard_paths(stem).items()}}
    publish_ok(stem, rec)
    return rec


def check_goodsettler(results, probe):
    """Refuse unless every GoodSettler seat of every game reports exactly the session's probed runtime identity
    (engine sha256, torch and numpy versions, weights sha256, threads, source), and no other seat reports one."""
    for r in results:
        game = r['game']
        expected = {str(p) for p, label in enumerate(game['seats']) if label == 'gs'}
        runtimes = game.get('gs_runtimes') or {}
        if set(runtimes) != expected:
            raise Refused(f'seed {game["seed"]}: GoodSettler runtimes at positions {sorted(runtimes)}, '
                          f'seated at {sorted(expected)}')
        if any(ident != probe for ident in runtimes.values()):
            raise Refused(f'seed {game["seed"]}: a GoodSettler seat ran another runtime than the session probe')


def check_health(cfg, counts):
    if counts['games'] and counts['unhealthy'] > cfg['max_unhealthy_fraction'] * counts['games']:
        raise Refused(f'{counts["unhealthy"]} unhealthy games of {counts["games"]} exceed the declared bound')


def totals(recs):
    counts = {'games': 0, 'unhealthy': 0, 'truncated': 0}
    rows, lineups = {}, {}
    for rec in recs:
        for k in counts:
            counts[k] += rec['counts'][k]
        rows[rec['split']] = rows.get(rec['split'], 0) + rec['rows']
        for name, n in rec['lineups'].items():
            key = f'{rec["split"]}:{name}'
            lineups[key] = lineups.get(key, 0) + n
    return counts, rows, lineups


# ------------------------------------------------------------------------------------------------- session
def bind_ours_tiles(cfg):
    """The generator seat's float32 Accelerate binding through the arena's own matched control (``bind_tiles``)."""
    from scripts.openhex_arena import TILES_FIELDS, bind_tiles
    return bind_tiles({'role': 'dev', **{k: cfg[k] for k in TILES_FIELDS},
                       'matchups': [{'candidate': cfg['seats']['ours'], 'opponents': []}]})


def external_identity(cfg):
    from tools.openhex import catanrl
    from tools.openhex.arena import parse_seat
    arg = parse_seat(cfg['seats']['catanrl'])['arg']
    probed = catanrl.probe(arg)
    if catanrl.identity(ROOT / 'runs/external/catanrl', arg) != probed:
        raise Refused('catanrl identity differs from its probe')
    return probed


def goodsettler_identity():
    """This process's GoodSettler worker probe (``goodsettler.Worker`` refuses other source, weights or threads)."""
    from tools.openhex import goodsettler
    return dict(goodsettler.runtime(os.getpid()).identity)


def current_identity(cfg):
    """The identities a session must keep from start to its last published shard."""
    from tools.openhex.arena import source_revision
    return {'source': source_revision(), 'catanrl': external_identity(cfg), 'goodsettler': goodsettler_identity()}


def verify_session(cfg, ident, out, sid):
    """Refuse, and invalidate session ``sid`` (``invalidate``), unless the current identities equal the session's."""
    now = current_identity(cfg)
    differ = sorted(k for k in now if now[k] != ident[k])
    if differ:
        invalidate(out, sid, f'identity drift on {differ}')
        raise Refused(f'{differ} changed during session {sid}; its shards are quarantined and will be played again')


def session_identity(cfg, config_path, *, smoke):
    from catan_ai.engine import BACKEND
    from scripts.openhex_build import verify
    from tools.openhex.arena import source_revision
    source = source_revision()
    if BACKEND != 'cython' or (source['dirty'] and not smoke):
        raise Refused('a clean Cython producer is required')
    engine = verify()
    if engine['commit'] != cfg['openhex_commit']:
        raise Refused('reference engine differs from the declared OpenHex commit')
    return {'config_sha256': file_sha(config_path), 'seats': cfg['seats'], 'split': cfg['split'],
            'shard_games': cfg['shard_games'], 'source': source, 'openhex': engine,
            'tiles': bind_ours_tiles(cfg), 'catanrl': external_identity(cfg), 'goodsettler': goodsettler_identity()}


def run(cfg, config_path, out, workers, *, max_shards=None, hours=None, smoke=False, log=print):
    from artifact_guard import producer_provenance
    out = Path(out)
    if (out / 'DONE.json').exists():   # final only if valid AND the seal of this very workload
        done = check_seal(out, cfg, config_path)
        return {'status': 'sealed', 'already': True, 'arrays_sha256': done['arrays_sha256']}
    ident = session_identity(cfg, config_path, smoke=smoke)
    out.mkdir(parents=True, exist_ok=True)
    run_path = out / 'RUN.json'
    if run_path.exists():
        try:
            first = json.loads(run_path.read_text())
            first['identity'].items()
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise Refused(f'{run_path}: malformed run record ({exc}); refusing to resume') from exc
        differ = [k for k in ident if first['identity'].get(k) != ident[k]]
        if differ:
            raise Refused(f'resume refused: this session differs from RUN.json on {differ}')
    else:
        publish_json(run_path, {'kind': DONE_KIND, 'identity': ident, 'declaration': cfg})
    plan = shards_of(cfg)
    # Only now (identity checked, RUN.json ours): remove this producer's own interrupted publications, by exact name
    remove_own_temporaries(out, plan)
    sid = f'{time.strftime("%Y%m%dT%H%M%S")}-{os.getpid()}-{uuid.uuid4().hex[:12]}'   # unique per session
    invalid = invalid_sessions(out)
    recs, todo = {}, []
    for split, number, first, offset in plan:
        stem = stem_of(out, split, number)
        rec = complete(stem, split, number)
        if rec is not None and rec.get('session') in invalid:   # an invalidation interrupted before its moves
            log(json.dumps({'quarantined': quarantine(out, stem, rec['session'])}))
            rec = None
        if rec is None:
            removed = clear_partial(stem)
            if removed:
                log(json.dumps({'cleared_partial': removed}))
            todo.append((split, number, first, offset))
        else:
            recs[stem.name] = rec
    check_health(cfg, totals(recs.values())[0])
    started, written = time.monotonic(), 0
    previous = os.environ.get('PYTHONHASHSEED')
    os.environ['PYTHONHASHSEED'] = '0'   # as arena.run_games: read by each spawned interpreter
    from scripts._worker_env import single_thread_blas
    ctx = multiprocessing.get_context('spawn')
    try:
        with single_thread_blas(workers), \
                concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            for split, number, first, _offset in todo:
                if max_shards is not None and written >= max_shards:
                    break
                if hours is not None and time.monotonic() - started >= hours * 3600:
                    break
                lo = cfg['split'][split][0]
                seeds = list(range(first, first + cfg['shard_games']))
                t0 = time.monotonic()
                results = list(pool.map(play, [(s, s - lo, cfg) for s in seeds], chunksize=1))
                check_goodsettler(results, ident['goodsettler'])
                verify_session(cfg, ident, out, sid)   # before this shard's ok: drift publishes nothing
                rec = write_complete_shard(out, split, number, seeds, results, sid)
                recs[stem_of(out, split, number).name] = rec
                written += 1
                check_health(cfg, totals(recs.values())[0])
                log(json.dumps({'shard': f'{split}-{number:04d}', 'rows': rec['rows'], 'counts': rec['counts'],
                                'seconds': round(time.monotonic() - t0, 1), 'complete': len(recs),
                                'of': len(plan)}), flush=True)
    finally:
        if previous is None:
            os.environ.pop('PYTHONHASHSEED', None)
        else:
            os.environ['PYTHONHASHSEED'] = previous
    verify_session(cfg, ident, out, sid)
    session = {'session': sid, 'shards_written': written, 'elapsed_s': round(time.monotonic() - started, 1), 'workers': workers,
               'ended': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    with (out / 'SESSIONS.jsonl').open('a') as stream:
        stream.write(json.dumps(session) + '\n')
    if len(recs) < len(plan):
        return {'status': 'partial', 'complete': len(recs), 'of': len(plan), **session}
    return seal(cfg, out, plan, recs, ident, producer_provenance())


def seal(cfg, out, plan, recs, ident, provenance):
    from train_value_v2 import DATA_KEYS   # value_arms.check_roots compares these with the declaration
    ordered = [recs[stem_of(out, s, n).name] for s, n, *_ in plan]
    counts, rows, lineups = totals(ordered)
    written = {f'{r["split"]}-{r["number"]:04d}': r['sha256']['npz'] for r in ordered}
    sessions = [json.loads(line) for line in (out / 'SESSIONS.jsonl').read_text().splitlines()]
    keys = (*DATA_KEYS, 'max_actions', 'lineups', 'lineup_cycle', 'seats', 'world_policy')
    done = {'kind': DONE_KIND, 'config': {k: cfg.get(k) for k in keys}, 'declaration': cfg, 'identity': ident,
            'shards': written, 'shard_files_sha256': {f'{r["split"]}-{r["number"]:04d}': r['sha256'] for r in ordered},
            'rows': rows, 'counts': counts, 'lineups': lineups, 'native_replay_failures': 0,
            'arrays_sha256': hashlib.sha256(''.join(written[k] for k in sorted(written)).encode()).hexdigest(),
            'replays_sha256': hashlib.sha256(''.join(r['sha256']['replays.jsonl.gz'] for r in ordered)
                                             .encode()).hexdigest(),
            'sessions': sessions, 'elapsed_s': round(sum(s['elapsed_s'] for s in sessions), 1),
            'provenance': provenance}
    publish_json(out / 'DONE.json', done)   # temporary file + exclusive link: never a torn seal
    return {'status': 'sealed', **{k: done[k] for k in ('rows', 'counts', 'arrays_sha256', 'replays_sha256',
                                                         'elapsed_s')}}


def own_temporaries(out, plan):
    """The temporary files ``publish_json`` leaves when interrupted before its link, for this run's RUN/DONE records
    and the ok records of ``plan``'s shards: ``.<name>.<pid>.tmp``. Any other file is never touched."""
    names = [(Path(out), 'RUN.json'), (Path(out), 'DONE.json')]
    names += [(Path(out) / 'ok', f'{split}-{number:04d}.json') for split, number, *_ in plan]
    found = []
    for folder, name in names:
        pattern = re.compile(rf'^\.{re.escape(name)}\.[0-9]+\.tmp$')
        if folder.is_dir():
            found += [p for p in folder.iterdir() if pattern.match(p.name) and p.is_file()]
    return found


def remove_own_temporaries(out, plan):
    for path in own_temporaries(out, plan):
        path.unlink()


def check_seal(out, cfg=None, config_path=None):
    """The parsed DONE.json after every shard file matches it, else Refused (a malformed or broken seal is never
    final; nothing is deleted). With ``cfg`` (and its ``config_path``), the seal must also be this exact workload:
    the same effective declaration (split, shard size, selected seat, lineups ...), exactly ``shards_of(cfg)``'s
    shard names and the same declaration file digest. Without ``cfg`` it verifies a seal standalone (e.g. a smoke)."""
    path = Path(out) / 'DONE.json'
    try:
        done = json.loads(path.read_text())
        shards, files = dict(done['shards']), dict(done['shard_files_sha256'])
        ok = done['kind'] == DONE_KIND and set(shards) == set(files) and bool(shards)
        digest = hashlib.sha256(''.join(shards[k] for k in sorted(shards)).encode()).hexdigest()
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise Refused(f'{path}: malformed seal ({exc})') from exc
    if not ok or digest != done.get('arrays_sha256'):
        raise Refused(f'{path}: the seal does not bind its shard inventory')
    for stem, digests in files.items():
        if digests.get('npz') != shards[stem]:
            raise Refused(f'{path}: {stem} npz digest contradicts the seal')
        for kind, p in shard_paths(Path(out) / stem).items():
            if not p.is_file() or file_sha(p) != digests.get(kind):
                raise Refused(f'{path}: sealed file {p.name} is missing or differs')
    if cfg is not None:
        expected = {f'{split}-{number:04d}' for split, number, *_ in shards_of(cfg)}
        sealed = done.get('declaration') or {}
        if set(shards) != expected:
            raise Refused(f'{path}: sealed shards are not this workload\'s {len(expected)} shards')
        if sealed != json.loads(json.dumps(cfg)):
            differ = sorted(k for k in set(sealed) | set(cfg) if sealed.get(k) != json.loads(json.dumps(cfg.get(k))))
            raise Refused(f'{path}: sealed under another declaration (differs on {differ})')
        if (sealed.get('seats') or {}).get('ours') != cfg['seats']['ours']:
            raise Refused(f'{path}: sealed with another generator seat')
        if config_path is not None and (done.get('identity') or {}).get('config_sha256') != file_sha(config_path):
            raise Refused(f'{path}: sealed under another declaration file')
    return done


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--config', type=Path, default=None,
                        help='the declaration (default experiments/value-data-vpto-500k.json); with --check-seal, '
                             'also require the seal to be this workload (omit it to verify a seal standalone)')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--max-shards', type=int, default=None, help='end this session after N new shards')
    parser.add_argument('--hours', type=float, default=None, help='start no new shard after H hours')
    parser.add_argument('--smoke-seat', default=None,
                        help='play only the declared smoke block with this seat_options key (no ready/selection)')
    parser.add_argument('--check-seal', action='store_true',
                        help='only verify an existing DONE.json against its shard files (rc 0 valid, 2 refused)')
    args = parser.parse_args(argv)
    if args.check_seal:
        try:
            if args.config is None:
                done = check_seal(args.out)
            else:
                done = check_seal(args.out, load_config(args.config, smoke_seat=args.smoke_seat), args.config)
        except (Refused, OSError) as exc:
            print(f'refused: {exc}', file=sys.stderr)
            return 2
        print(json.dumps({'sealed': True, 'arrays_sha256': done['arrays_sha256']}))
        return 0
    if args.config is None:
        args.config = ROOT / 'experiments' / 'value-data-vpto-500k.json'
    try:
        cfg = load_config(args.config, smoke_seat=args.smoke_seat)
        result = run(cfg, args.config, args.out, args.workers, max_shards=args.max_shards, hours=args.hours,
                     smoke=args.smoke_seat is not None)
    except Refused as exc:
        print(f'refused: {exc}', file=sys.stderr)
        return 2
    print(json.dumps(result, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
