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
import platform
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
# Older producers ignore unknown top-level keys. Make them refuse these declarations.
NATIVE_PRODUCER = PRODUCER + '#r20-native-record-v2'
R22_NATIVE_PRODUCER = PRODUCER + '#r22-native-record-v1'
DONE_KIND = 'onpolicy-arena-value-shards-v1'
LABELS = ('ours', 'gs', 'catanrl')
BOT_CODES = {label: code for code, label in enumerate(LABELS)}
WRAP = 'plugin:scripts.arena_value_rows:seat:'
SHARD_FILES = ('npz', 'json', 'games.jsonl.gz', 'replays.jsonl.gz')
SEARCH_FILES = ('search.npz', 'search.jsonl.gz')   # with a declared ``search_record`` block (scripts/search_record.py)
RECORD_WRAP = 'plugin:scripts.search_record:seat:'
GS_ACCEL = 'tools.openhex.goodsettler_accel'
GS_BACKENDS = ('tools.openhex.goodsettler', GS_ACCEL)
SEARCH_KEYS = {'prior_fill', 'contested_only', 'root_row', 'offers', 'teacher', 'compresslevel'}
# Producer opt-ins that keep every decoded output byte of the stock producer (each qualified by a byte-identical
# smoke against the stock seat before a declaration enables it): view_context (#580, scripts/vpto_perf_view_context
# installed with verify=False on every record planner the seat builds during the game: the v3 context of a decision is
# rotated across seat switches instead of rebuilt), local_record (#596, one privacy-filter transfer per state and
# game-scoped public board reuse in a serial worker), reuse_deflate (#588, worker-packed raw DEFLATE segments passed
# through into search.npz x.npy; decoded bytes identical, archive bytes differ).
PERF_KEYS = {'view_context', 'local_record', 'reuse_deflate'}
NATIVE_DIR = ROOT / 'runs' / 'r20-native-rows-v1'
NATIVE_ROWS = ('native-v3-setup-trade-v1', 'native-v3-setup-trade-paired-p1-v1')
R20_RECORD = ('plugin:scripts.vpto_perf_record_priors:make_r16_vp_to_v3_record_seat:'
              'checkpoints/value-c01vm')
R22_RECORD = 'plugin:scripts.r22_record:make_r22_record_seat:checkpoints/value-c02v'
NATIVE_SEATS = {NATIVE_PRODUCER: R20_RECORD, R22_NATIVE_PRODUCER: R22_RECORD}   # each producer name binds one seat
REPLAY_GZIP_LEVEL = 6   # Codex 2026-12-16: ~69% less compression CPU than level 9 for ~7.7% larger replay files


class Refused(ValueError):
    pass


# ------------------------------------------------------------------------------------------------- declaration
def load_config(path, *, smoke_seat=None, host=None):
    """The declaration with ``seats.ours`` resolved to the selected generator seat.

    Production refuses unless ``status`` is ``ready`` and ``selected_seat`` names one of ``seat_options`` (the launch
    commit sets it by ``selection_rule``). ``smoke_seat`` (an option key) plays the declared ``smoke`` block only."""
    cfg = json.loads(Path(path).read_text())
    expected = tuple(NATIVE_SEATS) if 'record_rows' in cfg else (PRODUCER,)
    if cfg.get('producer') not in expected or cfg.get('point') != 'end_turn':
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
    if 'hosts' in cfg:   # every host has its own seed blocks and its own root (no shared filesystem, no merge)
        if host not in cfg['hosts']:
            raise Refused(f'--host must be one of {sorted(cfg["hosts"])} for this declaration')
        every = [(h, lo, n) for h, x in cfg['hosts'].items() for lo, n in x['split'].values()]
        if any(a[1] < b[1] + b[2] and b[1] < a[1] + a[2] for i, a in enumerate(every) for b in every[i + 1:]):
            raise Refused('host seed blocks overlap')
        cfg = {**cfg, 'host': host}
        if smoke_seat is None:
            cfg['split'] = cfg['hosts'][host]['split']
    elif host is not None:
        raise Refused('this declaration has no hosts block; --host is not allowed')
    from tools.openhex.arena import parse_seat
    if parse_seat(cfg['seats']['gs'])['module'] == GS_ACCEL:
        accel_pins(cfg)   # a declared accel GoodSettler is a qualified build, or nothing loads
    rec = cfg.get('search_record')
    if rec is not None:
        if set(rec) != SEARCH_KEYS:
            raise Refused(f'search_record declares exactly {sorted(SEARCH_KEYS)}')
        if rec['teacher'] is not None and rec['teacher'].get('kind') != 'wide_beam':
            raise Refused(f'teacher {rec["teacher"].get("kind")!r} is not available on this tree (wide_beam only)')
    perf = cfg.get('perf')
    if perf is not None and (not isinstance(perf, dict) or not set(perf) <= PERF_KEYS
                             or any(not isinstance(v, bool) for v in perf.values())):
        raise Refused(f'perf declares booleans among {sorted(PERF_KEYS)}')
    if perf and perf.get('reuse_deflate') and not rec:
        raise Refused('perf.reuse_deflate needs a search_record block')
    if 'record_rows' in cfg:
        if (cfg['record_rows'] not in NATIVE_ROWS or selected != NATIVE_SEATS[cfg['producer']] or not rec
                or not (perf or {}).get('view_context') or cfg.get('tiles_dtype') != 'float32'
                or cfg.get('tiles_accel') is not True):
            raise Refused('record_rows requires a native record mode, its declared seat, search, view_context and float32 Accelerate')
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


def shard_kinds(cfg):
    """The files of one shard under ``cfg``: the value-row files, plus the search recording when declared."""
    return SHARD_FILES + (SEARCH_FILES if cfg.get('search_record') else ())


# ------------------------------------------------------------------------------------------------- row columns
DEV_CARDS = ('victory_point', 'knight', 'monopoly', 'year_of_plenty', 'road_building')   # encoder-v2 own-card order
HISTORY_CARDS = ('monopoly', 'year_of_plenty', 'road_building')
CTX_COLUMNS = (*(f'played_r{r}_{c}' for r in range(4) for c in HISTORY_CARDS), *(f'bought_{c}' for c in DEV_CARDS),
               'played_development', 'free_roads')
EXTRA_COLUMNS = ('ctx', 'final_vp', 'rank', 'turns_total', 'lineup', 'leaf')


def public_context(view):
    """The 19 small public integers that, with the encoder-v2 row, give the encoder-v3 row of an end-of-turn view
    (``encoding_v3.context``: development cards each seat has played, seat-relative; own cards bought this turn;
    played_development; free roads). Phase is ``actions`` and rolled is true at every end_turn handoff."""
    seat = view.seat
    played = [[0, 0, 0] for _ in range(4)]
    for event in view.events:
        action = event.get('action') or {}
        if action.get('type') == 'play_development' and action.get('card') in HISTORY_CARDS:
            played[(event['seat'] - seat) & 3][HISTORY_CARDS.index(action['card'])] += 1
    me = view.players[seat]
    bought = [0] * 5
    for card, turn in zip(me.development or (), me.development_turns or ()):
        if turn == view.turn:
            bought[DEV_CARDS.index(card)] += 1
    return [*(n for p in played for n in p), *bought, int(bool(view.played_development)), int(view.free_roads)]


def row_columns(cfg, name, rows, stats, leaf_of):
    """Per-row ``EXTRA_COLUMNS``: public context (uint8[19]), final points seat-relative (uint8[4]), rank (1 = most
    points), game length, lineup code (declaration order) and ``leaf`` (the search's raw value logit of the chosen
    plan at that seat's last recorded decision of that turn; NaN where none, e.g. outside seats)."""
    import numpy as np
    final = stats['final_points']
    rel = [[final[(seat + k) & 3] for k in range(4)] for _turn, seat, *_ in rows]
    return {'ctx': np.asarray(stats['extras'], np.uint8).reshape(len(rows), len(CTX_COLUMNS)),
            'final_vp': np.asarray(rel, np.uint8).reshape(len(rows), 4),
            'rank': np.asarray([1 + sum(v > r[0] for v in r) for r in rel], np.uint8),
            'turns_total': np.full(len(rows), stats['turns'], np.int16),
            'lineup': np.full(len(rows), list(cfg['lineups']).index(name), np.uint8),
            'leaf': np.asarray([leaf_of.get((turn, seat), np.nan) for turn, seat, *_ in rows], np.float32)}


# ------------------------------------------------------------------------------------------------- one game
_WORLD = {}


def play(task):
    """One declared game: its rows and replay (or its skip reason). NativeReplayError propagates (fail closed).
    The declaration's ``perf`` opt-ins (PERF_KEYS) are set for this game in this worker; none changes a decoded
    output byte (each is qualified by a byte-identical smoke against the stock producer)."""
    import contextlib
    perf = task[2].get('perf') or {}
    board = None
    with contextlib.ExitStack() as stack:
        if perf.get('view_context'):
            stack.enter_context(view_context_planners(task[2].get('record_rows')))
        if perf.get('local_record'):
            from scripts.vpto_perf_fresh_view import fresh_views
            from scripts.vpto_perf_prod_board import local_board
            stack.enter_context(fresh_views())   # #596: serial worker main thread only (spawned pool workers)
            board = stack.enter_context(local_board())
        result = _play(task)
    if board is not None and (board.misses != 1 or not board.hits):
        raise RuntimeError('perf.local_record: expected repeated reconstruction on one public board')
    return result


def native_record(original, mode, arg, rng, dtype=None):
    # Only the explicit qualification reference may use the stock float64 planner.
    # Actual game seats must inherit the arena binding from the qualified parent.
    from unittest.mock import patch

    from catan_ai.arena_tiles import ENV, attest, bound_dtype
    from scripts.vpto_perf_native_record import make_native_record_planner

    if mode not in NATIVE_ROWS or arg not in {seat.rsplit(':', 1)[1] for seat in NATIVE_SEATS.values()}:
        raise Refused('unexpected native record identity')
    if dtype == 'float64':
        return original(arg, rng, dtype)
    if (bound_dtype() if dtype is None else dtype) != 'float32':
        raise Refused('unbound native record seat')
    with patch.dict(os.environ, {ENV: 'float32'}):
        bot = make_native_record_planner(arg, rng, build_dir=NATIVE_DIR,
                                         reuse_p1=mode == NATIVE_ROWS[1])
    admission = bot.admission_identity()
    if admission.get('offline_record_rows') != mode or admission.get('offline_record_prior') != 'full-v1':
        raise Refused('native record rows or prior differ from declaration')
    return attest(bot)


def view_context_planners(mode=None):
    """perf.view_context (#580), scoped to one game: every planner the record seat factory builds
    (``vpto_perf_record_priors.make_record_planner``, looked up at call time by its per-game factory) gets
    ``vpto_perf_view_context.install(net, verify=False)`` on its fresh v3 serving net. Codex's modules are unchanged."""
    from unittest.mock import patch
    from scripts import vpto_perf_record_priors as rp
    from scripts.vpto_perf_view_context import install
    original = rp.make_record_planner

    def make_record_planner(*args, **kwargs):
        bot = original(*args, **kwargs) if mode is None else native_record(original, mode, *args, **kwargs)
        install(bot.net, verify=False)
        return bot
    return patch.object(rp, 'make_record_planner', make_record_planner)


def _play(task):
    from arena_value_rows import replay_from_table
    from catanrl_value_rows import game_rows, policy_world
    from tools.openhex.arena import play_game
    seed, index, cfg = task
    if 'w' not in _WORLD:
        _WORLD['w'] = policy_world(cfg['world_policy'])
    world_of, stub = _WORLD['w']
    name, labels, rotation = lineup(cfg, seed, index)
    recording = cfg.get('search_record')
    specs = [WRAP + (RECORD_WRAP if recording and label == 'ours' else '') + cfg['seats'][label] for label in labels]
    by_position = [labels[(p - rotation) % 4] for p in range(4)]
    captured = {}
    started = time.perf_counter()
    if recording:
        from scripts import search_record   # the module the seat plugin (RECORD_WRAP) imports: one SINK
        search_record.OPTIONS.update({k: v for k, v in recording.items() if k != 'compresslevel'})
        sink = search_record.SINK = search_record.GameSink(seed)
    try:
        row, _ = play_game(seed, rotation, specs, cfg['max_actions'],
                           capture_replay=lambda table: captured.update(r=replay_from_table(table, seed, by_position)))
    finally:
        if recording:
            search_record.SINK = None
    search = (search_record.pack(sink.payload(), recording['compresslevel'],
                                 segments=bool((cfg.get('perf') or {}).get('reuse_deflate')))
              if recording else None)
    game = {'seed': seed, 'lineup': name, 'rotation': rotation, 'seats': by_position, 'turns': row['turns'],
            'actions': row['actions'], 'winner_position': row['winner_position'], 'healthy': row['healthy'],
            'truncated': row['truncated'], 'crash': row['crash'], 'play_s': row['seconds'],
            'plugin_errors': sum(row['bridge_errors']), 'rejected': sum(row['rejected']),
            'gs_runtimes': {p: d['runtime'] for p, d in sorted((row.get('plugin_diagnostics') or {}).items())
                            if isinstance(d, dict) and 'runtime' in d}}
    if 'r' not in captured:
        skip = 'truncated' if row['truncated'] else 'unhealthy'
        return {'index': seed, 'id': f'onpolicy-{seed}', 'sha256': None, 'skip': skip, 'rows': [], 'game': game,
                'replay': None, 'search': None}
    replay = captured['r']
    raw = json.dumps(replay, sort_keys=True, separators=(',', ':')).encode()
    rows, stats = game_rows(replay, cfg['stride'], world_of, stub, select=row_selector(seed, cfg['stride']),
                            extra=public_context)
    leaf_of = {}
    for rec in (sink.records if recording else ()):
        if rec.get('kind') == 'plan' and rec['chosen'] is not None:
            leaf_of[(rec['turn'], rec['seat'])] = search_record._f(rec['plans'][rec['chosen']]['raw'])
    columns = row_columns(cfg, name, rows, stats, leaf_of)
    game.update(rows=stats['rows'], end_turns=stats['end_turns'], rows_s=round(stats['seconds'], 3),
                total_s=round(time.perf_counter() - started, 3))
    game.update(final_points=stats['final_points'], leaf_rows=int((columns['leaf'] == columns['leaf']).sum()))
    if search is not None:
        game.update(search_decisions=search['decisions'], search_rows=search['rows'])
    return {'index': seed, 'id': f'onpolicy-{seed}', 'sha256': hashlib.sha256(raw).hexdigest(), 'skip': None,
            'rows': rows, 'game': game, 'replay': raw, 'search': search, 'columns': columns}


# ------------------------------------------------------------------------------------------------- shards
def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stem_of(out, split, number):
    return Path(out) / f'{split}-{number:04d}'


def shard_paths(stem, kinds=SHARD_FILES):
    """Value-row files beside the stem; search files under ``search/`` (``search/<stem>.npz`` and ``.jsonl.gz``), where
    the ``<split>-*.npz`` inventory of train_value_v2.iter_shards never sees them."""
    stem = Path(stem)
    return {kind: (stem.parent / 'search' / f'{stem.name}.{kind[len("search."):]}' if kind.startswith('search.')
                   else Path(f'{stem}.{kind}')) for kind in kinds}


def ok_path(stem):
    """``<out>/ok/<stem>.json``: outside the ``<split>-*.json`` names the shard inventory globs."""
    return Path(stem).parent / 'ok' / f'{Path(stem).name}.json'


def complete(stem, split=None, number=None, kinds=SHARD_FILES):
    """The shard's ok record, or None when it has none (a partial shard). A malformed record, one for another shard,
    or a sealed shard whose files no longer match it refuses (fail closed; nothing sealed is deleted)."""
    ok = ok_path(stem)
    if not ok.is_file():
        return None
    try:
        rec = json.loads(ok.read_text())
        digests = {k: rec['sha256'][k] for k in kinds}
        if set(rec['sha256']) != set(kinds):
            raise KeyError(f'files {sorted(rec["sha256"])}')
    except (ValueError, KeyError, TypeError) as exc:
        raise Refused(f'{ok}: malformed ok record ({exc}); refusing to resume') from exc
    if (split, number) != (None, None) and (rec.get('split'), rec.get('number')) != (split, number):
        raise Refused(f'{ok}: the ok record names another shard')
    for k, p in shard_paths(stem, kinds).items():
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
    for p in [*shard_paths(stem, SHARD_FILES + SEARCH_FILES).values(), ok_path(stem)]:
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
    for p in shard_paths(stem, SHARD_FILES + SEARCH_FILES).values():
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


def write_search(out, split, number, results, level):
    """``<stem>.search.jsonl.gz`` (one record per searched decision, game order) and ``<stem>.search.npz`` (the S0
    afterstate arrays x/game/decision/plan/weight, deflated at ``level``, fixed timestamps: deterministic). Games
    arrive packed (``search_record.pack``) and are inflated one at a time into the streams."""
    import zipfile
    import zlib
    import numpy as np
    paths = shard_paths(Path(out) / f'{split}-{number:04d}', SEARCH_FILES)
    paths['search.npz'].parent.mkdir(exist_ok=True)
    packs = [r['search'] for r in results if r['search'] is not None]
    with open(paths['search.jsonl.gz'], 'xb') as f, \
            gzip.GzipFile(fileobj=f, mode='wb', mtime=0, compresslevel=level) as z:
        for p in packs:
            z.write(zlib.decompress(p['lines_z']))
    widths = {p['width'] for p in packs if p['rows']}
    if len(widths) > 1:
        raise Refused(f'afterstate widths differ within a shard: {sorted(widths)}')
    width, n = (widths.pop() if widths else 0), sum(p['rows'] for p in packs)
    from scripts.search_record import PLAN_ARRAYS, PLAN_DTYPES
    kinds = (('decision', 'int32'), ('game', 'int64'), ('plan', 'int16'), ('weight', 'float32'),
             *((f'p_{a}', dt) for a, dt in zip(PLAN_ARRAYS, PLAN_DTYPES, strict=True)))
    small = {k: np.concatenate([p[k] for p in packs]).astype(dt) if packs else np.zeros(0, dt) for k, dt in kinds}
    with open(paths['search.npz'], 'xb') as f, zipfile.ZipFile(f, 'w', zipfile.ZIP_DEFLATED, compresslevel=level) as z:
        for key in sorted([*small, 'x']):
            info = zipfile.ZipInfo(f'{key}.npy', date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            if key == 'x' and any('x_seg' in p for p in packs):   # perf.reuse_deflate (#588): pass segments through
                if not all('x_seg' in p for p in packs):
                    raise Refused('search packs mix stock and segment x payloads within a shard')
                import io
                from scripts.vpto_perf_deflate import write_prepacked
                head = io.BytesIO()
                np.lib.format.write_array_header_1_0(head, {'descr': np.lib.format.dtype_to_descr(np.dtype(np.float16)),
                                                            'fortran_order': False, 'shape': (n, width)})
                write_prepacked(z, info, head.getvalue(), ((p['x_seg'], p['x_adler']) for p in packs if p['rows']),
                                level=level)
                continue
            with z.open(info, 'w', force_zip64=True) as member:
                if key == 'x':
                    header = {'descr': np.lib.format.dtype_to_descr(np.dtype(np.float16)), 'fortran_order': False,
                              'shape': (n, width)}
                    np.lib.format.write_array_header_1_0(member, header)
                    for p in packs:
                        if p['rows']:
                            member.write(zlib.decompress(p['x_z']))
                else:
                    np.lib.format.write_array(member, np.ascontiguousarray(small[key]), allow_pickle=False)
    return {'decisions': sum(p['decisions'] for p in packs), 'rows': n, 'width': width}


def write_value_shard(np, out, split, number, block, results, extra):
    """``openhex_replay_rows.write_shard`` (compressed, same arrays, same sidecar; that file is a hash-pinned serving
    dependency and stays untouched) with the ``EXTRA_COLUMNS`` merged in (``leaf`` replaces the NaN column)."""
    from train_value_v2 import file_sha256, shard_stats
    rows = [(r['index'], row) for r in results for row in r['rows']]
    ids = bot_ids()
    arrays = {'x': np.asarray([row[3] for _, row in rows], dtype=np.float16).reshape(len(rows), -1),
              'y': np.asarray([row[4] for _, row in rows], dtype=np.uint8),
              'game': np.asarray([g for g, _ in rows], dtype=np.int32),
              'leaf': np.full(len(rows), np.nan, dtype=np.float32),
              'shared': np.full(len(rows), np.nan, dtype=np.float32),
              'seat': np.asarray([row[1] for _, row in rows], dtype=np.int8),
              'turn': np.asarray([row[0] for _, row in rows], dtype=np.int16),
              'bot': np.asarray([ids[row[2]] for _, row in rows], dtype=np.int16)}
    if any(len(v) != len(rows) for v in extra.values()):
        raise Refused('extra columns do not match the rows')
    arrays.update(extra)
    name = out / f'{split}-{number:04d}.npz'
    with name.open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    sidecar = {'split': split, 'seeds': list(block), **shard_stats(arrays), 'npz_sha256': file_sha256(name),
               'source_sha256': {str(r['index']): r['sha256'] for r in results},
               'game_ids': {str(r['index']): r['id'] for r in results},
               'skipped_games': {str(r['index']): r['skip'] for r in results if r['skip']}}
    with name.with_suffix('.json').open('x') as stream:
        json.dump(sidecar, stream)
    return sidecar


def write_complete_shard(out, split, number, seeds, results, session, cfg=None):
    """npz + sidecar (openhex_replay_rows.write_shard), games + replays (``write_games``), the search recording
    when declared (``write_search``), then ok."""
    import numpy as np
    from openhex_replay_rows import write_shard
    cfg = cfg or {}
    with_cols = [r['columns'] for r in results if r.get('columns') is not None and r['rows']]
    extra = ({k: np.concatenate([c[k] for c in with_cols]) for k in EXTRA_COLUMNS} if with_cols else None)
    if extra is None:
        sidecar = write_shard(np, Path(out), split, number, (seeds[0], seeds[-1]), results, bot_ids(), compressed=True)
    else:
        sidecar = write_value_shard(np, Path(out), split, number, (seeds[0], seeds[-1]), results, extra)
    write_games(Path(out), split, number, results)
    search = (write_search(out, split, number, results, cfg['search_record']['compresslevel'])
              if cfg.get('search_record') else None)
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
           'sha256': {k: file_sha(p) for k, p in shard_paths(stem, shard_kinds(cfg)).items()}}
    if search is not None:
        rec['search'] = search
    if cfg.get('host') is not None:
        rec['host'] = cfg['host']
    publish_ok(stem, rec)
    return rec


def sample_hashes(result, cfg):
    """Use the actual writers for a single game. Compare decoded bytes, including NPY headers."""
    import tempfile
    import zipfile

    seed = result['index']
    game = result['game']
    if (result['skip'] or not result['rows'] or not result['search'] or not result['search']['rows']
            or not game['healthy'] or game['truncated'] or game['plugin_errors'] or game['rejected']):
        raise Refused(f'stock parity needs a healthy recording with value and search rows at seed {seed}')
    hashes = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_complete_shard(root, 'sample', 0, [seed], [result], 'sample', cfg)
        paths = shard_paths(root / 'sample-0000', shard_kinds(cfg))
        for kind in ('npz', 'search.npz'):
            with zipfile.ZipFile(paths[kind]) as archive:
                for name in archive.namelist():
                    with archive.open(name) as stream:
                        hashes[f'{kind}/{name}'] = hashlib.file_digest(stream, 'sha256').hexdigest()
        for kind in ('replays.jsonl.gz', 'search.jsonl.gz'):
            with gzip.open(paths[kind]) as stream:
                hashes[kind] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return hashes


def play_checked_shard(pool, tasks, out, number):
    """Native v2 samples one game per shard. Rotate through the ten-slot R20 lineup cycle.
    Schedule stock in the same pool and HOLD boundary. Never count its rows in the dataset.
    """
    cfg = tasks[0][2]
    if 'record_rows' not in cfg:
        return play_shard(pool, tasks, out)
    offset = (7 * number) % len(tasks)
    seed, index, _ = tasks[offset]
    stock = dict(cfg, producer=PRODUCER)
    del stock['record_rows']
    results = play_shard(pool, [(seed, index, stock), *tasks], out)
    if results is None:
        return None
    control = results.pop(0)
    candidate = results[offset]
    if control['index'] != seed or candidate['index'] != seed:
        raise Refused(f'wrong stock parity sample at seed {seed}')
    expected = sample_hashes(control, stock)
    actual = sample_hashes(candidate, cfg)
    if actual != expected or control['game']['gs_runtimes'] != candidate['game']['gs_runtimes']:
        raise Refused(f'stock parity mismatch at seed {seed}')
    # This evidence is covered by the games.jsonl.gz digest on resume and in DONE.
    candidate['game']['stock_parity'] = {'seed': seed, 'decoded_sha256': actual}
    return None if hold_state(out) == 'now' else results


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
def check_record_builds(expected):
    """Rehash both files even when the native loaders have cached the libraries.
    Never invoke a loader that can rebuild a missing or modified file during this check.
    """
    from tools.openhex import fast_encode, v3_accel

    try:
        for name, module, directory in (('v3_accel', v3_accel, NATIVE_DIR),
                                        ('fast_encode', fast_encode, NATIVE_DIR / 'setup')):
            receipt = json.loads((directory / 'build.json').read_text())
            if (receipt != expected[name] or receipt['binary'] != module.BINARY_NAME
                    or file_sha(directory / module.BINARY_NAME) != receipt['binary_sha256']):
                raise Refused(f'{name} native build changed')
    except (KeyError, OSError, TypeError, ValueError) as exc:
        raise Refused(f'cannot verify native builds: {exc}') from exc


def load_record_builds(expected=None):
    """Parent pins the loader receipts. Each spawned worker checks them before playing."""
    from tools.openhex import fast_encode, v3_accel

    if expected is not None:
        check_record_builds(expected)
    builds = {'v3_accel': v3_accel.load_library(NATIVE_DIR)[1],
              'fast_encode': fast_encode.load_library(NATIVE_DIR / 'setup')[1]}
    if expected is not None and builds != expected:
        raise Refused('loaded native builds differ from parent')
    check_record_builds(builds)
    return builds


def bind_ours_tiles(cfg):
    """The generator seat's float32 Accelerate binding through the arena's own matched control (``bind_tiles``). With
    ``perf.view_context`` the qualification traces (``vpto_perf_record_priors.traces``, float64 vs float32) build the
    same rotated planners the workers play (``view_context_planners``, restored on exit or failure)."""
    import contextlib
    from scripts.openhex_arena import TILES_FIELDS, bind_tiles
    builds = load_record_builds() if 'record_rows' in cfg else None
    rotate = (cfg.get('perf') or {}).get('view_context')
    scope = view_context_planners(cfg.get('record_rows')) if rotate else contextlib.nullcontext()
    with scope:
        tiles = bind_tiles({'role': 'dev', **{k: cfg[k] for k in TILES_FIELDS},
                            'matchups': [{'candidate': cfg['seats']['ours'], 'opponents': []}]})
    if 'record_rows' in cfg:
        check_record_builds(builds)
        return {**tiles, 'native_builds': builds, 'offline_record_rows': cfg['record_rows'], 'offline_record_prior': 'full-v1'}
    return tiles


def external_identity(cfg):
    from tools.openhex import catanrl
    from tools.openhex.arena import parse_seat
    arg = parse_seat(cfg['seats']['catanrl'])['arg']
    probed = catanrl.probe(arg)
    if catanrl.identity(ROOT / 'runs/external/catanrl', arg) != probed:
        raise Refused('catanrl identity differs from its probe')
    return probed


def accel_pins(cfg):
    """(binary sha256, C++ source sha256) of the declared accel GoodSettler build (``goodsettler_accel_runtime``),
    refused unless both are declared and a committed PASS record in tools/openhex/goodsettler_accel_qualified.json
    names exactly that binary with that source (``openhex_arena.qualified_accel_binaries``)."""
    from scripts.openhex_arena import qualified_accel_binaries
    block = cfg.get('goodsettler_accel_runtime') or {}
    pins = (block.get('binary_sha256'), block.get('source_sha256'))
    if not all(isinstance(v, str) and len(v) == 64 for v in pins):
        raise Refused('accel GoodSettler seats need goodsettler_accel_runtime.binary_sha256 and source_sha256')
    record = qualified_accel_binaries().get(pins[0])
    if record is None or record.get('accel_source_sha256') != pins[1]:
        raise Refused(f'accel GoodSettler binary {pins[0][:12]} / source {pins[1][:12]} has no PASS qualification')
    return pins


def goodsettler_identity(cfg=None):
    """This process's GoodSettler runtime probe from the backend the declaration seats (``seats.gs``'s module:
    ``tools.openhex.goodsettler``, the pinned PyTorch worker, which refuses other source, weights or threads; or
    ``tools.openhex.goodsettler_accel``, the qualified in-process Accelerate engine, #564). Every GoodSettler seat of
    every game must report exactly this identity. An accel probe must also be the declared, qualified build
    (``accel_pins``: binary and C++ source sha256, Accelerate linked); it runs at every session start (resume
    included) and before every shard's publication (``verify_session``), so an unqualified rebuild never plays."""
    import importlib
    from tools.openhex.arena import parse_seat
    module = parse_seat(cfg['seats']['gs'])['module'] if cfg else 'tools.openhex.goodsettler'
    if module not in GS_BACKENDS:
        raise Refused(f'unknown GoodSettler backend {module}')
    ident = dict(importlib.import_module(module).runtime(os.getpid()).identity)
    if module == GS_ACCEL:
        binary, source = accel_pins(cfg)
        if (ident.get('accel_binary_sha256'), ident.get('accel_source_sha256')) != (binary, source) \
                or ident.get('accelerate') is not True or ident.get('backend') != 'accel-fp32':
            raise Refused(f'accel GoodSettler runtime {str(ident.get("accel_binary_sha256"))[:12]} is not the declared '
                          f'qualified build {binary[:12]}')
    return ident


def current_identity(cfg):
    """The identities a session must keep from start to its last published shard."""
    from tools.openhex.arena import source_revision
    return {'source': source_revision(), 'catanrl': external_identity(cfg), 'goodsettler': goodsettler_identity(cfg)}


def verify_session(cfg, ident, out, sid):
    """Refuse, and invalidate session ``sid`` (``invalidate``), unless the current identities equal the session's."""
    now = current_identity(cfg)
    differ = sorted(k for k in now if now[k] != ident[k])
    if 'record_rows' in cfg:
        try:
            check_record_builds(ident['tiles']['native_builds'])
        except (KeyError, Refused) as exc:
            invalidate(out, sid, f'native build drift: {exc}')
            raise Refused(f'native build drift during session {sid}: {exc}') from exc
    if differ:
        invalidate(out, sid, f'identity drift on {differ}')
        raise Refused(f'{differ} changed during session {sid}; its shards are quarantined and will be played again')


def weights_identity(cfg):
    """sha256 of the generator seat's value export (npz + meta) and the u158 prior it loads."""
    from tools.openhex.arena import parse_seat
    stem = parse_seat(cfg['seats']['ours'])['arg']
    return {p: file_sha(ROOT / p) for p in (f'{stem}.npz', f'{stem}.meta.json', 'checkpoints/u158.npz')}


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
            'host': cfg.get('host'), 'hostname': platform.node(), 'weights': weights_identity(cfg),
            'tiles': bind_ours_tiles(cfg), 'catanrl': external_identity(cfg), 'goodsettler': goodsettler_identity(cfg)}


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
    kinds = shard_kinds(cfg)
    # Only now (identity checked, RUN.json ours): remove this producer's own interrupted publications, by exact name
    remove_own_temporaries(out, plan)
    sid = f'{time.strftime("%Y%m%dT%H%M%S")}-{os.getpid()}-{uuid.uuid4().hex[:12]}'   # unique per session
    invalid = invalid_sessions(out)
    recs, todo = {}, []
    for split, number, first, offset in plan:
        stem = stem_of(out, split, number)
        rec = complete(stem, split, number, kinds)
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
    started, written, held = time.monotonic(), 0, None
    previous = os.environ.get('PYTHONHASHSEED')
    os.environ['PYTHONHASHSEED'] = '0'   # as arena.run_games: read by each spawned interpreter
    from scripts._worker_env import single_thread_blas
    ctx = multiprocessing.get_context('spawn')
    pool_options = {}
    if 'record_rows' in cfg:
        pool_options = dict(initializer=load_record_builds, initargs=(ident['tiles']['native_builds'],))
    try:
        with single_thread_blas(workers), \
                concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx, **pool_options) as pool:
            for split, number, first, _offset in todo:
                if max_shards is not None and written >= max_shards:
                    break
                if hours is not None and time.monotonic() - started >= hours * 3600:
                    break
                if hold_state(out) is not None:
                    held = hold_state(out)
                    break
                lo = cfg['split'][split][0]
                seeds = list(range(first, first + cfg['shard_games']))
                t0 = time.monotonic()
                results = play_checked_shard(pool, [(s, s - lo, cfg) for s in seeds], out, number)
                if results is None:   # HOLD 'now': the in-flight shard is discarded, nothing of it is written
                    held = 'now'
                    log(json.dumps({'held': 'now', 'discarded_shard': f'{split}-{number:04d}'}), flush=True)
                    break
                check_goodsettler(results, ident['goodsettler'])
                verify_session(cfg, ident, out, sid)   # before this shard's ok: drift publishes nothing
                rec = write_complete_shard(out, split, number, seeds, results, sid, cfg)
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
               'ended': time.strftime('%Y-%m-%dT%H:%M:%S%z'), **({'held': held} if held else {}),
               **({'host': cfg['host']} if cfg.get('host') else {})}
    with (out / 'SESSIONS.jsonl').open('a') as stream:
        stream.write(json.dumps(session) + '\n')
    if len(recs) < len(plan):
        return {'status': 'held' if held else 'partial', 'complete': len(recs), 'of': len(plan), **session}
    return seal(cfg, out, plan, recs, ident, producer_provenance())


def hold_state(out):
    """``<out>/HOLD``: None (absent), ``'now'`` (its text is ``now``: abort the in-flight shard, discarding it) or
    ``'shard'`` (any other content: stop after the shard in flight)."""
    path = Path(out) / 'HOLD'
    try:
        return 'now' if path.read_text().strip() == 'now' else 'shard'
    except FileNotFoundError:
        return None


def play_shard(pool, tasks, out, poll=2.0):
    """The shard's results in seed order, or None when ``HOLD`` says ``now`` at any point before the shard is
    accepted: before each submission, while games run (every ``poll`` seconds) and once more after the last game has
    returned. Pending games are cancelled and running ones finish into nothing (no file of the shard is written before
    this returns results, so a held shard never counts and is played again on resume). A worker failure propagates
    (``result()`` is called outside the polling wait, so a game that raised, ``TimeoutError`` included, is never
    mistaken for a game still running)."""
    futures = []

    def held():
        if hold_state(out) != 'now':
            return False
        for f in futures:
            f.cancel()
        return True

    for task in tasks:
        if held():
            return None
        futures.append(pool.submit(play, task))
    pending = set(futures)
    while pending:
        _done, pending = concurrent.futures.wait(pending, timeout=poll)
        if held():
            return None
    results = [f.result() for f in futures]   # every future is done: a worker exception is raised here
    if held():
        return None
    return results


def seal(cfg, out, plan, recs, ident, provenance):
    from train_value_v2 import DATA_KEYS   # value_arms.check_roots compares these with the declaration
    ordered = [recs[stem_of(out, s, n).name] for s, n, *_ in plan]
    counts, rows, lineups = totals(ordered)
    written = {f'{r["split"]}-{r["number"]:04d}': r['sha256']['npz'] for r in ordered}
    sessions = [json.loads(line) for line in (out / 'SESSIONS.jsonl').read_text().splitlines()]
    keys = (*DATA_KEYS, 'max_actions', 'lineups', 'lineup_cycle', 'seats', 'world_policy')
    done = {'kind': DONE_KIND, 'config': {k: cfg.get(k) for k in keys}, 'declaration': cfg, 'identity': ident,
            'host': cfg.get('host'),
            'search': ({'decisions': sum(r['search']['decisions'] for r in ordered),
                        'rows': sum(r['search']['rows'] for r in ordered)} if cfg.get('search_record') else None),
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
        kinds = SHARD_FILES + (SEARCH_FILES if (done.get('declaration') or {}).get('search_record') else ())
        ok = ok and all(set(d) == set(kinds) for d in files.values())
        digest = hashlib.sha256(''.join(shards[k] for k in sorted(shards)).encode()).hexdigest()
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise Refused(f'{path}: malformed seal ({exc})') from exc
    if not ok or digest != done.get('arrays_sha256'):
        raise Refused(f'{path}: the seal does not bind its shard inventory')
    for stem, digests in files.items():
        if digests.get('npz') != shards[stem]:
            raise Refused(f'{path}: {stem} npz digest contradicts the seal')
        for kind, p in shard_paths(Path(out) / stem, kinds).items():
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
    parser.add_argument('--host', default=None, help='this session\'s host (declarations with a hosts block)')
    parser.add_argument('--check-seal', action='store_true',
                        help='only verify an existing DONE.json against its shard files (rc 0 valid, 2 refused)')
    args = parser.parse_args(argv)
    if args.check_seal:
        try:
            if args.config is None:
                done = check_seal(args.out)
            else:
                done = check_seal(args.out, load_config(args.config, smoke_seat=args.smoke_seat, host=args.host),
                                  args.config)
        except (Refused, OSError) as exc:
            print(f'refused: {exc}', file=sys.stderr)
            return 2
        print(json.dumps({'sealed': True, 'arrays_sha256': done['arrays_sha256']}))
        return 0
    if args.config is None:
        args.config = ROOT / 'experiments' / 'value-data-vpto-500k.json'
    try:
        cfg = load_config(args.config, smoke_seat=args.smoke_seat, host=args.host)
        result = run(cfg, args.config, args.out, args.workers, max_shards=args.max_shards, hours=args.hours,
                     smoke=args.smoke_seat is not None)
    except Refused as exc:
        print(f'refused: {exc}', file=sys.stderr)
        return 2
    print(json.dumps(result, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
