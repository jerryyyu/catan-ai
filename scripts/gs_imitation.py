"""GoodSettler-imitation plan prior: GS turn states rebuilt from the sealed r19-500k replays, our planner's own
candidate menu at each one, GS's actual move as the label, and a plan-ranking head trained on it (#gs-imitation).

Out-of-loop experiment (Jerry 2026-12-19: extract value from the current 500k, no new data generation).

Extract (``extract``). Each replay of a sealed root (``<split>-NNNN.replays.jsonl.gz``, read-only, verified against
the shard's ``source_sha256``) is replayed action by action in a fresh ``LocalTable(seed)`` (the arena's own table:
pinned reference engine and table RNG); the table's event log must equal the replay's, else the game is refused.
Before every successful action of a GoodSettler seat at an ``actions`` decision (rolled, main phase), our record seat
(``vpto_perf_record_priors.make_record_planner`` on the producer's ``checkpoints/value-t16v3``, behind the same strict
``CountedBridge`` the arena seat uses, with the GS seat's own filtered state and filtered event stream) decides from
GS's chair with the search recorder installed (``search_record.install``). The recorder writes exactly what our seat
records about itself: the searched plans (raw value logit, u158 log prior, chosen plan), their afterstate rows and,
on every decision here (``teacher.fraction`` 1), the off-path wide-beam plans plus every legal first move
(``full_menu``), so GS's first move always has afterstate rows when it is legal in the bridge's allowed menu.

Hidden information. The planner sees only ``LocalTable.view(gs_color)`` (the server's ``filter_state_for_player``)
and ``get_events`` filtered for that color: GS's own hand, every other seat's public state and counted history,
nothing else. The replay's full-information log is used only to drive the table and to read GS's own next action
(the label). tests/test_gs_imitation.py scrambles the other seats' hands (same sizes) at the decision and requires
identical records and rows.

Label (per record): GS's next action, translated to the menu by forward-translating every allowed menu action with
the bridge's own ``Bridge._translate`` (knights by type) and comparing canonical OpenHex forms. Outcomes
(``gs_reason``): ``searched`` (some searched plan starts with GS's move), ``menu_only`` (legal and allowed, but our
beam never proposed it: only the teacher/full-menu rows cover it), ``player_trade`` (GS proposes/confirms/cancels a
player trade: no plan menu entry by design), ``not_in_menu`` (anything else). ``gs_plan`` is the searched plan equal
to GS's whole remaining turn (canonical forms, robber/steal steps dropped), else -1.

Features. Afterstate rows are expanded to encoder v3 with each decision's recorded context and pooled by the frozen
trunk (``search_head.Trunk``: identical code path to the search head) inside each worker; shards store float16
features (no raw rows) with the trunk's sha256.

Train (``train``). ``search_head.build_menus`` over the full menu (searched + teacher plans), restricted to labelled
decisions (``searched`` or ``menu_only``); the target is one-hot on GS's first-move group (``--blend L``: (1-L) x
one-hot + L x softmax(raw / 0.03) of our search). Head: ``search_head.make_head``; loss ``soft_ce``; AdamW, cosine;
the epoch with the lowest validation CE (held-out last games of the train shards) is kept.

Evaluate (``eval``). Held-out test-split games. GS turns: top-1 first-move agreement with GS for the new head, the
u158 prior, the search's own choice and any reference head (the c01 search heads), all scored over the searched
plans only (``group_logits(searched_only=True)``, as the search-head gate) on decisions where GS's move is searched;
the new head also over the full menu. Our seat: the recorded search shards of the same test split; how often each
scorer's top-1 is an expansion move (road / settlement) and the flip table head vs u158 by decision type.

    python scripts/cython_run.py -- env CATAN_TILES_ACCEL=1 CATAN_ARENA_TILES_DTYPE=float32 uv run ... python \\
        scripts/gs_imitation.py extract --root R --shards train-0000 --trunk-run T --out OUT --workers 5
    scripts/gs_imitation.py train --data OUT --trunk-run T --run RUN [--blend 0.0]
    scripts/gs_imitation.py eval --data OUT --run RUN --trunk-run T --ours-root R --ours-shard test-0000 --head NAME=PT
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import subprocess
import sys
import time

try:   # the label helpers are numpy-free (CI runs without numpy)
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

KIND = 'gs-imitation-extract-v1'
STEM = 'checkpoints/value-t16v3'
TEACHER = {'kind': 'wide_beam', 'fraction': 1.0, 'width': 12, 'depth': 5, 'full_menu': True}
TRADE_TYPES = ('proposeTrade', 'confirmTrade', 'cancelTrade', 'acceptTrade', 'rejectTrade', 'withdrawTradeAnswer')
SKIP_IN_PLAN = ('moveRobber', 'stealFromPlayer')
REASONS = ('searched', 'menu_only', 'player_trade', 'not_in_menu')
KINDS = ('road', 'settlement', 'city', 'dev_buy', 'dev_play', 'bank_trade', 'end_turn', 'other')
EXPANSION = ('road', 'settlement')


# ------------------------------------------------------------------------------------------------ labels
def canonical(action: dict) -> str:
    """A comparable key of an OpenHex action (road endpoints unordered; knights by type only)."""
    a = {k: v for k, v in action.items() if k not in ('player',)}
    kind = a.get('type')
    if kind == 'playKnight':
        return 'playKnight'
    if 'edge' in a and 'vertices' not in a:
        a['vertices'] = a.pop('edge')
    if 'vertices' in a:
        a['vertices'] = sorted((int(v['x']), int(v['y']), int(v['z'])) for v in a['vertices'])
    if 'vertex' in a:
        v = a['vertex']
        a['vertex'] = (int(v['x']), int(v['y']), int(v['z']))
    if kind == 'playYearOfPlenty':
        a['resources'] = sorted(a['resources'])
    if kind in ('buildRoad', 'placeFreeRoad'):
        a['type'] = 'buildRoad'
    return json.dumps(a, sort_keys=True)


def engine_kind(action: dict | None) -> str:
    """Decision type of an engine first move (``end_turn`` for an empty plan)."""
    t = (action or {'type': 'end_turn'})['type']
    return {'build_road': 'road', 'build_settlement': 'settlement', 'build_city': 'city',
            'buy_development': 'dev_buy', 'play_development': 'dev_play', 'bank_trade': 'bank_trade',
            'end_turn': 'end_turn'}.get(t, 'other')


def translator(state: dict, color: str, board: dict):
    """engine action -> canonical OpenHex key, at this decision (the bridge's own ``_translate``)."""
    from tools.openhex.decide import Bridge
    from tools.openhex.state import reconstruct
    game, obs, ctx = reconstruct(state, color, board, decision='actions')
    seat = ctx['seat']

    def key(action: dict) -> str:
        if action.get('type') == 'play_development' and action.get('card') == 'knight':
            return 'playKnight'
        if action.get('type') == 'end_turn':
            return canonical({'type': 'endTurn'})
        return canonical(Bridge._translate(None, action, game, None, seat, ctx)['action'])
    return key


def turn_rest(log: list[dict], k: int, color: str) -> tuple[list[dict], bool]:
    """GS's own successful actions from ``k`` to its ``endTurn`` (exclusive), robber/steal steps dropped;
    and whether a player trade happened in between."""
    out, traded = [], False
    for a in log[k:]:
        if a['color'] != color or not a['success']:
            continue
        t = a['action']['type']
        if t == 'endTurn':
            break
        if t in TRADE_TYPES:
            traded = True
            continue
        if t in SKIP_IN_PLAN:
            continue
        out.append(a['action'])
    return out, traded


def label(record: dict, gs_action: dict, rest: list[dict], traded: bool, key) -> dict:
    """GS label fields for one record (module docstring)."""
    menu_first = {}
    plans = record['plans']
    teacher = (record.get('teacher') or {}).get('plans', [])
    gs_key = canonical(gs_action)
    out = {'gs_action': gs_action, 'gs_kind': None, 'gs_first_move': -1, 'gs_reason': None, 'gs_plan': -1,
           'gs_turn_len': len(rest), 'gs_turn_traded': traded}
    if gs_action['type'] in TRADE_TYPES:
        out['gs_reason'] = 'player_trade'
        return out
    for p in plans + teacher:
        fm = p['first_move']
        if fm not in menu_first:
            menu_first[fm] = key(p['plan'][0]) if p['plan'] else canonical({'type': 'endTurn'})
    hit = [fm for fm, k in menu_first.items() if k == gs_key and fm >= 0]
    if not hit:
        out['gs_reason'] = 'not_in_menu'
        return out
    fm = hit[0]
    first_plan = next((p['plan'] for p in plans + teacher if p['first_move'] == fm), [])
    out['gs_first_move'] = fm
    out['gs_kind'] = engine_kind(first_plan[0] if first_plan else None)
    out['gs_reason'] = 'searched' if any(p['first_move'] == fm for p in plans) else 'menu_only'
    if not traded:
        want = [canonical(a) for a in rest]
        for i, p in enumerate(plans):
            if [key(a) for a in p['plan']] == want:
                out['gs_plan'] = i
                break
    return out


# ------------------------------------------------------------------------------------------------ extraction
def gs_colors(replay: dict) -> list[str]:
    return [p['color'] for p in replay['players'] if str(p['botId']).startswith('gs-')]


def play_replay(replay: dict, on_decision=None, *, scramble=None):
    """Replay ``replay`` in a fresh ``LocalTable``; ``on_decision(table, color, k, action)`` runs before each
    successful GS action at an ``actions`` decision. Refuses unless the table reproduces the logged events.
    ``scramble(table, color)`` (tests only) may perturb hidden state before a decision and must restore it."""
    from tools.openhex.client import LocalTable, reference
    reference()
    from tools.openhex.state import pending_decision
    table = LocalTable(replay['seed'])
    if table.colors != replay['turnOrder']:
        raise ValueError(f'{replay["seed"]}: table turn order {table.colors} != replay {replay["turnOrder"]}')
    table.client(table.colors[0]).enable_events()
    gs = set(gs_colors(replay))
    log = replay['actionLog']
    for k, a in enumerate(log):
        c = a['color']
        if c in gs and a['success'] and on_decision is not None:
            st = table.view(c)['state']
            if pending_decision(st, c)[0] == 'actions':
                restore = scramble(table, c) if scramble is not None else None
                try:
                    on_decision(table, c, k, a['action'])
                finally:
                    if restore is not None:
                        restore()
        res = table.submit(c, a['action'])
        if bool(res['success']) != bool(a['success']):
            raise ValueError(f'{replay["seed"]}: action {k} {a["action"]["type"]} success {res["success"]} '
                             f'differs from the log')
    from openhex.json_codec import _event_to_json
    made = [e if isinstance(e, dict) else _event_to_json(e) for e in table._events]
    if made != replay['events']:
        raise ValueError(f'{replay["seed"]}: replayed events differ from the logged events')
    return table


class Extractor:
    """Per-worker state: the trunk (CPU, one thread) and the recorder options."""

    def __init__(self, trunk_run: str | None):
        self.trunk = None
        if trunk_run:
            import torch
            torch.set_num_threads(1)
            from search_head import Trunk
            self.trunk = Trunk(torch, trunk_run, 'cpu')

    def game(self, replay: dict, *, scramble=None) -> dict:
        """Records (with labels) and payload arrays of one replay's GS decisions."""
        import search_record as sr
        from scripts.vpto_perf_record_priors import make_record_planner
        from tools.openhex.decide_counted import R14_POLICY, CountedBridge, local_events
        seed = replay['seed']
        sink = sr.GameSink(seed)
        bridges, board = {}, None
        game_id = f'gs-imitation-{seed}'
        log = replay['actionLog']
        counts = {r: 0 for r in REASONS}
        counts.update(decisions=0, recorded=0, unrecorded=0)

        def make_bridge(table, color):
            def factory(derived_seed):
                bot = make_record_planner(STEM, random.Random(derived_seed))
                return sr.install(bot, prior_fill=0.0, contested_only=False, root_row=False, offers=False,
                                  teacher=TEACHER)
            return CountedBridge(R14_POLICY, seed=seed, factory=factory, events_for=local_events(table.client(color)))

        def on_decision(table, color, k, action):
            nonlocal board
            if board is None:
                board = table.static_board()['board']
            state = table.view(color)['state']
            counts['decisions'] += 1
            before = len(sink.records)
            sr.SINK = sink
            try:
                reply = bridges[color].decide(state, color, board, game_id=game_id, decision='actions', offer=None,
                                              trade_answers={}, banned=[])
            finally:
                sr.SINK = None
            if len(sink.records) == before:
                # No ranked pick (one legal move, or a forced settlement): nothing to rank. Count the served move's
                # agreement with GS by GS's action type.
                counts['unrecorded'] += 1
                t = action['type']
                same = reply.get('action') is not None and canonical(reply['action']) == canonical(action)
                row = counts.setdefault('unrecorded_by_gs_type', {}).setdefault(t, [0, 0])
                row[0] += 1
                row[1] += int(same)
                return
            if len(sink.records) != before + 1:
                raise ValueError(f'{seed}: one decision emitted {len(sink.records) - before} records')
            rec = sink.records[-1]
            if rec.get('kind') != 'plan':
                counts['unrecorded'] += 1
                rec['gs'] = None
                return
            rest, traded = turn_rest(log, k, color)
            rec['gs'] = label(rec, action, rest, traded, translator(state, color, board))
            rec['gs_color'] = color
            rec['gs_action_index'] = k
            counts['recorded'] += 1
            counts[rec['gs']['gs_reason']] += 1

        def hook(table, color, k, action):
            if not bridges:   # every GS seat's stream is enabled before its first decision is asked
                for c in gs_colors(replay):
                    bridges[c] = make_bridge(table, c)
            on_decision(table, color, k, action)
        play_replay(replay, hook, scramble=scramble)
        payload = sink.payload()
        return {'seed': seed, 'records': sink.records, 'payload': payload, 'counts': counts}

    def features(self, out: dict) -> dict:
        """Replace the payload's raw rows by trunk features (encoder v3 via the recorded contexts)."""
        p = out['payload']
        if self.trunk is None or not len(p['x']):
            d = self.trunk.d if self.trunk is not None else 0
            p['feat'] = np.zeros((0, d), np.float16)
            p.pop('x')
            return out
        arrays = {'x': p['x'], 'game': p['game'], 'decision': p['decision'], 'lines': p['lines']}
        rows = self.trunk.rows(arrays)
        p['feat'] = self.trunk.features(rows)
        p.pop('x')
        return out


_WORKER = None


def _init_worker(trunk_run):
    global _WORKER
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    _WORKER = Extractor(trunk_run)


def _work(job):
    line, = job
    replay = json.loads(line)
    t0 = time.perf_counter()
    try:
        out = _WORKER.features(_WORKER.game(replay))
    except Exception as exc:  # noqa: BLE001 (a refused game is listed with its reason, never dropped silently)
        return {'seed': replay.get('seed'), 'error': f'{type(exc).__name__}: {exc}'}
    out['seconds'] = time.perf_counter() - t0
    out['rss'] = _rss()
    return out


def _rss():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def pressure_level() -> int:
    """macOS kern.memorystatus_vm_pressure_level (1 normal, 2 warn, 4 critical); 0 when unavailable."""
    try:
        return int(subprocess.run(['sysctl', '-n', 'kern.memorystatus_vm_pressure_level'], capture_output=True,
                                  text=True, check=True).stdout.strip())
    except (OSError, ValueError, subprocess.CalledProcessError):
        return 0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def source_revision():
    try:
        head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return {'head': head, 'dirty': bool(dirty)}
    except OSError:
        return {'head': None, 'dirty': None}


def wanted_games(root: Path, shard: str) -> dict:
    """{seed: lineup row} for the shard's games that seat at least one GoodSettler."""
    out = {}
    with gzip.open(root / f'{shard}.games.jsonl.gz', 'rt') as f:
        for line in f:
            g = json.loads(line)
            if 'gs' in g['seats'] and g.get('healthy', True) and not g.get('truncated'):
                out[g['seed']] = g
    return out


def write_shard(path: Path, results: list[dict], trunk_sha: str | None) -> dict:
    """``<shard>.npz`` (features + search-shard plan arrays + label arrays) and ``<shard>.jsonl.gz`` records."""
    from search_record import PLAN_ARRAYS
    feats, meta, plans, lines, labels = [], [], [], [], []
    for r in sorted(results, key=lambda r: r['seed']):
        p = r['payload']
        feats.append(p['feat'])
        meta.append(np.stack([p['game'], p['decision'], p['plan']], 1).astype(np.int64) if len(p['game'])
                    else np.zeros((0, 3), np.int64))
        plans.append({k: p[f'p_{k}'] for k in PLAN_ARRAYS})
        plans[-1]['weight'] = p['weight']
        for rec in r['records']:
            lines.append(json.dumps(rec, sort_keys=True, separators=(',', ':')))
            g = rec.get('gs') or {}
            labels.append((rec['game'], rec['decision'], g.get('gs_first_move', -1),
                           REASONS.index(g['gs_reason']) if g.get('gs_reason') else -1, g.get('gs_plan', -1),
                           KINDS.index(g['gs_kind']) if g.get('gs_kind') else -1))
    arrays = {'feat': np.concatenate(feats) if feats else np.zeros((0, 0), np.float16),
              'game': np.concatenate([m[:, 0] for m in meta]), 'decision': np.concatenate([m[:, 1] for m in meta]).astype(np.int32),
              'plan': np.concatenate([m[:, 2] for m in meta]).astype(np.int16),
              'weight': np.concatenate([q['weight'] for q in plans]).astype(np.float32)}
    for k in PLAN_ARRAYS:
        arrays[f'p_{k}'] = np.concatenate([q[k] for q in plans])
    lab = np.asarray(labels, np.int64).reshape(-1, 6)
    for i, k in enumerate(('l_game', 'l_decision', 'l_first_move', 'l_reason', 'l_plan', 'l_kind')):
        arrays[k] = lab[:, i]
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    path.with_suffix('.npz').write_bytes(buf.getvalue())
    with gzip.open(path.with_suffix('.jsonl.gz'), 'wt', compresslevel=6) as f:
        for line in lines:
            f.write(line + '\n')
    return {'npz_sha256': hashlib.sha256(buf.getvalue()).hexdigest(),
            'jsonl_sha256': sha256_file(path.with_suffix('.jsonl.gz')), 'rows': int(len(arrays['feat'])),
            'records': len(lines), 'trunk_sha256': trunk_sha}


def extract(args):
    root = Path(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    trunk_sha = None
    if args.trunk_run:
        rec = sorted(Path(args.trunk_run).glob('*-train.json'))
        trunk_sha = json.loads(rec[0].read_text()).get('model_sha256') if rec else None
    receipt_path = out / 'EXTRACT.json'
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {
        'kind': KIND, 'root': str(root), 'run_json_sha256': sha256_file(root / 'RUN.json'),
        'done_json_sha256': sha256_file(root / 'DONE.json'), 'stem': STEM, 'teacher': TEACHER,
        'trunk_run': args.trunk_run, 'trunk_sha256': trunk_sha, 'shards': {}}
    if receipt.get('trunk_sha256') != trunk_sha:
        raise ValueError('a different trunk than the receipt binds')
    ctx = multiprocessing.get_context('spawn')
    for shard in args.shards:
        if shard in receipt['shards']:
            print(f'{shard}: already extracted, skipping', flush=True)
            continue
        t0 = time.time()
        sidecar = json.loads((root / f'{shard}.json').read_text())
        sources = sidecar['source_sha256']
        want = wanted_games(root, shard)
        jobs, seen = [], 0
        with gzip.open(root / f'{shard}.replays.jsonl.gz', 'rt') as f:
            for line in f:
                seen += 1
                rep_seed = _seed_of(line)
                if rep_seed not in want:
                    continue
                if hashlib.sha256(line.rstrip('\n').encode()).hexdigest() != sources[str(rep_seed)]:
                    raise ValueError(f'{shard}: replay {rep_seed} differs from the sealed source_sha256')
                jobs.append((line,))
                if args.max_games and len(jobs) >= args.max_games:
                    break
        results, errors, counts = [], [], {}
        peak_rss = 0
        with ctx.Pool(args.workers, initializer=_init_worker, initargs=(args.trunk_run,),
                      maxtasksperchild=args.max_tasks) as pool:
            for i, r in enumerate(pool.imap_unordered(_work, jobs, chunksize=1)):
                if 'error' in r:
                    errors.append(r)
                else:
                    results.append(r)
                    peak_rss = max(peak_rss, r['rss'])
                    merge_counts(counts, r['counts'])
                if (i + 1) % 25 == 0:
                    lvl = pressure_level()
                    print(f'{shard}: {i + 1}/{len(jobs)} games, {counts.get("recorded", 0)} records, '
                          f'{time.time() - t0:.0f}s, pressure {lvl}', flush=True)
                    if lvl >= 3:
                        pool.terminate()
                        raise SystemExit(f'memory pressure {lvl} >= 3: stopped (no shard written)')
        if not results:
            raise SystemExit(f'{shard}: every game refused: {errors[:3]}')
        info = write_shard(out / shard, results, trunk_sha)
        info.update(games=len(results), refused=errors, counts=counts, seconds=round(time.time() - t0, 1),
                    worker_peak_rss=peak_rss, workers=args.workers, replays_scanned=seen,
                    source_revision=source_revision())
        receipt['shards'][shard] = info
        receipt_path.write_text(json.dumps(receipt, indent=1, sort_keys=True))
        print(f'{shard}: {json.dumps({k: v for k, v in info.items() if k != "refused"})} '
              f'refused={len(errors)}', flush=True)


def merge_counts(acc: dict, add: dict) -> dict:
    for k, v in add.items():
        if isinstance(v, dict):
            merge_counts(acc.setdefault(k, {}), v)
        elif isinstance(v, list):
            cur = acc.setdefault(k, [0] * len(v))
            for i, x in enumerate(v):
                cur[i] += x
        else:
            acc[k] = acc.get(k, 0) + v
    return acc


def _seed_of(line: str) -> int:
    return int(json.loads(line)['seed'])


# ------------------------------------------------------------------------------------------------ training data
def load_data(data: Path, shards, *, blend=0.0, temperature=0.03):
    """(menus over the full menu, features, per-decision info) for the labelled decisions of ``shards``."""
    from search_head import Menus, build_menus
    parts, feats, info = [], [], []
    for shard in shards:
        with np.load(data / f'{shard}.npz') as z:
            a = {k: z[k] for k in z.files}
        lab_key = (a['l_game'] << 16) | a['l_decision']
        ok = (a['l_reason'] == REASONS.index('searched')) | (a['l_reason'] == REASONS.index('menu_only'))
        keep_keys = lab_key[ok]
        fm_of = dict(zip(lab_key[ok].tolist(), a['l_first_move'][ok].tolist()))
        pkey = (a['p_game'] << 16) | a['p_decision'].astype(np.int64)
        psel = np.isin(pkey, keep_keys)
        rkey = (a['game'] << 16) | a['decision'].astype(np.int64)
        rsel = np.isin(rkey, keep_keys)
        sub = {k: a[k][psel] for k in a if k.startswith('p_')}
        for k in ('game', 'decision', 'plan', 'weight'):
            sub[k] = a[k][rsel]
        feat = a['feat'][rsel]
        gs_fm = np.asarray([fm_of[int(x)] for x in ((sub['p_game'] << 16) | sub['p_decision'].astype(np.int64))])
        hard = dict(sub)
        hard['p_raw'] = np.where(sub['p_first_move'] == gs_fm, np.inf, np.where(np.isnan(sub['p_raw']), 0.0,
                                                                                    sub['p_raw'])).astype(np.float32)
        m = build_menus(hard, 1.0)
        if blend:
            soft = build_menus(sub, temperature)
            if not (np.array_equal(soft.dkey, m.dkey) and np.array_equal(soft.plan_group, m.plan_group)):
                raise ValueError('hard and soft menus differ in structure')
            m.group_target = ((1 - blend) * m.group_target + blend * soft.group_target).astype(np.float32)
        # per kept decision: GS group (shard-local; offset below by the groups of the shards before it), kind, reason
        d_info = decision_info(m, sub, a)
        d_info['gs_group'] = d_info['gs_group'] + sum(len(q.group_target) for q, _ in parts)
        info.append(d_info)
        parts.append((m, len(feat)))
        feats.append(feat)
    menus = Menus.concat(parts)
    info = {k: np.concatenate([d[k] for d in info]) for k in info[0]}
    if not np.array_equal(menus.group_decision[info['gs_group']], np.arange(len(menus))):
        raise ValueError('a GS label points at another decision')
    return menus, np.concatenate(feats), info


def decision_info(m, sub, a):
    """Per kept decision: GS's group (global index in ``m``), GS kind, reason and full-plan match."""
    key = (a['l_game'] << 16) | a['l_decision']
    pos = {int(k): i for i, k in enumerate(key)}
    idx = np.asarray([pos[int(k)] for k in m.dkey], np.int64)
    gfm = group_first_moves(m, sub)
    want = a['l_first_move'][idx]
    gs_group = np.full(len(m), -1)
    hit = np.flatnonzero(gfm == want[m.group_decision])
    gs_group[m.group_decision[hit]] = hit
    if (gs_group < 0).any():
        raise ValueError('a labelled decision lost its GS group')
    return {'gs_group': gs_group, 'gs_kind': a['l_kind'][idx], 'gs_reason': a['l_reason'][idx],
            'gs_plan': a['l_plan'][idx], 'game': m.game}


def group_first_moves(m, arrays):
    """The menu index (``first_move``) of every group of ``m``, read through its rows' (game, decision, plan)."""
    pkey = (arrays['p_game'].astype(np.int64) << 32) | (arrays['p_decision'].astype(np.int64) << 16) \
        | arrays['p_plan'].astype(np.int64)
    order = np.argsort(pkey, kind='stable')
    j = m.row_x
    rkey = (arrays['game'][j].astype(np.int64) << 32) | (arrays['decision'][j].astype(np.int64) << 16) \
        | arrays['plan'][j].astype(np.int64)
    fm = arrays['p_first_move'][order[np.searchsorted(pkey[order], rkey)]]
    out = np.full(len(m.group_target), -1, np.int64)
    out[m.plan_group[m.row_plan]] = fm
    return out


# ------------------------------------------------------------------------------------------------ train / eval
def split_games(games, frac=0.1, seed=0):
    u = np.unique(games)
    rng = np.random.default_rng(seed)
    val = set(rng.choice(u, max(1, int(len(u) * frac)), replace=False).tolist())
    return np.asarray([g in val for g in games])


def train(args):
    import torch
    from search_head import group_logits, make_head, soft_ce
    torch.manual_seed(args.seed)
    menus, feats, info = load_data(Path(args.data), args.shards, blend=args.blend)
    d = feats.shape[1]
    is_val = split_games(menus.game, .1, args.seed)
    tr, va = menus.subset(np.flatnonzero(~is_val)), menus.subset(np.flatnonzero(is_val))
    head = make_head(torch, d)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(tr) / args.batch)
    total = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(.03 * total)))
                                              * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    rng = np.random.default_rng(args.seed)
    history, best = [], (math.inf, None)
    t0 = time.time()
    for epoch in range(args.epochs):
        order = rng.permutation(len(tr))
        head.train()
        tot = 0.0
        for s in range(steps_per_epoch):
            mb = tr.subset(order[s * args.batch:(s + 1) * args.batch])
            loss = soft_ce(torch, group_logits(torch, head, feats, mb, 'cpu'), mb, 'cpu')
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(mb)
        head.eval()
        with torch.no_grad():
            lg = group_logits(torch, head, feats, va, 'cpu')
            vce = float(soft_ce(torch, lg, va, 'cpu'))
        from search_head import top1
        t = top1(lg.numpy(), va)
        acc = float(np.mean(va.group_target[t] >= .5)) if args.blend < .5 else None
        history.append({'epoch': epoch, 'train_ce': tot / len(tr), 'val_ce': vce, 'val_top1_gs': acc,
                        'seconds': round(time.time() - t0, 1)})
        print(json.dumps(history[-1]), flush=True)
        if vce < best[0]:
            best = (vce, {k: v.clone() for k, v in head.state_dict().items()}, epoch)
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': best[1], 'd': d}, run / 'gs_head.pt')
    rec = {'kind': 'gs-imitation-head-v1', 'model_sha256': sha256_file(run / 'gs_head.pt'), 'chosen_epoch': best[2],
           'history': history, 'recipe': {'lr': args.lr, 'epochs': args.epochs, 'batch': args.batch,
                                          'seed': args.seed, 'blend': args.blend, 'blend_temperature': .03,
                                          'weight_decay': .01, 'schedule': 'cosine', 'warmup_fraction': .03,
                                          'validation': '10% of train games (seeded)'},
           'data': str(args.data), 'shards': args.shards,
           'decisions': {'train': len(tr), 'validation': len(va)}, 'trunk_run': args.trunk_run,
           'trunk_sha256': json.loads((Path(args.data) / 'EXTRACT.json').read_text())['trunk_sha256'],
           'source_revision': source_revision(), 'seconds': round(time.time() - t0, 1)}
    (run / 'gs_head-train.json').write_text(json.dumps(rec, indent=1))


def load_head(torch, path, d):
    from search_head import make_head
    saved = torch.load(path, map_location='cpu', weights_only=False)
    head = make_head(torch, d)
    head.load_state_dict(saved['state_dict'] if 'state_dict' in saved else saved['head_state'])
    head.eval()
    return head


def boot(diff, games, draws=2000, seed=17207):
    """Point and game-clustered percentile 95% interval of mean(diff)."""
    games = np.asarray(games)
    u, inv = np.unique(games, return_inverse=True)
    s = np.bincount(inv, diff, len(u))
    n = np.bincount(inv, minlength=len(u))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        w = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))
        out.append((w * s).sum() / max(1, (w * n).sum()))
    return {'point': float(diff.mean()), 'lower': float(np.percentile(out, 2.5)),
            'upper': float(np.percentile(out, 97.5)), 'decisions': int(len(diff)), 'games': int(len(u))}


def evaluate(args):
    import torch
    from search_head import group_logits, top1
    data = Path(args.data)
    menus, feats, info = load_data(data, args.test_shards)
    d = feats.shape[1]
    heads = {'gs_head': load_head(torch, Path(args.run) / 'gs_head.pt', d)}
    for spec in args.head or ():
        name, path = spec.split('=', 1)
        heads[name] = load_head(torch, path, d)
    out = {'kind': 'gs-imitation-eval-v1', 'run': args.run, 'test_shards': args.test_shards, 'gs': {}, 'ours': {}}
    searched = info['gs_reason'] == REASONS.index('searched')
    sub = menus.subset(np.flatnonzero(searched))
    gsg = info['gs_group'][searched]
    # gs_group is global within ``menus``; translate into ``sub`` numbering
    gsg = gsg - menus.group_start[np.flatnonzero(searched)] + sub.group_start
    kinds = info['gs_kind'][searched]
    games = sub.game
    hits = {}
    with torch.no_grad():
        for name, h in heads.items():
            lg = group_logits(torch, h, feats, sub, 'cpu', searched_only=True).numpy()
            hits[name] = (top1(lg, sub) == gsg).astype(float)
        lg_full = group_logits(torch, heads['gs_head'], feats, menus, 'cpu').numpy()
    hits['u158_prior'] = (sub.prior_group == gsg).astype(float)
    hits['search_choice'] = (sub.chosen_group == gsg).astype(float)
    out['gs']['decisions_searched'] = int(len(sub))
    out['gs']['top1'] = {k: float(v.mean()) for k, v in hits.items()}
    out['gs']['gs_head_minus_u158'] = boot(hits['gs_head'] - hits['u158_prior'], games)
    out['gs']['gs_head_minus_search'] = boot(hits['gs_head'] - hits['search_choice'], games)
    out['gs']['by_kind'] = {KINDS[k]: {n: float(v[kinds == k].mean()) for n, v in hits.items()} | {
        'n': int((kinds == k).sum())} for k in np.unique(kinds) if k >= 0}
    full_hit = top1(lg_full, menus) == info['gs_group']
    out['gs']['gs_head_full_menu_top1'] = {'all_labelled': float(full_hit.mean()), 'n': int(len(menus)),
                                           'menu_only': float(full_hit[~searched].mean()) if (~searched).any() else None}
    out['gs']['kind_table'] = kind_table(data, args.test_shards)
    if args.ours_root:
        out['ours'] = ours_eval(args, heads, torch)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def read_prefix(root: Path, stem: str, n_games: int):
    """The first ``n_games`` games of one sealed search shard (rows are written game by game, so their rows are a
    prefix of ``x``): streamed from the archive, never the whole float16 matrix. The file is verified against the
    root's DONE.json ``shard_files_sha256`` first."""
    import zipfile
    from search_head import PLAN_KEYS
    done = json.loads((root / 'DONE.json').read_text())
    path = root / 'search' / f'{stem}.npz'
    if sha256_file(path) != done['shard_files_sha256'][stem]['search.npz']:
        raise ValueError(f'{path} differs from the sealed sha256')
    sidecar = root / 'search' / f'{stem}.jsonl.gz'
    if sha256_file(sidecar) != done['shard_files_sha256'][stem]['search.jsonl.gz']:
        raise ValueError(f'{sidecar} differs from the sealed sha256')
    with np.load(path) as z:
        small = {k: z[k] for k in (*PLAN_KEYS, 'game', 'decision', 'plan', 'weight')}
    if (np.diff(small['game']) < 0).any():
        raise ValueError('search rows are not ordered by game')
    games = np.unique(small['p_game'])[:n_games]
    k = int(np.searchsorted(small['game'], games[-1], side='right'))
    with zipfile.ZipFile(path) as zf, zf.open('x.npy') as f:
        version = np.lib.format.read_magic(f)
        read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = read(f)
        if fortran or dtype != np.float16 or len(shape) != 2:
            raise ValueError('unexpected x layout')
        x = np.frombuffer(f.read(k * shape[1] * 2), np.float16).reshape(k, shape[1])
    keep_p = np.isin(small['p_game'], games)
    out = {key: small[key][keep_p] for key in PLAN_KEYS}
    for key in ('game', 'decision', 'plan', 'weight'):
        out[key] = small[key][:k]
    out['x'] = x
    want = set(int(g) for g in games)
    lines = []
    with gzip.open(root / 'search' / f'{stem}.jsonl.gz', 'rt') as f:
        for line in f:
            if int(json.loads(line)['game']) in want:
                lines.append(line.rstrip('\n'))
    return out, lines, games


def kind_table(data: Path, shards) -> dict:
    """GS's move type vs our search's chosen first-move type on the same GS decisions (all recorded reasons), and
    the label outcome counts per GS action type."""
    conf, reasons = {}, {}
    for shard in shards:
        with gzip.open(data / f'{shard}.jsonl.gz', 'rt') as f:
            for line in f:
                r = json.loads(line)
                g = r.get('gs')
                if not g:
                    continue
                t = g['gs_action']['type']
                reasons.setdefault(t, dict.fromkeys(REASONS, 0))[g['gs_reason']] += 1
                if g['gs_reason'] != 'searched':
                    continue
                ours = r['plans'][r['chosen']]['plan'] if r.get('chosen') is not None else []
                k = f"{g['gs_kind']}|{engine_kind(ours[0] if ours else None)}"
                conf[k] = conf.get(k, 0) + 1
    return {'gs_kind|search_kind': dict(sorted(conf.items(), key=lambda kv: -kv[1])),
            'reason_by_gs_action': reasons}


def ours_eval(args, heads, torch):
    """Our seat's recorded decisions (test split): expansion share of each scorer's top-1 and the flip table."""
    from search_head import Trunk, build_menus, group_logits, top1
    sub, lines, games = read_prefix(Path(args.ours_root), args.ours_shard, args.ours_games)
    sub['lines'] = lines
    trunk = Trunk(torch, args.trunk_run, 'cpu')
    used = np.flatnonzero(sub['plan'] >= 0)
    feats = np.zeros((len(sub['x']), trunk.d), np.float16)
    rows = trunk.rows({'x': sub['x'], 'game': sub['game'], 'decision': sub['decision'], 'lines': lines})
    feats[used] = trunk.features(rows, indices=used)
    del rows
    m = build_menus(sub, 1.0)
    kind_of = {}
    for ln in lines:
        r = json.loads(ln)
        for p in r.get('plans', []) + ((r.get('teacher') or {}).get('plans') or []):
            kind_of[(r['game'], r['decision'], p['first_move'])] = KINDS.index(
                engine_kind(p['plan'][0] if p['plan'] else None))
    gfm = group_first_moves(m, sub)
    gdec = m.dkey[m.group_decision]
    group_kind = np.asarray([kind_of.get((int(k >> 16), int(k & 0xFFFF), int(f)), -1) for k, f in zip(gdec, gfm)])
    out = {'decisions': int(len(m)), 'games': int(len(games))}
    tops = {'u158_prior': m.prior_group, 'search_choice': m.chosen_group}
    with torch.no_grad():
        for name, h in heads.items():
            tops[name] = top1(group_logits(torch, h, feats, m, 'cpu', searched_only=True).numpy(), m)
    exp = [KINDS.index(k) for k in EXPANSION]
    out['expansion_share'] = {n: float(np.isin(group_kind[t], exp).mean()) for n, t in tops.items()}
    out['top1_kind_share'] = {n: {KINDS[k]: float((group_kind[t] == k).mean()) for k in range(len(KINDS))}
                              for n, t in tops.items()}
    a, b = tops['gs_head'], tops['u158_prior']
    flips = {}
    for i in np.flatnonzero(a != b):
        key2 = f'{KINDS[group_kind[b[i]]]}->{KINDS[group_kind[a[i]]]}'
        flips[key2] = flips.get(key2, 0) + 1
    out['flips_u158_to_gs_head'] = dict(sorted(flips.items(), key=lambda kv: -kv[1]))
    out['flip_rate'] = float((a != b).mean())
    ka, kb = np.isin(group_kind[a], exp).astype(float), np.isin(group_kind[b], exp).astype(float)
    out['gs_head_ranks_expansion_higher'] = boot(ka - kb, m.game)
    out['agree_with_search'] = {n: float((t == m.chosen_group).mean()) for n, t in tops.items()}
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('extract')
    e.add_argument('--root', required=True)
    e.add_argument('--shards', nargs='+', required=True)
    e.add_argument('--trunk-run', default=None)
    e.add_argument('--out', required=True)
    e.add_argument('--workers', type=int, default=4)
    e.add_argument('--max-games', type=int, default=None)
    e.add_argument('--max-tasks', type=int, default=200)
    t = sub.add_parser('train')
    t.add_argument('--data', required=True)
    t.add_argument('--shards', nargs='+', required=True)
    t.add_argument('--trunk-run', default=None)
    t.add_argument('--run', required=True)
    t.add_argument('--blend', type=float, default=0.0)
    t.add_argument('--epochs', type=int, default=6)
    t.add_argument('--lr', type=float, default=1e-3)
    t.add_argument('--batch', type=int, default=1024)
    t.add_argument('--seed', type=int, default=0)
    v = sub.add_parser('eval')
    v.add_argument('--data', required=True)
    v.add_argument('--test-shards', nargs='+', required=True)
    v.add_argument('--run', required=True)
    v.add_argument('--head', action='append', help='NAME=PT reference head (search_head checkpoint)')
    v.add_argument('--trunk-run', default=None)
    v.add_argument('--ours-root', default=None)
    v.add_argument('--ours-shard', default='test-0000')
    v.add_argument('--ours-games', type=int, default=300)
    v.add_argument('--out', required=True)
    args = p.parse_args(argv)
    {'extract': extract, 'train': train, 'eval': evaluate}[args.cmd](args)


if __name__ == '__main__':
    main()
