"""F1: judge a value net by the search decisions it would make, not by its AUC.

    value_decision_gate.py --a STEM_A --b STEM_B --root ROOT [--root ROOT ...] [--split test] [--shards S,S]
        [--max-shards N] [--workers N] [--games-per-task 100] [--dtype float32] --out OUT.json

``STEM_A`` / ``STEM_B``: exported encoder-v3 value nets (``<stem>.npz`` + ``<stem>.meta.json``, ``tiles_v3.py
export``), loaded by the seat's own loader (``tiles_value_v3.load_tiles_value_net_v3``, sha256- and parity-checked;
default ``float32``, the arena dtype the R19 seat serves). A is the reference (normally the net that recorded the
search, t16v3), B the candidate.

Data: the sealed search recordings of a ``claude/gen500k-search-rec`` root (``search/<split>-NNNN.npz`` +
``.jsonl.gz``, verified against ``DONE.json`` by ``search_head.read_search_shard``), held-out ``test`` split by
default. Every contested ranked plan pick of the recorded (R19) seat is rescored:

1. every candidate plan's afterstate rows (the planner's v2 rows, float16 as recorded) are rebuilt as v3 rows with
   the decision's recorded ``v3_context`` (``encoding_v3.extend``) and scored by each net, one batch per decision
   (the seat scores one batch per scoring call, and a fixed batch makes the result independent of the worker count);
2. a plan's value is ``search_record.plan_value`` (the recorder's bit-for-bit copy of the planner's arithmetic: a
   single row's logit, else the log-odds of won_weight + sum(weight x sigmoid(logit)); steals always the mixture);
3. the served score adds the recorded road-race term and subtracts the recorded u158 penalty when the picker applied
   the prior (``prior_source == search``), as ``joint_rank.adjust`` did. Both terms do not depend on the value net;
4. the pick is the first maximum (the planner's ``_argmax``). Its first move is compared across nets and with the
   served R19 pick (``chosen``).

Scope: the road-race term and the u158 penalty are the recorded ones, fixed per plan. Where a lazy picker skipped
the prior (``prior_source`` ``recorder`` or null) the candidate is scored without it too, although with its own
scores it might have needed the prior; the report counts decisions per prior source
(``prior_source_counts``), and claims hold for the fixed recorded adjustments only.

Provenance: the clean producer revision (HEAD of a tree without tracked changes) is captured before any work, every
worker task re-checks it, and it is checked again before the report is written; drift refuses the run.

Not rescored: the expansion override (``openhex_tuned._expansion``) and uncontested decisions are not recorded; teacher
plans are ignored (searched plans only). Rows are the recorded float16 rows, so A = the recording net reproduces the
recorded raw scores to ~1e-3, not bit for bit (reported as ``reproduction``).

Report (``OUT.json``, byte-deterministic for any ``--workers``; run facts in ``OUT.run.json``): first-move flip rate
overall and by A's pick type, turn bin, lineup and phase; the flip direction (A type -> B type); pick-type shares
of A and B and their difference overall and by turn bin; within-decision spread (SD of the served score over plans)
and top1-top2 margin over first-move groups; agreement of each net's pick with the served pick; flip rate and
served agreement split into ordinary and override decisions (``override``: the served first move differs from the
first move of the plan with the highest recorded u158 ``log_prior``, i.e. the search overruled the prior; ``unknown``
when no plan carries a prior; descriptive, it conditions on the served outcome). CIs: 95%
game-clustered percentile bootstrap (``--boot`` draws, ``--boot-seed``).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import io
import json
import math
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]



SCHEMA = 'catan-value-decision-gate-v1'
TYPES = ('end_turn', 'build_road', 'build_settlement', 'build_city', 'buy_development', 'play_development',
         'bank_trade', 'move_robber', 'steal', 'discard', 'offer_trade', 'other')
TURN_BINS = ((0, 10, 'T<10'), (10, 25, 'T10-24'), (25, 40, 'T25-39'), (40, 60, 'T40-59'), (60, 10 ** 6, 'T60+'))
PHASES = ('actions', 'other')
NEAR_TIE = 0.05
PRIOR_SOURCES = ('search', 'recorder', None)
STREAM_ROWS = 65_536


# ------------------------------------------------------------------------------------------------ scoring
def type_code(plan):
    t = plan[0]['type'] if plan else 'end_turn'
    return TYPES.index(t) if t in TYPES else TYPES.index('other')


def _num(v):
    return float(v)   # the recorder writes non-finite scores as the strings "inf" / "-inf"


def plan_specs(record, row_plan, row_weight):
    """Per searched plan: the (weight, won, row index) spec ``plan_value`` reads (None: an immediate win), plus
    whether it is a steal (scored as a mixture). ``row_plan`` / ``row_weight``: the decision's rows in order."""
    specs = []
    for i, plan in enumerate(record['plans']):
        raw = _num(plan['raw'])
        if math.isinf(raw) and raw > 0:
            specs.append((None, False))
            continue
        spec = [(float(row_weight[k]), False, int(k)) for k in np.flatnonzero(row_plan == i)]
        if not spec:
            raise ValueError(f'game {record["game"]} decision {record["decision"]}: plan {i} has no rows')
        won = float(plan.get('won_weight') or 0.0)
        if won > 0:
            spec.append((won, True, None))
        steal = bool(plan['plan']) and plan['plan'][-1]['type'] == 'steal'
        specs.append((spec, steal))
    return specs


def served_scores(record, specs, logits):
    """(raw, served) per plan under one net's row logits (``search_record.plan_value`` + recorded adjustments)."""
    from scripts.search_record import plan_value
    use_prior = record.get('prior_source') == 'search'
    raw, final = [], []
    for plan, (spec, steal) in zip(record['plans'], specs):
        r = plan_value(spec, logits, mixture=steal)
        f = r
        if math.isfinite(r):
            f = r + _num(plan['road_bias'])
            if use_prior and plan.get('penalty') is not None:
                f -= _num(plan['penalty'])
        raw.append(r)
        final.append(f)
    return np.asarray(raw, np.float64), np.asarray(final, np.float64)


def argmax_first(values):
    """The planner's ``_argmax``: the first strict maximum above -inf (None when none)."""
    best, pick = -math.inf, None
    for i, v in enumerate(values):
        if v > best:
            best, pick = v, i
    return pick


def group_margin(values, first_moves):
    """Top1 - top2 over first-move groups (a group's value: its best plan); NaN with one finite group."""
    g = {}
    for v, fm in zip(values, first_moves):
        if math.isfinite(v):
            g[fm] = max(g.get(fm, -math.inf), v)
    top = sorted(g.values(), reverse=True)
    return top[0] - top[1] if len(top) > 1 else math.nan


def spread(values):
    v = values[np.isfinite(values)]
    return float(v.std()) if len(v) > 1 else math.nan


FIELDS = ('game', 'decision', 'turn', 'seat', 'lineup', 'phase', 'plans', 'pick_a', 'pick_b', 'chosen', 'fm_a',
          'fm_b', 'fm_served', 'type_a', 'type_b', 'type_served', 'margin_a', 'margin_b', 'sd_a', 'sd_b',
          'repro_a', 'rec_ok', 'prior', 'override')
OVERRIDE = ('ordinary', 'override', 'unknown')


def override_code(record):
    """0 ordinary (served first move == the prior's top first move), 1 override (the search overruled the prior),
    2 unknown (no recorded prior or no served pick). The prior's top plan is the first maximum of ``log_prior``."""
    chosen = record.get('chosen')
    lp = [-math.inf if p.get('log_prior') is None else _num(p['log_prior']) for p in record['plans']]
    top = argmax_first(lp)
    if chosen is None or top is None:
        return 2
    fms = record['first_moves']
    return int(int(fms[top]) != int(fms[chosen]))


def decision_row(record, row_plan, row_weight, logits_a, logits_b, lineup):
    """One decision's comparison (a tuple in ``FIELDS`` order)."""
    specs = plan_specs(record, row_plan, row_weight)
    raw_a, fin_a = served_scores(record, specs, logits_a)
    _, fin_b = served_scores(record, specs, logits_b)
    pa, pb = argmax_first(fin_a), argmax_first(fin_b)
    plans, fms = record['plans'], record['first_moves']
    chosen = record['chosen']
    rec_raw = np.asarray([_num(p['raw']) for p in plans])
    ok = np.isfinite(rec_raw) & np.isfinite(raw_a)
    repro = float(np.max(np.abs(rec_raw[ok] - raw_a[ok]))) if ok.any() else 0.0
    # The record's own arithmetic: final == raw + road_bias - penalty, and the served pick (the penalty only when the
    # picker applied the prior) is the recorded chosen plan.
    pen = np.asarray([0.0 if p.get('penalty') is None else _num(p['penalty']) for p in plans])
    biased = np.asarray([_num(p['raw']) + _num(p['road_bias']) if math.isfinite(_num(p['raw'])) else _num(p['raw'])
                         for p in plans])
    rec_fin = np.asarray([_num(p['final']) for p in plans])
    fin_ok = np.isfinite(rec_fin)
    served_rec = biased - (pen if record.get('prior_source') == 'search' else 0.0)
    rec_ok = int(bool(np.all(np.abs(rec_fin[fin_ok] - (biased - pen)[fin_ok]) < 1e-5))
                 and argmax_first(served_rec) == chosen)
    tb = lambda i: -1 if i is None else type_code(plans[i]['plan'])  # noqa: E731
    fm = lambda i: -1 if i is None else int(fms[i])  # noqa: E731
    return (record['game'], record['decision'], record['turn'], record['seat'], lineup,
            PHASES.index(record['phase']) if record['phase'] in PHASES else 1, len(plans),
            -1 if pa is None else pa, -1 if pb is None else pb, -1 if chosen is None else chosen,
            fm(pa), fm(pb), fm(chosen), tb(pa), tb(pb), tb(chosen),
            group_margin(fin_a, fms), group_margin(fin_b, fms), spread(fin_a), spread(fin_b), repro, rec_ok,
            PRIOR_SOURCES.index(record.get('prior_source')) if record.get('prior_source') in PRIOR_SOURCES else 2,
            override_code(record))


# ------------------------------------------------------------------------------------------------ reading
def stream_x(raw, keep, width_check=1324):
    """Rows ``keep`` (sorted indices) of the ``x`` member of a search npz's verified bytes, streamed in chunks (a
    whole shard's x is several GB; one task holds only its games' rows)."""
    out = None
    with zipfile.ZipFile(io.BytesIO(raw)) as zf, zf.open('x.npy') as f:
        version = np.lib.format.read_magic(f)
        read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = read(f)
        if fortran or dtype != np.float16 or len(shape) != 2 or shape[1] != width_check:
            raise ValueError(f'search x is {dtype} {shape} (want C-order float16 [n, {width_check}])')
        n, w = shape
        out = np.empty((len(keep), w), np.float16)
        at, lo = 0, 0
        while lo < n and at < len(keep):
            k = min(STREAM_ROWS, n - lo)
            block = np.frombuffer(f.read(k * w * 2), np.float16).reshape(k, w)
            hi = np.searchsorted(keep, lo + k)
            out[at:hi] = block[keep[at:hi] - lo]
            at, lo = hi, lo + k
    if not np.isfinite(out).all():
        raise ValueError('search x rows must be finite')
    return out


_W = {}


def _nets(a, b, dtype):
    key = (a, b, dtype)
    if _W.get('key') != key:
        from scripts.tiles_value_v3 import load_tiles_value_net_v3
        _W.clear()
        _W.update(key=key, a=load_tiles_value_net_v3(a, dtype=dtype),
                  b=load_tiles_value_net_v3(b, dtype=dtype) if b != a else None)
    return _W['a'], _W['b'] or _W['a']


def _shard(root_path, key, split):
    from scripts import search_head as sh
    ck = (root_path, tuple(key), split)
    if _W.get('shard_key') != ck:
        _W.pop('shard', None)
        root = sh.SearchRoot(Path(root_path))
        arrays = sh.read_search_shard(root, tuple(key), split, with_x=False, with_lines=True)
        i, stem = key
        d = root.dirs[i]
        raw = (d / 'search' / f'{stem}.npz').read_bytes()
        if hashlib.sha256(raw).hexdigest() != root.done[i]['shard_files_sha256'][stem]['search.npz']:
            raise ValueError(f'{d.name}/search/{stem}.npz differs from the sealed sha256')
        games_raw = (d / f'{stem}.games.jsonl.gz').read_bytes()
        sealed = (root.done[i]['shard_files_sha256'][stem] or {}).get('games.jsonl.gz')
        if sealed is not None and hashlib.sha256(games_raw).hexdigest() != sealed:
            raise ValueError(f'{d.name}/{stem}.games.jsonl.gz differs from the sealed sha256')
        lineups = list(root.done[i]['config'].get('lineups') or {})
        lineup = {}
        for line in gzip.decompress(games_raw).splitlines():
            g = json.loads(line)
            lineup[int(g['seed'])] = lineups.index(g['lineup']) if g.get('lineup') in lineups else 255
        _W.update(shard_key=ck, shard=(arrays, raw, lineup, lineups))
    return _W['shard']


def run_task(task):
    """One (root, shard, game block): the comparison rows of its contested plan decisions, in record order."""
    from scripts.encoding_v3 import Context, extend
    from scripts.search_head import _tuples
    root_path, key, split, lo, hi, a, b, dtype, rev = task
    check_revision(rev)
    net_a, net_b = _nets(a, b, dtype)
    arrays, raw, lineup, _ = _shard(root_path, key, split)
    games, plan = arrays['game'], arrays['plan']
    sel = np.flatnonzero((games >= lo) & (games < hi) & (plan >= 0))
    x = stream_x(raw, sel)
    g, dec, pl, wt = games[sel], arrays['decision'][sel], plan[sel], arrays['weight'][sel]
    k = (g.astype(np.int64) << 20) | dec.astype(np.int64)
    order = np.argsort(k, kind='stable')
    ks = k[order]
    out = []
    for line in arrays['lines']:
        rec = json.loads(line)
        if rec.get('kind') != 'plan' or not rec.get('contested') or not (lo <= rec['game'] < hi):
            continue
        key_d = (rec['game'] << 20) | rec['decision']
        a0, a1 = np.searchsorted(ks, key_d), np.searchsorted(ks, key_d, 'right')
        idx = order[a0:a1]
        if not len(idx):
            if all(_num(p['raw']) == math.inf for p in rec['plans']):
                continue
            raise ValueError(f'game {rec["game"]} decision {rec["decision"]}: contested without rows')
        ctx = Context(**{f: _tuples(v) for f, v in rec['v3_context'].items()})
        v3 = extend(x[idx], ctx)
        la = np.asarray(net_a.logits(v3), np.float64)
        lb = la if net_b is net_a else np.asarray(net_b.logits(v3), np.float64)
        out.append(decision_row(rec, pl[idx], wt[idx], la, lb, lineup.get(rec['game'], 255)))
    return np.asarray(out, np.float64).reshape(-1, len(FIELDS))


def tasks_of(roots, split, shards, max_shards, games_per_task, a, b, dtype, rev=None):
    """Tasks for the selected shards. Refuses a repeated root, an explicit stem that no root holds, and any two
    selected shards whose game ranges overlap (a repeated or overlapping selection would overweight games; a missing
    stem would silently shrink the study). Equal stems in distinct roots with disjoint seed blocks are fine."""
    from scripts import search_head as sh
    resolved = [str(Path(p).resolve()) for p in roots]
    if len(set(resolved)) != len(resolved):
        raise ValueError(f'duplicate root in {roots}')
    out, names, spans, found = [], [], [], set()
    for path in resolved:
        root = sh.SearchRoot(Path(path))
        keys = root.shards(split)
        if shards:
            keys = [k for k in keys if k[1] in shards]
            found |= {k[1] for k in keys}
        if max_shards:
            keys = keys[:max_shards]
        for key in keys:
            lo, hi = root.seeds(key, split)
            names.append(f'{Path(path).name}/{key[1]}')
            spans.append((lo, hi, names[-1]))
            for g0 in range(lo, hi + 1, games_per_task):
                out.append((path, key, split, g0, min(hi + 1, g0 + games_per_task), a, b, dtype, rev))
    missing = sorted(set(shards or ()) - found)
    if missing:
        raise ValueError(f'explicit stems held by no root: {missing}')
    spans.sort()
    for (lo0, hi0, n0), (lo1, hi1, n1) in zip(spans, spans[1:]):
        if lo1 <= hi0:
            raise ValueError(f'overlapping game ranges: {n0} [{lo0}, {hi0}] and {n1} [{lo1}, {hi1}]')
    return out, names


def lineup_names(roots):
    from scripts import search_head as sh
    names = None
    for path in roots:
        got = list(sh.SearchRoot(Path(path)).done[0]['config'].get('lineups') or {})
        if names is not None and got != names:
            raise ValueError('roots declare different lineups')
        names = got
    return names or []


# ------------------------------------------------------------------------------------------------ summary
class Boot:
    """Game-clustered percentile bootstrap of a ratio of sums (deterministic: fixed draws, seeded)."""

    def __init__(self, game, draws, seed):
        self.u, self.inv = np.unique(game, return_inverse=True)
        rng = np.random.default_rng(seed)
        self.w = np.stack([np.bincount(rng.integers(0, len(self.u), len(self.u)), minlength=len(self.u))
                           for _ in range(draws)]).astype(np.float64) if draws else None

    def mean(self, x, mask=None):
        x = np.asarray(x, np.float64)
        m = np.isfinite(x) if mask is None else (mask & np.isfinite(x))
        if not m.any():
            return {'n': 0}
        s = np.bincount(self.inv[m], x[m], minlength=len(self.u))
        c = np.bincount(self.inv[m], minlength=len(self.u)).astype(np.float64)
        point = float(s.sum() / c.sum())
        out = {'n': int(m.sum()), 'mean': round(point, 6)}
        if self.w is not None:
            num, den = self.w @ s, self.w @ c
            ok = den > 0
            q = np.percentile(num[ok] / den[ok], [2.5, 97.5])
            out['ci95'] = [round(float(q[0]), 6), round(float(q[1]), 6)]
        return out


def turn_bin(t):
    for lo, hi, name in TURN_BINS:
        if lo <= t < hi:
            return name
    return 'other'


def summarize(table, lineups, draws=1000, seed=31):
    """The report from the stacked ``FIELDS`` rows (pure: same table, same dict)."""
    t = {f: table[:, i] for i, f in enumerate(FIELDS)}
    n = len(table)
    if not n:
        return {'decisions': 0}
    boot = Boot(t['game'], draws, seed)
    flip = (t['fm_a'] != t['fm_b']).astype(np.float64)
    flip_plan = (t['pick_a'] != t['pick_b']).astype(np.float64)
    bins = np.asarray([turn_bin(v) for v in t['turn']])
    lu = np.asarray([lineups[int(v)] if 0 <= v < len(lineups) else 'unknown' for v in t['lineup']])
    ta, tb, ts = (t[k].astype(int) for k in ('type_a', 'type_b', 'type_served'))
    tname = lambda c: TYPES[c] if c >= 0 else 'none'  # noqa: E731

    def by(labels, order=None):
        keys = order or sorted(set(labels), key=lambda k: -int((labels == k).sum()))
        return {str(k): boot.mean(flip, labels == k) for k in keys if (labels == k).any()}

    trans = {}
    for x, y in zip(ta[flip > 0], tb[flip > 0]):
        trans[f'{tname(x)} -> {tname(y)}'] = trans.get(f'{tname(x)} -> {tname(y)}', 0) + 1
    nflip = int(flip.sum())
    direction = [{'transition': k, 'count': v, 'share_of_flips': round(v / max(1, nflip), 6)}
                 for k, v in sorted(trans.items(), key=lambda kv: (-kv[1], kv[0]))]
    present = sorted(set(ta) | set(tb), key=lambda c: (-(ta == c).sum(), c))

    def shares(mask=None):
        m = np.ones(n, bool) if mask is None else mask
        out = {}
        for c in present:
            if c < 0:
                continue
            out[tname(c)] = {'a': round(float((ta[m] == c).mean()), 6), 'b': round(float((tb[m] == c).mean()), 6),
                             'b_minus_a': boot.mean((tb == c).astype(float) - (ta == c).astype(float), m)}
        return out

    def paired(ka, kb):
        a, b = t[ka], t[kb]
        ok = np.isfinite(a) & np.isfinite(b)
        return {'a_mean': round(float(a[ok].mean()), 6), 'b_mean': round(float(b[ok].mean()), 6),
                'a_median': round(float(np.median(a[ok])), 6), 'b_median': round(float(np.median(b[ok])), 6),
                'b_minus_a': boot.mean(b - a, ok)}
    ok_m = np.isfinite(t['margin_a']) & np.isfinite(t['margin_b'])
    ov = np.asarray([OVERRIDE[int(v)] for v in t['override']])

    def agreement(mask):
        a = (t['fm_a'] == t['fm_served']).astype(float)
        b = (t['fm_b'] == t['fm_served']).astype(float)
        return {'a': boot.mean(a, mask), 'b': boot.mean(b, mask), 'b_minus_a': boot.mean(b - a, mask)}
    return {
        'decisions': n, 'games': int(len(np.unique(t['game']))),
        'record_check': {'decisions_consistent': int(t['rec_ok'].sum()),
                         'share': round(float(t['rec_ok'].mean()), 6),
                         'note': 'recorded final == raw + road_bias - penalty and its first argmax == chosen'},
        'reproduction': {'note': 'A raw vs recorded raw (meaningful when A recorded the search)',
                         'median_max_abs': round(float(np.median(t['repro_a'])), 6),
                         'p99_max_abs': round(float(np.percentile(t['repro_a'], 99)), 6),
                         'max_abs': round(float(t['repro_a'].max()), 6)},
        'prior_source_counts': {str(ps): int((t['prior'] == i).sum()) for i, ps in enumerate(PRIOR_SOURCES)},
        'flip_rate': boot.mean(flip), 'plan_flip_rate': boot.mean(flip_plan),
        'flip_rate_by_a_pick_type': by(np.asarray([tname(c) for c in ta])),
        'flip_rate_by_turn': by(bins, [b[2] for b in TURN_BINS]),
        'flip_rate_by_lineup': by(lu),
        'flip_rate_by_phase': by(np.asarray([PHASES[int(p)] for p in t['phase']])),
        'override_counts': {k: int((ov == k).sum()) for k in OVERRIDE},
        'flip_rate_by_override': by(ov, list(OVERRIDE)),
        'served_agreement_by_override': {k: agreement(ov == k) for k in OVERRIDE if (ov == k).any()},
        'flip_direction': direction[:24],
        'pick_type_shares': shares(),
        'pick_type_shares_by_turn': {b[2]: shares(bins == b[2]) for b in TURN_BINS if (bins == b[2]).any()},
        'served_agreement': {'a': boot.mean((t['fm_a'] == t['fm_served']).astype(float)),
                             'b': boot.mean((t['fm_b'] == t['fm_served']).astype(float)),
                             'b_minus_a': boot.mean((t['fm_b'] == t['fm_served']).astype(float)
                                                    - (t['fm_a'] == t['fm_served']).astype(float))},
        'served_pick_type_shares': {tname(c): round(float((ts == c).mean()), 6) for c in sorted(set(ts))},
        'margin_top1_top2': paired('margin_a', 'margin_b'),
        'spread_sd': paired('sd_a', 'sd_b'),
        'near_tie_share': {'threshold': NEAR_TIE,
                           'a': round(float((t['margin_a'][ok_m] < NEAR_TIE).mean()), 6),
                           'b': round(float((t['margin_b'][ok_m] < NEAR_TIE).mean()), 6)},
    }


# ------------------------------------------------------------------------------------------------ main
def revision():
    """The producer revision: HEAD of a clean tracked tree (untracked files allowed); refuses a dirty tree."""
    git = lambda *a: subprocess.run(['git', '-C', str(ROOT), *a], capture_output=True, text=True,  # noqa: E731
                                    check=True).stdout.strip()
    try:
        head, dirty = git('rev-parse', 'HEAD'), git('status', '--porcelain', '--untracked-files=no')
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError(f'no git revision for the producer ({exc})') from None
    if dirty:
        raise ValueError(f'producer tree has uncommitted tracked changes:\n{dirty}')
    return head


def check_revision(rev):
    """Fail closed when the producer moved since ``rev`` was captured (parent before work and before publishing,
    every worker task)."""
    if rev is not None and revision() != rev:
        raise ValueError(f'producer revision drifted from {rev} during the run (result refused)')


def net_record(stem):
    meta = json.loads(Path(f'{stem}.meta.json').read_text())
    return {'stem': Path(stem).name, 'npz_sha256': meta.get('npz_sha256'), 'pt_sha256': meta.get('pt_sha256'),
            'value_arm': meta.get('value_arm')}


def kernel_record(stem, dtype):
    """Which forward scored the rows (NumPy or the native accel; set by the environment, e.g. CATAN_TILES_ACCEL):
    compare reports only across runs with the same kernel."""
    from scripts.tiles_value_v3 import load_tiles_value_net_v3
    net = load_tiles_value_net_v3(stem, dtype=dtype)
    native = getattr(net, '_native_engine', None) is not None
    return {'dtype': net.dtype_name, 'native': native,
            'env': {k: os.environ.get(k) for k in ('CATAN_TILES_ACCEL', 'VECLIB_MAXIMUM_THREADS') if k in os.environ}}


def compare(args):
    roots = [str(Path(r).resolve()) for r in args.root]
    a, b = str(Path(args.a).resolve()), str(Path(args.b).resolve())
    shards = set(args.shards.split(',')) if args.shards else None
    rev = revision()   # captured before any work; every task and the publish step re-check it
    tasks, names = tasks_of(roots, args.split, shards, args.max_shards, args.games_per_task, a, b, args.dtype, rev)
    if not tasks:
        raise ValueError('no shards selected')
    os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    started = time.monotonic()
    if args.workers <= 1:
        parts = [run_task(tk) for tk in tasks]
    else:
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            parts = list(pool.map(run_task, tasks, chunksize=1))
    table = np.concatenate(parts) if parts else np.zeros((0, len(FIELDS)))
    report = {'schema': SCHEMA, 'source_revision': rev, 'a': net_record(a), 'b': net_record(b), 'dtype': args.dtype, 'split': args.split,
              'kernel': kernel_record(a, args.dtype),
              'shards': names,
              'bootstrap': {'draws': args.boot, 'seed': args.boot_seed, 'cluster': 'game'},
              'summary': summarize(table, lineup_names(roots), args.boot, args.boot_seed)}
    return report, table, time.monotonic() - started


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--a', required=True, help='reference net stem (exported v3: STEM.npz + STEM.meta.json)')
    p.add_argument('--b', required=True, help='candidate net stem')
    p.add_argument('--root', action='append', required=True, help='sealed search-recording root (repeatable)')
    p.add_argument('--split', default='test')
    p.add_argument('--shards', default=None, help='comma-separated stems (e.g. test-0000,test-0001)')
    p.add_argument('--max-shards', type=int, default=None, help='first N shards per root')
    p.add_argument('--workers', type=int, default=os.cpu_count())
    p.add_argument('--games-per-task', type=int, default=100)
    p.add_argument('--dtype', default='float32', choices=('float32', 'float64'))
    p.add_argument('--boot', type=int, default=1000)
    p.add_argument('--boot-seed', type=int, default=31)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f'{args.out} exists (results are never overwritten)')
    report, table, elapsed = compare(args)
    check_revision(report['source_revision'])   # before publishing
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=1, sort_keys=True) + '\n'
    args.out.write_text(text)
    run = {'report_sha256': hashlib.sha256(text.encode()).hexdigest(), 'elapsed_s': round(elapsed, 1),
           'workers': args.workers, 'games_per_task': args.games_per_task, 'argv': sys.argv if argv is None else argv, 'host': os.uname().nodename}
    Path(str(args.out)[:-5] + '.run.json' if str(args.out).endswith('.json') else f'{args.out}.run.json').write_text(
        json.dumps(run, indent=1, sort_keys=True) + '\n')
    s = report['summary']
    print(json.dumps({'decisions': s.get('decisions'), 'flip_rate': s.get('flip_rate'),
                      'served_agreement': s.get('served_agreement'), 'elapsed_s': run['elapsed_s'],
                      'report_sha256': run['report_sha256']}, indent=1))
    return report


if __name__ == '__main__':
    main()
