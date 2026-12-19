"""Plan-ranking head on a frozen value trunk, trained shard-wise on the producer's search recordings; and its gate.

The learning loop's ``train_head`` / ``gate_head`` stages (docs/LEARNING_LOOP.md, #532). Interface:

    search_head.py --config HEAD.json --arm ARM --runs RUNS --search-records ROOT [ROOT ...] --trunk-run RUN \\
        --out OUTDIR [--device mps] [--temperature T] [--feature-cache DIR | --feature-cache none]
    search_head.py --config HEAD.json --arm ARM --gate --run OUTDIR --out GATE.json

Data (``claude/gen500k-search-rec`` writer, read through ``read_search_shard`` only, so a format change is one
function): each sealed root (or per-host slice; ``row_stream.root_slices``) holds ``search/<split>-NNNN.npz``
(afterstate rows ``x`` float16 with ``game, decision, plan, weight``; plan -1 is the decision's root row, unused
here) and per-plan arrays ``p_game, p_decision, p_plan, p_first_move, p_raw, p_log_prior, p_chosen, p_teacher``,
plus ``search/<split>-NNNN.jsonl.gz`` (one record per decision; read only for encoder-v3 contexts). Both files are
verified against the slice's ``DONE.json`` ``shard_files_sha256`` before use; malformed shards refuse.

Roots: a head declaration may name ``search_roots`` ({name: {shards, declaration, host, pin}}, the loop's two
independently pinned host roots of one generation); ``--search-records`` must then be exactly those directories and
each is bound by ``row_stream.bind_roots`` (host identity and exact host split, pinned DONE.json, aliases, digests,
disjoint seed blocks). Shard keys are per root, so both hosts' ``train-0000`` coexist. Validation holds out the last
``validation_games`` games of each root's own train block.

Targets per decision (``build_menus``), over the plans that carry afterstate rows, grouped by first move:

1. ``teacher``: the decision has teacher plans (``p_teacher``, the off-path wider set): softmax(raw / T) over the
   searched and teacher plans together (the teacher is preferred where present);
2. ``search``: softmax(raw / T) over the searched plans (raw: the value logit, never the u158-penalized ``final``);
3. ``chosen``: one-hot on the served plan when raw scores are missing.
A +inf raw (immediate win) puts uniform mass on the winning plans. A first move's target is the summed mass of its
plans; its logit is the logsumexp of its plans' scores (a plan's score: the weighted mean head output over its rows,
as #445). Loss: soft cross-entropy. Decisions with fewer than two first moves, or a target plan with no rows, are
dropped and counted per reason.

Memory: one group of ``--shards-per-group`` shards' menus and trunk features (float16, d per row) plus the
validation decisions' features. Features are computed by the frozen trunk on the fly (eval, identity orientation)
and cached per shard under ``--feature-cache`` (default ``OUTDIR/features``) for later epochs.
Before extraction or optimization, check free space on the cache volume against the scanned
row count plus header and allocation overhead. This is a snapshot, not a disk reservation.

Opt in with --feature-workers N and a fresh cache. N spawned processes share the selected device,
each with a frozen trunk and one math thread. Budget for several GiB per worker plus device allocations.
Workers precompute used rows only, then exit before optimization. The parent verifies cache hashes and
trains in the original group order. The receipt records wall time separately from worker timings.
Interrupted compact caches are never reused.

For v2 recordings with v3 decision contexts and a frozen v3 trunk, add --native-search-build DIR
to expand only used rows with the full-context C++ reader. This bounds the expanded input to one
8192-row batch per worker. No identical-input reuse or change to Torch batch shapes.

Gate (fixed before any result; ``head.template.json``): ``value_identity`` (the trunk checkpoint's sha256 is
unchanged and probe logits equal the training-time probe bit for bit) and ``search_agreement`` (top-1 first move
of the head vs the search's choice on test-split decisions minus the u158 prior's top-1 on the same decisions;
game-clustered percentile bootstrap, 4,000 draws, seed 17207; PASS when point >= 0 and the two-sided 95% lower
bound > 0). Both the head and the prior are scored over the original searched plans only: teacher plans contribute
nothing, also inside a first-move group they share with searched plans (``group_logits(searched_only=True)``).
Teacher targets still train the head; teacher agreement and the full-menu search agreement are reported separately.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import row_stream as rs  # noqa: E402

PLAN_KEYS = ('p_game', 'p_decision', 'p_plan', 'p_first_move', 'p_raw', 'p_log_prior', 'p_chosen', 'p_teacher')
ROW_KEYS = ('x', 'game', 'decision', 'plan', 'weight')
SOURCES = ('teacher', 'search', 'chosen')
DROPS = ('plan_without_rows', 'single_first_move', 'no_target')
BOOT_DRAWS, BOOT_SEED = 4000, 17207
RECIPE = {'optimizer': 'adamw', 'learning_rate': 1e-3, 'weight_decay': 0.01, 'schedule': 'cosine',
          'warmup_fraction': .03, 'epochs': 4, 'temperature': 1.0, 'decisions_per_step': 4096, 'seed': 0,
          'validation_games': 5000, 'probe_rows': 256}


# ------------------------------------------------------------------------------------------------ roots
class SearchRoot:
    """One recording root (its slices) with the search files of every sealed shard."""

    def __init__(self, path, name=None):
        self.path, self.name = path, name
        self.dirs, self.seal, self.kind = rs.root_slices(path)
        self.done = [json.loads((d / 'DONE.json').read_text()) for d in self.dirs]

    def shards(self, split):
        out, stems, digests = [], {}, {}
        for i, done in enumerate(self.done):
            files = done.get('shard_files_sha256') or {}
            for stem in sorted(s for s in (done.get('shards') or {}) if s.startswith(f'{split}-')):
                if not {'search.npz', 'search.jsonl.gz'} <= set(files.get(stem) or {}):
                    raise ValueError(f'{self.dirs[i]}: {stem} has no sealed search recording (not a search root)')
                if stem in stems:
                    raise ValueError(f'{self.dirs[i]}: shard {stem} is also in slice {self.dirs[stems[stem]]}')
                d = files[stem]['search.npz']
                if d in digests:
                    raise ValueError(f'{self.dirs[i]}/{stem}: same search digest as {digests[d]}')
                stems[stem], digests[d] = i, f'{self.dirs[i]}/{stem}'
                out.append((i, stem))
        return sorted(out, key=lambda k: (k[1], k[0]))

    def train_range(self):
        return self.done[0]['config']['split']['train']

    def seeds(self, key, split):
        return rs.expected_shards(self.done[key[0]]['config'], split)[key[1]]

    def record(self):
        path = [str(p) for p in self.path] if isinstance(self.path, (list, tuple)) else str(self.path)
        return {'path': path, 'name': self.name, 'slices': [str(d) for d in self.dirs], 'seal_kind': self.kind,
                'seal_sha256': self.seal}


def open_roots(cfg, runs, paths):
    """SearchRoots for ``--search-records``. When the head declaration names ``search_roots`` (the loop's per-host
    roots: {name: {shards, declaration, host, pin}}), the given paths must be exactly those roots' directories under
    ``runs`` in declared order, and each is bound first by ``row_stream.bind_roots`` (host identity, the exact host
    split, the pinned DONE.json digest, aliases, npz digests and seed blocks across roots); each host root keeps its
    own stems. Without ``search_roots`` the paths are used as given (``A,B`` = slices of one root)."""
    declared = cfg.get('search_roots')
    if not declared:
        return [SearchRoot([Path(q) for q in p.split(',')] if ',' in p else Path(p)) for p in paths]
    if runs is None:
        raise ValueError('a head declaring search_roots needs --runs (the roots resolve under it)')
    names = list(declared)
    want = [(Path(runs) / declared[n]['shards']).resolve() for n in names]
    got = [Path(p).resolve() for p in paths]
    if got != want:
        raise ValueError(f'--search-records {[str(p) for p in paths]} must be exactly the declared search_roots '
                         f'{names} at {[str(w) for w in want]}')
    bound = rs.bind_roots({'roots': declared}, runs, names, {})
    return [SearchRoot(bound[n].dirs[0] if len(bound[n].dirs) == 1 else bound[n].dirs, n) for n in names]


def validation_of(roots, games_held):
    """Per root, the last ``games_held`` games of its own train block; returns ``is_validation(game array)``.
    Roots may have different train blocks (two host roots of one declaration); seed blocks never overlap."""
    spans = []
    for rt in roots:
        for i in range(len(rt.dirs)):
            lo, n = rt.done[i]['config']['split']['train']
            spans.append((lo + n - games_held, lo + n))
    spans = sorted(set(spans))

    def is_val(games):
        games = np.asarray(games)
        out = np.zeros(games.shape, bool)
        for a, b in spans:
            out |= (games >= a) & (games < b)
        return out
    return is_val


def read_search_shard(root, key, split, with_x=True, with_lines=False):
    """Verified arrays (and sidecar lines) of one search shard; refuses anything malformed."""
    i, stem = key
    d = root.dirs[i] / 'search'
    digests = root.done[i]['shard_files_sha256'][stem]
    raw = (d / f'{stem}.npz').read_bytes()
    if hashlib.sha256(raw).hexdigest() != digests['search.npz']:
        raise ValueError(f'{root.dirs[i].name}/search/{stem}.npz differs from the sealed sha256')
    try:
        with np.load(io.BytesIO(raw)) as z:
            missing = [k for k in (*ROW_KEYS, *PLAN_KEYS) if k not in z.files]
            if missing:
                raise ValueError(f'{stem}: malformed search shard, arrays {missing} absent')
            arrays = {k: z[k] for k in (*PLAN_KEYS, *(k for k in ROW_KEYS if with_x or k != 'x'))}
    except (OSError, EOFError, ValueError) as exc:
        if 'malformed' in str(exc):
            raise
        raise ValueError(f'{stem}: malformed search shard ({exc})') from exc
    del raw  # The loaded arrays own their data. Release archive bytes before validation.
    n_rows = len(arrays['game'])
    if any(len(arrays[k]) != n_rows for k in ROW_KEYS if k in arrays):
        raise ValueError(f'{stem}: malformed search shard, row arrays of unequal length')
    if any(len(arrays[k]) != len(arrays['p_game']) for k in PLAN_KEYS):
        raise ValueError(f'{stem}: malformed search shard, plan arrays of unequal length')
    if with_x:
        x = arrays['x']
        # A whole-shard isfinite mask costs ~1.8 GiB per worker at 1.4M x 1324.
        if x.dtype != np.float16 or x.ndim != 2 or not all(
                np.isfinite(x[i:i + 8192]).all() for i in range(0, n_rows, 8192)):
            raise ValueError(f'{stem}: malformed search shard, x must be finite float16 rows')
    w, root_row = arrays['weight'], arrays['plan'] < 0   # the root row (plan -1) is written with weight 0
    if not (np.isfinite(w).all() and (w[~root_row] > 0).all() and (w[root_row] >= 0).all()):
        raise ValueError(f'{stem}: malformed search shard, plan-row weights must be finite and positive')
    lo, hi = root.seeds(key, split)
    for k in ('game', 'p_game'):
        if len(arrays[k]) and (arrays[k].min() < lo or arrays[k].max() > hi):
            raise ValueError(f'{stem}: malformed search shard, games outside the seed block {lo}..{hi}')
    if with_lines:
        zraw = (d / f'{stem}.jsonl.gz').read_bytes()
        if hashlib.sha256(zraw).hexdigest() != digests['search.jsonl.gz']:
            raise ValueError(f'{root.dirs[i].name}/search/{stem}.jsonl.gz differs from the sealed sha256')
        arrays['lines'] = gzip.decompress(zraw).splitlines()
    return arrays


# ------------------------------------------------------------------------------------------------ menus
def _ranges(starts, lens):
    """Concatenated aranges [starts[i], starts[i] + lens[i])."""
    total = int(lens.sum())
    if not total:
        return np.zeros(0, np.int64)
    offs = np.repeat(np.cumsum(lens) - lens, lens)
    return np.repeat(starts, lens) + (np.arange(total) - offs)


class Menus:
    """Usable decisions of one shard (or a concatenation): rows -> plans -> first-move groups -> decisions, each
    contiguous per decision (CSR by ``*_start``/``*_len``)."""

    FIELDS = ('row_x', 'row_plan', 'row_w', 'plan_group', 'group_decision', 'group_target', 'game', 'dkey',
              'chosen_group', 'teacher_group', 'prior_group', 'source', 'row_start', 'row_len', 'plan_start',
              'plan_len', 'group_start', 'group_len', 'plan_teacher')

    def __init__(self, **kw):
        for f in self.FIELDS:
            setattr(self, f, kw[f])
        self.stats = kw.get('stats', {})

    def __len__(self):
        return len(self.game)

    def subset(self, dec):
        """Menus of decisions ``dec`` (indices), renumbered; ``row_x`` keeps pointing at the source features."""
        dec = np.asarray(dec, np.int64)
        rows = _ranges(self.row_start[dec], self.row_len[dec])
        plans = _ranges(self.plan_start[dec], self.plan_len[dec])
        groups = _ranges(self.group_start[dec], self.group_len[dec])
        n = len(dec)
        new_ps, new_gs = np.cumsum(self.plan_len[dec]) - self.plan_len[dec], np.cumsum(self.group_len[dec]) - self.group_len[dec]
        new_rs = np.cumsum(self.row_len[dec]) - self.row_len[dec]
        d_of_row = np.repeat(np.arange(n), self.row_len[dec])
        d_of_plan = np.repeat(np.arange(n), self.plan_len[dec])
        d_of_group = np.repeat(np.arange(n), self.group_len[dec])
        return Menus(row_x=self.row_x[rows],
                     row_plan=self.row_plan[rows] - self.plan_start[dec][d_of_row] + new_ps[d_of_row],
                     row_w=self.row_w[rows],
                     plan_group=self.plan_group[plans] - self.group_start[dec][d_of_plan] + new_gs[d_of_plan],
                     group_decision=d_of_group, group_target=self.group_target[groups],
                     game=self.game[dec], dkey=self.dkey[dec],
                     chosen_group=np.where(self.chosen_group[dec] >= 0, self.chosen_group[dec] - self.group_start[dec] + new_gs, -1),
                     teacher_group=np.where(self.teacher_group[dec] >= 0, self.teacher_group[dec] - self.group_start[dec] + new_gs, -1),
                     prior_group=np.where(self.prior_group[dec] >= 0, self.prior_group[dec] - self.group_start[dec] + new_gs, -1),
                     source=self.source[dec], row_start=new_rs, row_len=self.row_len[dec], plan_start=new_ps,
                     plan_len=self.plan_len[dec], group_start=new_gs, group_len=self.group_len[dec],
                     plan_teacher=self.plan_teacher[plans])

    @staticmethod
    def concat(parts):
        """Concatenate menus whose ``row_x`` index separate feature blocks (offset by each block's row count)."""
        out, off = {}, {'x': 0, 'r': 0, 'p': 0, 'g': 0}
        acc = {f: [] for f in Menus.FIELDS}
        for m, n_feat in parts:
            acc['row_x'].append(m.row_x + off['x'])
            acc['row_plan'].append(m.row_plan + off['p'])
            acc['row_w'].append(m.row_w)
            acc['plan_group'].append(m.plan_group + off['g'])
            acc['group_decision'].append(m.group_decision + sum(len(a) for a in acc['game']))
            acc['group_target'].append(m.group_target)
            for f in ('game', 'dkey', 'source', 'row_len', 'plan_len', 'group_len', 'plan_teacher'):
                acc[f].append(getattr(m, f))
            for f in ('chosen_group', 'teacher_group', 'prior_group'):
                v = getattr(m, f)
                acc[f].append(np.where(v >= 0, v + off['g'], -1))
            acc['row_start'].append(m.row_start + off['r'])
            acc['plan_start'].append(m.plan_start + off['p'])
            acc['group_start'].append(m.group_start + off['g'])
            off = {'x': off['x'] + n_feat, 'r': off['r'] + len(m.row_x), 'p': off['p'] + len(m.plan_group),
                   'g': off['g'] + len(m.group_target)}
        for f in Menus.FIELDS:
            out[f] = np.concatenate(acc[f]) if acc[f] else np.zeros(0)
        return Menus(**out)


def build_menus(arrays, temperature):
    """Menus of the usable decisions of one shard's arrays (module docstring: targets and drop rules)."""
    if not temperature > 0:
        raise ValueError('temperature must be positive')
    pg, pd, pp = (arrays[k].astype(np.int64) for k in ('p_game', 'p_decision', 'p_plan'))
    if len(pd) and (pd.min() < 0 or pd.max() >= 1 << 16 or pp.min() < 0 or pp.max() >= 1 << 15
                    or pg.min() < 0 or pg.max() >= 1 << 31):
        raise ValueError('malformed search shard: game, decision or plan index out of range')
    pkey = (pg << 32) | (pd << 16) | pp
    order = np.argsort(pkey, kind='stable')
    pkey = pkey[order]
    if len(pkey) > 1 and (np.diff(pkey) == 0).any():
        raise ValueError('malformed search shard: a plan is recorded twice')
    fm = arrays['p_first_move'].astype(np.int64)[order]
    raw = arrays['p_raw'].astype(np.float64)[order]
    prior = arrays['p_log_prior'].astype(np.float64)[order]
    chosen = arrays['p_chosen'].astype(bool)[order]
    teacher = arrays['p_teacher'].astype(bool)[order]
    dkey = pkey >> 16
    dk, d_start, d_idx = np.unique(dkey, return_index=True, return_inverse=True)
    nd = len(dk)
    n_chosen = np.bincount(d_idx, chosen & ~teacher, minlength=nd)
    if (n_chosen != 1).any() or (chosen & teacher).any():
        raise ValueError('malformed search shard: a decision without exactly one chosen searched plan')
    # rows -> plans
    rplan = arrays['plan'].astype(np.int64)
    rkey = (arrays['game'].astype(np.int64) << 32) | (arrays['decision'].astype(np.int64) << 16) | np.maximum(rplan, 0)
    plan_rows = rplan >= 0
    rpos = np.searchsorted(pkey, rkey)
    ok = plan_rows & (rpos < len(pkey))
    ok[ok] &= pkey[rpos[ok]] == rkey[ok]
    if (plan_rows & ~ok).any():
        raise ValueError('malformed search shard: afterstate rows of a plan that is not recorded')
    rows_of_plan = np.bincount(rpos[plan_rows], minlength=len(pkey))
    has_t = np.bincount(d_idx, teacher, minlength=nd) > 0
    cand = np.where(has_t[d_idx], True, ~teacher)
    nan_raw = np.bincount(d_idx, cand & np.isnan(raw), minlength=nd) > 0
    source = np.where(nan_raw, 2, np.where(has_t, 0, 1)).astype(np.int8)
    # target mass per plan
    inf_d = np.bincount(d_idx, cand & (raw == np.inf), minlength=nd) > 0
    z = np.where(inf_d[d_idx], np.where(raw == np.inf, 0., -np.inf), raw / temperature)
    z = np.where(cand & ~np.isnan(raw), z, -np.inf)
    peak = np.full(nd, -np.inf)
    np.maximum.at(peak, d_idx, z)
    e = np.where(np.isfinite(z), np.exp(z - np.where(np.isfinite(peak), peak, 0)[d_idx]), 0.)
    tot = np.bincount(d_idx, e, minlength=nd)
    t = np.where(tot[d_idx] > 0, e / np.where(tot > 0, tot, 1)[d_idx], 0.)
    t = np.where(source[d_idx] == 2, chosen.astype(float), t)
    cand = np.where(source[d_idx] == 2, ~teacher, cand)
    # drops
    lacks = np.bincount(d_idx, cand & (rows_of_plan == 0) & (t > 0), minlength=nd) > 0
    lacks |= np.bincount(d_idx, cand & (rows_of_plan == 0), minlength=nd) > 0
    keep_p = cand & (rows_of_plan > 0)
    gkey = (d_idx << 20) | (fm + (1 << 19))
    n_groups = np.bincount(np.unique(gkey[keep_p]) >> 20, minlength=nd) if keep_p.any() else np.zeros(nd, int)
    single = n_groups < 2
    no_target = np.bincount(d_idx, t * keep_p, minlength=nd) <= 0
    keep_d = ~single & ~lacks & ~no_target
    stats = {'decisions': int(nd), 'kept': int(keep_d.sum()),
             'dropped': {'plan_without_rows': int(lacks.sum()), 'single_first_move': int((single & ~lacks).sum()),
                         'no_target': int((no_target & ~single & ~lacks).sum())},
             'sources': {s: int(((source == i) & keep_d).sum()) for i, s in enumerate(SOURCES)}}
    sel = keep_p & keep_d[d_idx]
    plans = np.flatnonzero(sel)                           # sorted by decision, then plan
    ug, g_inv = np.unique(gkey[plans], return_inverse=True)
    g_dec_old = ug >> 20
    kept_dec = np.flatnonzero(keep_d)
    remap = np.full(nd, -1)
    remap[kept_dec] = np.arange(len(kept_dec))
    group_decision = remap[g_dec_old]
    group_target = np.bincount(g_inv, t[plans], minlength=len(ug)).astype(np.float32)
    plan_new = np.full(len(pkey), -1)
    plan_new[plans] = np.arange(len(plans))
    rsel = np.flatnonzero(plan_rows & (plan_new[np.where(ok, rpos, 0)] >= 0) & ok)
    rsel = rsel[np.argsort(plan_new[rpos[rsel]], kind='stable')]
    row_plan = plan_new[rpos[rsel]]
    plan_dec = remap[d_idx[plans]]
    group_len = np.bincount(group_decision, minlength=len(kept_dec))
    plan_len = np.bincount(plan_dec, minlength=len(kept_dec))
    row_len = np.bincount(plan_dec[row_plan], minlength=len(kept_dec)) if len(row_plan) else np.zeros(len(kept_dec), int)

    def group_of(mask_plan):   # the group of the first plan per kept decision satisfying mask (or -1)
        out = np.full(len(kept_dec), -1)
        idx = np.flatnonzero(mask_plan[plans])
        first = {}
        for i in idx[::-1]:
            first[plan_dec[i]] = g_inv[i]
        for dd, gg in first.items():
            out[dd] = gg
        return out

    chosen_group = group_of(chosen)
    # teacher's top plan over the teacher-inclusive set; prior's top first move over searched plans (masked: NaN)
    traw = np.where(teacher | has_t[d_idx], raw, -np.inf)
    best_t = np.full(nd, -np.inf)
    np.maximum.at(best_t, d_idx, np.where(np.isnan(traw), -np.inf, traw))
    teacher_group = np.where(has_t[kept_dec], group_of((traw == best_t[d_idx]) & has_t[d_idx]), -1)
    pri = np.where(~teacher & ~np.isnan(prior), prior, -np.inf)
    best_p = np.full(nd, -np.inf)
    np.maximum.at(best_p, d_idx, pri)
    prior_nan = np.bincount(d_idx, ~teacher & np.isnan(prior), minlength=nd) > 0
    prior_group = np.where(prior_nan[kept_dec], -1, group_of((pri == best_p[d_idx]) & ~teacher))
    stats['prior_masked'] = int(prior_nan[kept_dec].sum())
    return Menus(row_x=rsel, row_plan=row_plan, row_w=arrays['weight'][rsel].astype(np.float32),
                 plan_group=g_inv, group_decision=group_decision, group_target=group_target,
                 game=(dk[kept_dec] >> 16), dkey=dk[kept_dec], chosen_group=chosen_group,
                 teacher_group=teacher_group, prior_group=prior_group, source=source[kept_dec],
                 row_start=np.cumsum(row_len) - row_len, row_len=row_len, plan_start=np.cumsum(plan_len) - plan_len,
                 plan_len=plan_len, group_start=np.cumsum(group_len) - group_len, group_len=group_len,
                 plan_teacher=teacher[plans], stats=stats)


# ------------------------------------------------------------------------------------------------ trunk
class Trunk:
    """The frozen value net of a ``value_arms`` run dir: pooled token (``norm`` output) per row."""

    def __init__(self, torch, run, device, arm=None):
        run = Path(run)
        receipts = sorted(run.glob('*-train.json'))
        if arm is None:
            if len(receipts) != 1:
                raise ValueError(f'{run}: expected exactly one *-train.json (found {len(receipts)})')
            arm = receipts[0].name[:-len('-train.json')]
        self.pt = run / f'{arm}.pt'
        rec = json.loads((run / f'{arm}-train.json').read_text())
        self.sha = rs.sha256_file(self.pt)
        if rec.get('model_sha256') != self.sha:
            raise ValueError(f'{self.pt} is not the checkpoint its receipt binds')
        self.saved = torch.load(self.pt, weights_only=False, map_location='cpu')
        from value_stream_gate import build_net
        self.torch, self.device, self.arm, self.run = torch, device, arm, run
        self.net = build_net(torch, self.saved).to(device)
        for p in self.net.parameters():
            p.requires_grad_(False)
        if not hasattr(self.net, 'norm'):
            raise ValueError('trunk net has no pooled norm output')
        self.d = self.net.norm.normalized_shape[0]
        self._pooled = None
        self.net.norm.register_forward_hook(lambda _m, _i, out: setattr(self, '_pooled', out))
        self.mean, self.sd = self.saved['mean'].float().to(device), self.saved['sd'].float().to(device)
        self.encoder = self.saved.get('encoder', 'v2')

    def features(self, x, chunk=8192, dtype=np.float16, *, indices=None):
        torch = self.torch
        n = len(x) if indices is None else len(indices)
        out = np.empty((n, self.d), dtype)
        with torch.no_grad():
            for lo in range(0, n, chunk):
                batch = x[lo:lo + chunk] if indices is None else x[indices[lo:lo + chunk]]
                xb = (torch.from_numpy(np.asarray(batch, np.float32)).to(self.device) - self.mean) / self.sd
                self.net(xb)
                out[lo:lo + chunk] = self._pooled.float().cpu().numpy().astype(dtype)
                self._pooled = None
        return out

    def logits(self, x):
        torch = self.torch
        with torch.no_grad():
            xb = (torch.from_numpy(np.asarray(x, np.float32)).to(self.device) - self.mean) / self.sd
            out = self.net(xb)
            out = out[0] if isinstance(out, tuple) else out
            return out.float().cpu().numpy()

    def rows(self, arrays):
        """Afterstate rows as the trunk reads them (v3: ``encoding_v3.extend`` with each decision's context)."""
        if self.encoder != 'v3' or arrays['x'].shape[1] == 1797:
            return arrays['x']
        try:
            from encoding_v3 import Context, extend
        except ImportError as exc:
            raise ValueError('a v3 trunk on v2 search rows needs encoding_v3 (claude/release-19)') from exc
        ctx, texts = {}, {}
        for line in arrays['lines']:
            rec = json.loads(line)
            c = rec.get('v3_context')
            if c is not None:   # decisions sharing a context share one extend call
                ctx[(rec['game'], rec['decision'])] = texts.setdefault(json.dumps(c, sort_keys=True), len(texts))
        keys = np.stack([arrays['game'], arrays['decision']], 1)
        uniq, inv = np.unique(keys, axis=0, return_inverse=True)
        try:
            which = np.asarray([ctx[(int(g), int(d))] for g, d in uniq], np.int64)[inv.ravel()]
        except KeyError as exc:
            raise ValueError(f'a decision without its v3 context: {exc}') from None
        out = np.empty((len(arrays['x']), 1797), np.float16)
        names = list(texts)
        order = np.argsort(which, kind='stable')
        cuts = np.flatnonzero(np.diff(which[order])) + 1
        for m in np.split(order, cuts) if len(order) else ():
            c = Context(**{f: _tuples(v) for f, v in json.loads(names[which[m[0]]]).items()})
            out[m] = np.asarray(extend(arrays['x'][m], c), np.float64).astype(np.float16)
        return out


def _tuples(v):
    """JSON lists back to the tuples ``encoding_v3.Context`` holds (played, bought, offer, root_own)."""
    return tuple(_tuples(e) for e in v) if isinstance(v, list) else v


def make_head(torch, d):
    nn = torch.nn
    return nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))


def group_logits(torch, head, feats, m, device, searched_only=False):
    """First-move logits of menus ``m`` (plan score = weighted mean row score; group = logsumexp of its plans).

    ``searched_only``: the logsumexp runs over the original searched plans only (teacher plans contribute nothing,
    also inside a group they share with searched plans; a teacher-only group is -inf). The gate's paired search
    agreement scores the head this way, on the same plan sets as the u158 prior; training uses the full menu."""
    scores = head(torch.from_numpy(np.asarray(feats[m.row_x], np.float32)).to(device)).squeeze(-1)
    rp = torch.from_numpy(m.row_plan).to(device)
    w = torch.from_numpy(m.row_w).to(device)
    n_plans = len(m.plan_group)
    num = torch.zeros(n_plans, device=device).index_add(0, rp, scores * w)
    den = torch.zeros(n_plans, device=device).index_add(0, rp, w)
    plan = num / den
    pg = torch.from_numpy(m.plan_group).to(device)
    n_groups = len(m.group_target)
    if searched_only:
        keep = torch.from_numpy(~np.asarray(m.plan_teacher, bool)).to(device)
        plan = torch.where(keep, plan, torch.full_like(plan, -torch.inf))
        peak = torch.full((n_groups,), -torch.inf, device=device).scatter_reduce(0, pg, plan, reduce='amax').detach()
        safe = torch.where(torch.isfinite(peak), peak, torch.zeros_like(peak))
        acc = torch.zeros(n_groups, device=device).index_add(0, pg, (plan - safe[pg]).exp())
        return acc.log() + safe
    peak = torch.full((n_groups,), -torch.inf, device=device).scatter_reduce(0, pg, plan, reduce='amax').detach()
    acc = torch.zeros(n_groups, device=device).index_add(0, pg, (plan - peak[pg]).exp())
    return acc.log() + peak


def soft_ce(torch, logits, m, device):
    gd = torch.from_numpy(m.group_decision).to(device)
    n = len(m)
    peak = torch.full((n,), -torch.inf, device=device).scatter_reduce(0, gd, logits, reduce='amax').detach()
    z = torch.zeros(n, device=device).index_add(0, gd, (logits - peak[gd]).exp()).log() + peak
    t = torch.from_numpy(m.group_target).to(device)
    return -(torch.zeros(n, device=device).index_add(0, gd, t * (logits - z[gd]))).mean()


def top1(logits, m):
    """Index (global group id) of each decision's highest logit (first on ties)."""
    lg = np.asarray(logits, np.float64)
    best = np.maximum.reduceat(lg, m.group_start) if len(lg) else lg
    hit = lg >= best[m.group_decision]
    first = np.full(len(m), -1)
    idx = np.flatnonzero(hit)
    first[m.group_decision[idx[::-1]]] = idx[::-1]
    return first


# ------------------------------------------------------------------------------------------------ training
def recipe_of(cfg, arm, args):
    spec = cfg['arms'].get(arm)
    if spec is None:
        raise ValueError(f'arm {arm} is not declared')
    if spec.get('trunk') != 'frozen':
        raise ValueError(f'{arm}: only frozen-trunk heads are trained here')
    r = {**RECIPE, **{k: v for k, v in (spec.get('recipe') or {}).items() if k in RECIPE}}
    if getattr(args, 'temperature', None):
        r['temperature'] = args.temperature
    if getattr(args, 'epochs', None):
        r['epochs'] = args.epochs
    return r


def check_disjoint(roots, splits=('train', 'test')):
    """Refuse data that would count twice: a search digest repeated across roots, or two shards (any root, any
    slice, any split) whose seed blocks overlap (a decision is identified by its game seed and ordinal)."""
    blocks, digests = [], {}
    for rt in roots:
        for split in splits:
            for key in rt.shards(split):
                d = rt.done[key[0]]['shard_files_sha256'][key[1]]['search.npz']
                label = f'{rt.dirs[key[0]]}/{key[1]}'
                if d in digests:
                    raise ValueError(f'{label}: same search digest as {digests[d]}')
                digests[d] = label
                lo, hi = rt.seeds(key, split)
                blocks.append((lo, hi, label))
    blocks.sort()
    for (_, hi, a), (lo, _, b) in zip(blocks, blocks[1:]):
        if lo <= hi:
            raise ValueError(f'{b}: games overlap {a} (decisions would count twice)')


def shard_inputs(roots, split, max_shards=None):
    keys = [(ri, key) for ri, r in enumerate(roots) for key in r.shards(split)[:max_shards or None]]
    if not keys:
        raise ValueError(f'no {split} search shards')
    return keys


def _feature_name(rk):
    ri, (i, stem) = rk
    return f'{ri}-{i}-{stem}'


def _native_reader():
    # The CLI runs from scripts/ and tools/ is outside the installed package.
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    import vpto_perf_search_read
    return vpto_perf_search_read


def _init_extractor(roots, run, arm, sha, device, temperature, cache, build, identity):
    global _extractor
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    trunk = Trunk(torch, run, torch.device(device), arm)
    if trunk.sha != sha:
        raise ValueError('worker trunk differs from parent')
    if build is not None and _native_reader().native.load_library(build)[1] != identity:
        raise ValueError('native search reader differs from parent')
    _extractor = FeatureStore(roots, trunk, temperature, cache, 'train', compact=True, native_build=build)


def _extract(rk):
    store = _extractor
    name = _feature_name(rk)
    start = time.monotonic()
    m, feats = store.get(rk)
    return name, store.digests[name], len(feats), feats.nbytes, time.monotonic() - start, os.getpid()


class FeatureStore:
    """Per-shard (menus, features): computed by the trunk, optionally cached to disk (float16 .npy + sha256)."""

    def __init__(self, roots, trunk, temperature, cache, split, *, compact=False, native_build=None):
        if native_build is not None and (not compact or trunk.encoder != 'v3'):
            raise ValueError('native search reader requires compact extraction with a v3 trunk')
        self.native_build = native_build
        self.compact = compact
        self.roots, self.trunk, self.temperature, self.cache, self.split = roots, trunk, temperature, cache, split
        self.digests, self.seconds = {}, {'features': 0., 'menus': 0., 'cache_read': 0.}
        if cache is not None:
            cache.mkdir(parents=True, exist_ok=True)

    def precompute(self, keys, workers):
        """Spawn before training. Pass sealed inventories to children, return only metadata in key order.

        A cold v3 shard holds several GiB of rows plus device buffers per process.
        Set math limits before spawn so even import-time pools see them.
        """
        trunk = self.trunk
        start = time.monotonic()
        identity = None
        if self.native_build is not None:
            identity = _native_reader().native.load_library(self.native_build)[1]
        init = (self.roots, trunk.run, trunk.arm, trunk.sha, str(trunk.device), self.temperature, self.cache,
                self.native_build, identity)
        limits = dict.fromkeys(('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                                'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'), '1')
        before = {k: os.environ.get(k) for k in limits}
        records = {}
        os.environ.update(limits)
        try:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                                     initializer=_init_extractor, initargs=init) as pool:
                for name, digest, n, size, elapsed, pid in pool.map(_extract, keys):
                    self.digests[name] = digest
                    records[name] = dict(sha256=digest, rows=n, bytes=size, seconds=elapsed, pid=pid)
                    print(json.dumps(dict(feature_shards=len(records), total=len(keys), shard=name,
                                          seconds=time.monotonic() - start)), flush=True)
        finally:
            for k, v in before.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        return dict(workers=workers, threads=1, limits=limits, device=str(trunk.device), native_reader=identity,
                    seconds=time.monotonic() - start, shards=records)

    def get(self, rk):
        ri, key = rk
        root = self.roots[ri]
        t0 = time.monotonic()
        name = _feature_name(rk)
        path = self.cache / f'{name}.f16.npy' if self.cache is not None else None
        cached = path is not None and path.exists() and name in self.digests
        if self.compact and name in self.digests and not cached:
            raise ValueError(f'{path}: feature cache missing')
        arrays = read_search_shard(root, key, self.split, with_x=not cached,
                                   with_lines=not cached and self.trunk.encoder == 'v3')
        m = build_menus(arrays, self.temperature)
        if self.compact:
            # Keep exactly the original sorted unique input order and 8192-row batch boundaries.
            used, inverse = np.unique(m.row_x, return_inverse=True)
            m.row_x = inverse.ravel().astype(m.row_x.dtype, copy=False)
        self.seconds['menus'] += time.monotonic() - t0
        t1 = time.monotonic()
        if cached:
            if rs.sha256_file(path) != self.digests[name]:
                raise ValueError(f'{path}: feature cache changed')
            feats = np.load(path, mmap_mode='r')
            self.seconds['cache_read'] += time.monotonic() - t1
        else:
            if self.native_build is not None:
                from encoding_v3 import Context
                # Pass original, not remapped, row indices. The reader validates
                # all contexts and gathers the same sorted unique 8192-row batches.
                feats = _native_reader().search_features(
                    arrays, used, self.trunk, context_type=Context, build_dir=self.native_build)[used]
            elif self.compact:
                feats = self.trunk.features(self.trunk.rows(arrays), indices=used)
            else:
                rows = self.trunk.rows(arrays)
                used = np.unique(m.row_x)
                feats = np.zeros((len(arrays['game']), self.trunk.d), np.float16)
                feats[used] = self.trunk.features(rows[used])
            self.seconds['features'] += time.monotonic() - t1
            if path is not None:
                if self.compact:
                    from artifact_guard import publish

                    def write(tmp):
                        with tmp.open('wb') as f:
                            np.save(f, feats)
                    publish(path, write)
                else:
                    np.save(path, feats)
                self.digests[name] = rs.sha256_file(path)
        return m, feats


def train(args, cfg):
    import torch
    from train_value_v2 import make_optimizer
    r = recipe_of(cfg, args.arm, args)
    torch.manual_seed(r['seed'])
    device = torch.device(args.device if args.device != 'auto' else ('mps' if torch.backends.mps.is_available() else 'cpu'))
    roots = open_roots(cfg, args.runs, args.search_records)
    check_disjoint(roots)
    trunk = Trunk(torch, args.trunk_run, device)
    keys = shard_inputs(roots, 'train', args.max_shards)
    is_val = validation_of(roots, r['validation_games'])
    cache = None if args.feature_cache == 'none' else Path(args.feature_cache or args.out / 'features')
    workers = getattr(args, 'feature_workers', 0)
    if workers:
        cache = cache / 'compact'
        if cache.exists() and any(cache.iterdir()):
            raise ValueError(f'{cache}: compact cache needs a fresh directory')
    store = FeatureStore(roots, trunk, r['temperature'], cache, 'train', compact=bool(workers),
                         native_build=getattr(args, 'native_search_build', None))
    started = time.monotonic()
    cache_rows = 0
    # scan: per-shard fit/validation decision counts, target stats; the first shard's probe rows
    counts, stats, probe = {}, {'decisions': 0, 'kept': 0, 'dropped': dict.fromkeys(DROPS, 0),
                                'sources': dict.fromkeys(SOURCES, 0), 'prior_masked': 0}, None
    for rk in keys:
        arrays = read_search_shard(roots[rk[0]], rk[1], 'train', with_x=probe is None,
                                   with_lines=probe is None and trunk.encoder == 'v3')
        if probe is None:   # the trunk's own input rows (v3: rebuilt from the record contexts)
            if store.native_build is not None:
                # Keep the probe independent of the native implementation without
                # materializing an entire expanded shard in the parent.
                prefix = {k: arrays[k][:r['probe_rows']] for k in ('x', 'game', 'decision')}
                probe = trunk.rows(dict(prefix, lines=arrays['lines'])).copy()
                del prefix  # Release views of the full first shard before spawning workers.
            else:
                probe = np.asarray(trunk.rows(arrays)[:r['probe_rows']]).copy()
        m = build_menus(arrays, r['temperature'])
        if cache is not None:
            # build_menus selects each original row at most once (flatnonzero + permutation).
            cache_rows += len(m.row_x) if workers else len(arrays['game'])
        held = is_val(m.game)
        counts[rk] = (int((~held).sum()), int(held.sum()))
        for k in ('decisions', 'kept', 'prior_masked'):
            stats[k] += m.stats[k]
        for k in ('dropped', 'sources'):
            for kk, v in m.stats[k].items():
                stats[k][kk] += v
    probe_before = trunk.logits(probe)
    val_keys = [rk for rk in keys if counts[rk][1]]
    if not sum(c[0] for c in counts.values()) or not val_keys:
        raise ValueError('empty fit or validation decisions')
    del arrays, m
    if cache is not None:
        # One .npy per shard. Allow an extra block for its small header and round up.
        block = os.statvfs(cache).f_frsize or 4096
        payload = cache_rows * trunk.d * np.dtype(np.float16).itemsize
        required = payload + len(keys) * (block + 256)
        free = shutil.disk_usage(cache).free
        if free < required:
            raise ValueError(f'{cache}: feature cache needs {required} bytes, only {free} free')
        print(json.dumps(dict(feature_cache_bytes=payload, required_bytes=required, free_bytes=free)), flush=True)
    extraction = store.precompute(keys, workers) if workers else None
    per_group = args.shards_per_group
    schedule = []
    for e in range(r['epochs']):
        order = list(keys)
        random.Random(f'{r["seed"]}:{e}:search').shuffle(order)
        schedule.append([order[i:i + per_group] for i in range(0, len(order), per_group)])
    dps = r['decisions_per_step']
    steps = sum(math.ceil(sum(counts[k][0] for k in g) / dps) for ep in schedule for g in ep)
    head = make_head(torch, trunk.d).to(device)
    opt, sched = make_optimizer(torch, head, r, steps)
    gen = torch.Generator().manual_seed(r['seed'])
    params = sum(p.numel() for p in head.parameters())
    print(json.dumps({'arm': args.arm, 'device': str(device), 'head_params': params, 'trunk': str(trunk.pt),
                      'shards': len(keys), 'fit_decisions': sum(c[0] for c in counts.values()),
                      'validation_decisions': sum(c[1] for c in counts.values()), 'steps': steps, **stats}), flush=True)
    best, history, coverage = None, [], []
    timing = {'load_s': 0., 'train_s': 0., 'decisions': 0, 'rows': 0}
    for epoch, groups in enumerate(schedule):
        head.train()
        visited = {}
        sums = [0., 0]
        for group in groups:
            t0 = time.monotonic()
            parts = [store.get(rk) for rk in group]
            m = Menus.concat([(mm, len(f)) for mm, f in parts])
            feats = np.concatenate([np.asarray(f) for _, f in parts]) if parts else None
            del parts
            fit = np.flatnonzero(~is_val(m.game))
            t1 = time.monotonic()
            for idx in torch.randperm(len(fit), generator=gen).split(dps):
                b = m.subset(fit[np.sort(idx.numpy())])
                loss = soft_ce(torch, group_logits(torch, head, feats, b, device), b, device)
                opt.zero_grad()
                loss.backward()
                opt.step()
                if sched is not None:
                    sched.step()
                sums[0] += loss.item() * len(b)
                sums[1] += len(b)
                timing['rows'] += len(b.row_x)
                visited.setdefault('dkeys', []).append(b.dkey)
            timing['load_s'] += t1 - t0
            timing['train_s'] += time.monotonic() - t1
            timing['decisions'] += len(fit)
            del feats, m
        seen = np.sort(np.concatenate(visited.get('dkeys', [np.zeros(0, np.int64)])))
        expected = sum(c[0] for c in counts.values())
        if len(seen) != expected or (len(seen) > 1 and (np.diff(seen) == 0).any()):
            raise ValueError(f'coverage: {len(seen)} decision visits, {expected} fit decisions (exactly once)')
        coverage.append({'exactly_once': True, 'decisions': int(len(seen)),
                         'digest': hashlib.sha256(seen.tobytes()).hexdigest(),
                         'groups': [[f'{roots[ri].dirs[k[0]].name}/{k[1]}' for ri, k in g] for g in groups]})
        val = evaluate(torch, head, store, val_keys, device, lambda mm: is_val(mm.game))
        entry = {'epoch': epoch, 'train_ce': sums[0] / max(1, sums[1]), 'val_ce': val['ce'],
                 'val_top1_search': val['top1_search'], 'seconds': time.monotonic() - started}
        history.append(entry)
        print(json.dumps(entry), flush=True)
        if best is None or entry['val_ce'] < best[0]:
            best = (entry['val_ce'], epoch, {k: v.detach().cpu().clone() for k, v in head.state_dict().items()})
    probe_after = trunk.logits(probe)
    state_now = trunk.net.state_dict()
    identical = all(torch.equal(state_now[k].cpu(), trunk.saved['state'][k]) for k in trunk.saved['state']) and \
        np.array_equal(probe_before, probe_after)
    if not identical:
        raise ValueError('frozen trunk: parameters or probe logits changed')
    smoke = bool(args.epochs or args.max_shards or trunk.saved.get('smoke'))   # a smoke trunk makes a smoke head
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    blob = {'kind': 'search-head', 'arm': args.arm, 'head_state': best[2], 'd': trunk.d, 'epoch': best[1],
            'val_ce': best[0], 'config': cfg, 'recipe': r, 'smoke': smoke,
            'trunk': {'run': str(trunk.run), 'arm': trunk.arm, 'pt_sha256': trunk.sha, 'encoder': trunk.encoder,
                      'smoke': bool(trunk.saved.get('smoke'))},
            'search_roots': [rt.record() for rt in roots], 'runs': str(args.runs) if args.runs else None,
            'probe_rows': int(len(probe)),
            'probe_sha256': hashlib.sha256(probe.tobytes()).hexdigest(),
            'probe_logits_sha256': hashlib.sha256(probe_after.tobytes()).hexdigest()}
    from artifact_guard import producer_provenance, publish
    pt = out / f'{args.arm}.pt'
    publish(pt, lambda tmp: torch.save(blob, tmp))
    elapsed = time.monotonic() - started
    result = {'arm': args.arm, 'model_sha256': rs.sha256_file(pt), 'chosen_epoch': best[1], 'history': history,
              'head_params': params, 'device': str(device), 'smoke': smoke, 'recipe': r, 'targets': stats,
              'coverage': coverage, 'trunk': blob['trunk'], 'search_roots': blob['search_roots'],
              'value_identity': {'parameters_equal': True, 'probe_logits_equal': True, 'probe_rows': int(len(probe))},
              'feature_cache': str(cache) if cache else None, 'feature_seconds': store.seconds,
              'timing': {**timing, 'decisions_per_s': timing['decisions'] / max(1e-9, timing['load_s'] + timing['train_s']),
                         'rows_per_s': timing['rows'] / max(1e-9, timing['load_s'] + timing['train_s'])},
              'seconds': elapsed, 'peak_rss_bytes': rs_peak(), 'provenance': producer_provenance()}
    if extraction is not None:
        result['feature_extraction'] = extraction
    publish(out / f'{args.arm}-train.json', lambda tmp: tmp.write_text(json.dumps(result, indent=1)))
    seal = {'kind': 'search-head-done', 'arm': args.arm, 'model_sha256': result['model_sha256'],
            'receipt_sha256': rs.sha256_file(out / f'{args.arm}-train.json'), 'smoke': smoke}
    publish(out / 'DONE.json', lambda tmp: tmp.write_text(json.dumps(seal, indent=1)))
    return result


def rs_peak():
    import resource
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return v if sys.platform == 'darwin' else v * 1024


def evaluate(torch, head, store, keys, device, select):
    """CE and top-1 agreements over the decisions ``select(menus)`` of ``keys``; per-decision hits for the gate."""
    head.eval()
    ce = n = 0.
    hits = {k: [] for k in ('game', 'search', 'search_full_menu', 'teacher', 'prior', 'head_prior')}
    with torch.no_grad():
        for rk in keys:
            m, feats = store.get(rk)
            dec = np.flatnonzero(select(m))
            if not len(dec):
                continue
            b = m.subset(dec)
            for lo in range(0, len(b), 8192):
                c = b.subset(np.arange(lo, min(lo + 8192, len(b))))
                lg = group_logits(torch, head, feats, c, device)
                ce += float(soft_ce(torch, lg, c, device)) * len(c)
                n += len(c)
                pick = top1(lg.cpu().numpy(), c)   # full menu (teacher plans included): diagnostics
                searched = top1(group_logits(torch, head, feats, c, device, searched_only=True).cpu().numpy(), c)
                hits['game'].append(c.game)
                hits['search'].append(searched == c.chosen_group)
                hits['search_full_menu'].append(pick == c.chosen_group)
                hits['teacher'].append(np.where(c.teacher_group >= 0, pick == c.teacher_group, -1))
                hits['prior'].append(np.where(c.prior_group >= 0, (c.prior_group == c.chosen_group), -1))
                hits['head_prior'].append(np.where(c.prior_group >= 0, searched == c.chosen_group, -1))
    head.train()
    cat = {k: np.concatenate(v) if v else np.zeros(0) for k, v in hits.items()}
    teach = cat['teacher'][cat['teacher'] >= 0]
    return {'ce': ce / max(1, n), 'decisions': int(n), 'top1_search': float(cat['search'].mean()) if n else None,
            'top1_search_full_menu': float(cat['search_full_menu'].mean()) if n else None,
            'top1_teacher': float(teach.mean()) if len(teach) else None, 'teacher_decisions': int(len(teach)),
            'hits': cat}


def cluster_bootstrap(diff, game, draws=BOOT_DRAWS, seed=BOOT_SEED):
    """Point mean of ``diff`` and the two-sided 95% percentile interval over games drawn with replacement."""
    ids, inv = np.unique(game, return_inverse=True)
    s = np.bincount(inv, diff)
    c = np.bincount(inv)
    rng = np.random.default_rng(seed)
    means = np.empty(draws)
    for i in range(draws):
        w = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))
        means[i] = (w * s).sum() / (w * c).sum()
    return {'point': float(diff.mean()), 'lower': float(np.percentile(means, 2.5)),
            'upper': float(np.percentile(means, 97.5)), 'games': int(len(ids)), 'decisions': int(len(diff)),
            'draws': draws, 'seed': seed}


def gate(args, cfg):
    import torch
    run = Path(args.run)
    pt, rec_path = run / f'{args.arm}.pt', run / f'{args.arm}-train.json'
    rec = json.loads(rec_path.read_text())
    if rec.get('model_sha256') != rs.sha256_file(pt):
        raise ValueError(f'{rec_path} does not bind {pt}')
    blob = torch.load(pt, weights_only=False, map_location='cpu')
    if blob.get('kind') != 'search-head' or blob.get('arm') != args.arm or blob.get('config') != cfg:
        raise ValueError(f'{pt} is not a {args.arm} head trained under this declaration')
    smoke = bool(blob.get('smoke') or (blob.get('trunk') or {}).get('smoke', True))
    device = torch.device(args.device if args.device != 'auto' else ('mps' if torch.backends.mps.is_available() else 'cpu'))
    trunk = Trunk(torch, blob['trunk']['run'], device, blob['trunk']['arm'])
    if cfg.get('search_roots'):   # re-bind the declared roots (host, split, pins) exactly as training did
        if [s.get('name') for s in blob['search_roots']] != list(cfg['search_roots']):
            raise ValueError(f'{pt} was trained on {[s.get("name") for s in blob["search_roots"]]}, '
                             f'not the declared search_roots {list(cfg["search_roots"])}')
        runs = args.runs or (Path(blob['runs']) if blob.get('runs') else None)
        roots = open_roots(cfg, runs, [s['path'] for s in blob['search_roots']])
    else:
        roots = [SearchRoot([Path(p) for p in s['path']] if isinstance(s['path'], list) else Path(s['path']))
                 for s in blob['search_roots']]
    for rt, s in zip(roots, blob['search_roots']):
        if rt.seal != s['seal_sha256']:
            raise ValueError(f'{rt.dirs[0]}: search root seal changed since training')
    check_disjoint(roots)
    smoke = smoke or bool(trunk.saved.get('smoke'))
    first = read_search_shard(roots[0], roots[0].shards('train')[0], 'train', with_lines=trunk.encoder == 'v3')
    probe = np.asarray(trunk.rows(first)[:blob['probe_rows']])
    logits = trunk.logits(probe)
    identity = {'trunk_pt_sha256_equal': trunk.sha == blob['trunk']['pt_sha256'],
                'probe_rows_equal': hashlib.sha256(probe.tobytes()).hexdigest() == blob['probe_sha256'],
                'probe_logits_equal': hashlib.sha256(logits.tobytes()).hexdigest() == blob['probe_logits_sha256']}
    identity['pass'] = all(identity.values())
    head = make_head(torch, blob['d']).to(device)
    head.load_state_dict(blob['head_state'])
    store = FeatureStore(roots, trunk, blob['recipe']['temperature'], None, 'test')
    ev = evaluate(torch, head, store, shard_inputs(roots, 'test'), device, lambda mm: np.ones(len(mm), bool))
    h = ev.pop('hits')
    paired = h['head_prior'] >= 0
    diff = h['head_prior'][paired].astype(float) - h['prior'][paired].astype(float)
    boot = cluster_bootstrap(diff, h['game'][paired]) if len(diff) else None
    agreement = {'metric': 'top-1 first move vs the search choice, head minus u158 prior, on decisions with a prior; both '
                           'scored over the original searched plans only (teacher plans excluded, also within groups)',
                 'head_top1': float(h['head_prior'][paired].mean()) if len(diff) else None,
                 'prior_top1': float(h['prior'][paired].mean()) if len(diff) else None,
                 'prior_masked_decisions': int((~paired).sum()), **(boot or {})}
    agreement['pass'] = bool(boot and boot['point'] >= 0 and boot['lower'] > 0)
    checks = {'value_identity': identity['pass'], 'search_agreement': agreement['pass']}
    out = {'kind': 'search-head-gate', 'arm': args.arm, 'run': str(run), 'model_sha256': rec['model_sha256'],
           'declaration_sha256': rs.sha256_file(args.config), 'script_sha256': rs.sha256_file(__file__),
           'value_identity': identity, 'search_agreement': agreement, 'test': ev, 'checks': checks,
           'pass': None if smoke else all(checks.values()), 'smoke': smoke}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as f:
        json.dump(out, f, indent=1)
    print(json.dumps({'checks': checks, 'pass': out['pass']}, indent=1))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--arm', required=True)
    p.add_argument('--runs', type=Path, default=None,
                   help='where declared search_roots resolve (required with them); otherwise paths are used as given')
    p.add_argument('--search-records', nargs='+', default=None, help='sealed recording roots; host slices of one root as A,B')
    p.add_argument('--trunk-run', type=Path, default=None, help='value_arms run dir holding the frozen trunk')
    p.add_argument('--out', type=Path, required=True, help='train: output dir; --gate: the verdict file')
    p.add_argument('--device', default='auto')
    p.add_argument('--temperature', type=float, default=None, help='softmax temperature over raw scores')
    p.add_argument('--feature-cache', default=None, help="dir for per-shard trunk features (default OUT/features); 'none'")
    p.add_argument('--feature-workers', type=int, default=0,
                   help='precompute only used train rows in a fresh compact cache with N spawned trunks '
                        'on the selected device (several GiB per worker, 0 keeps serial full rows)')
    p.add_argument('--native-search-build', type=Path,
                   help='opt into bounded native v2 to v3 search expansion with --feature-workers (build directory)')
    p.add_argument('--shards-per-group', type=int, default=16)
    p.add_argument('--max-shards', type=int, default=None, help='smoke only')
    p.add_argument('--epochs', type=int, default=None, help='smoke only')
    p.add_argument('--gate', action='store_true', help='evaluate a trained head (--run) on the test split')
    p.add_argument('--run', type=Path, default=None)
    args = p.parse_args(argv)
    if args.native_search_build is not None and not args.feature_workers:
        p.error('--native-search-build requires --feature-workers')
    if args.feature_workers < 0 or (args.feature_workers and (args.gate or args.feature_cache == 'none')):
        p.error('--feature-workers must be nonnegative and requires training with a disk cache')
    cfg = json.loads(args.config.read_text())
    if args.gate:
        if args.run is None:
            p.error('--gate needs --run')
        return gate(args, cfg)
    if not args.search_records or args.trunk_run is None:
        p.error('training needs --search-records and --trunk-run')
    from artifact_guard import refuse_existing
    refuse_existing(args.out / f'{args.arm}.pt', args.out / f'{args.arm}-train.json')
    return train(args, cfg)


if __name__ == '__main__':
    main()
