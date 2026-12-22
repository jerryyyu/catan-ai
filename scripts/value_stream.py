"""``value_arms.py --stream``: the value_arms recipe over shard groups with bounded memory and an exactly-once proof.

Same net, init, optimizer, schedule, symmetry draw, per-root phase/weight, validation and epoch choice as
``value_arms.train``; only where rows live changes. See ``row_stream`` for roots, pins, selection, the epoch plan,
the shuffle contract and the coverage proof. Memory: one group's fit rows (``--buffer-rows``, default 10M: ~22 GB
of v3 compact rows) + the selection-validation rows + up to ``--read-workers`` + 1 shards in flight.

Byte identity: with ``--stream-groups 1 --no-group-shuffle``, no stride and no dedup, the batches, the schedule,
standardization (same 100,000-row float64 chunks) and validation rows equal the in-RAM path, so the history and the
checkpoint are bit-identical (tests/test_value_stream.py).

Optional, stream-only arm keys (absent: the recipe above, unchanged):

* ``aux`` (C, multi-target value): auxiliary heads on the pooled token (the ``norm`` output the win head reads),
  trained jointly and never served. ``margin`` (``{"weight": w, "scale": s}``): Huber regression of (our final VP
  minus the best opponent's) / s; ``rank`` (``{"weight": w}``): 4-way finishing rank (``rank`` column, 1 = most
  points). Targets come from the producer's ``final_vp`` / ``rank`` columns; rows without them (pre-loop roots) carry
  no auxiliary loss. The loss is BCE(win) + sum of w x aux, each term weighted by the row weight. The checkpoint's
  ``state`` stays the win net alone (serving format and ``tiles_v3.py export`` unchanged); the heads are saved
  beside it as ``aux_state``.
* ``aux_init`` (``"init"``, with ``aux`` and ``init_from: init``): the auxiliary heads start from the init
  checkpoint's ``aux_state`` instead of fresh (the init must carry heads trained under the same ``aux`` block);
  without it the heads start fresh, as before.
* ``seat_weight`` (D, our-seat weighting): ``{"ours": a, "other": b, "roots": {root: "ours" | "other" | "bot"},
  "bot_ours": [codes]}`` multiplies each row's root weight by ``a`` or ``b``. ``bot``: the row's ``bot`` column
  decides (codes in ``bot_ours`` are ours); every trained root must be named.

* ``freeze_layers`` (k, warm v3 arms): the input layers and the first k transformer layers keep the init's weights. They run
  without gradients and without dropout, so the later layers train on the features the served net computes.
* ``keep_epochs`` ([passes, from 1]): after each named pass also write ``<arm>-e<pass>.pt``, a full checkpoint with value arm
  ``<arm>-e<pass>``. The receipt lists their sha256 and says whether any pass beat the init on the validation rows
  (``beats_init``); ``<arm>.pt`` is still the pass with the lowest validation loss, whether or not it beat the init.

``--prefetch`` loads the next group in a thread while the current one trains (two groups in memory; same batches).
``--save-groups N`` writes ``resume.pt`` after every N groups; the same command then continues from it. On the CPU that is
exact (tests/test_value_second_pass.py); on MPS it is approximate.

Reported, never used for training or selection (the receipt's ``stream.row_shares`` and
``stream.validation_strata``): per root and producer lineup / seat type, the fit and validation row counts after the
masks (validation games, stride, dedup); and the selection-validation rows split by lineup (the root declaration's
``lineups`` names, ``none`` without a lineup column), by lineup x seat type (``bot`` column: ours / gs /
catanrl), by root and by root x lineup, each with rows, games, realised win rate and, for the init net (warm arms: scored once before the first
step) and each epoch's net, mean prediction, log loss, Brier and AUC.

``--require-all-rows`` (or ``require_all_rows: true`` in the declaration or the arm) refuses ``sample``,
``--max-rows``, ``--max-shards``, a stride above 1 and dedup, and the receipt proves per root that
``rows_fit + rows_validation == rows_sealed`` and that every fit row was visited exactly once in every epoch.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arch_bakeoff as ab  # noqa: E402
import row_stream as rs  # noqa: E402
import value_arms as va  # noqa: E402
from artifact_guard import producer_provenance as provenance, publish, refuse_existing  # noqa: E402
from train_value_v2 import make_optimizer, symmetry_index  # noqa: E402

STREAM_KEYS = ('require_all_rows', 'aux', 'seat_weight', 'aux_init', 'freeze_layers', 'keep_epochs')
BOT_LABELS = ('ours', 'gs', 'catanrl')   # onpolicy_rows.LABELS (producer bot codes 0, 1, 2)
AUX_KEYS = {'margin': {'weight', 'scale'}, 'rank': {'weight'}}
RANKS = 4
STD_CHUNK = 100_000   # arch_bakeoff.standardization's chunk: equal chunks give equal float64 sums


def encoder_of(spec):
    return spec.get('encoder', 'v2')


def row_view(spec):
    """Rows as the arm's net reads them. v2 arms and v3 roots that store v3 rows read ``x`` as is; a v3 arm on a
    producer root (PR #534) that stores v2 rows plus the 19 public-context integers (``ctx``) is rebuilt in the
    loader by ``v3_columns.extend_columns`` (bit-identical to ``encoding_v3.extend``; tests/test_v3_columns.py)."""
    def view(arrays):
        x = arrays['x']
        if encoder_of(spec) == 'v3' and x.shape[1] != 1797:
            if 'ctx' not in arrays:
                raise ValueError('an encoder-v3 arm needs v3 rows or v2 rows with ctx columns')
            from v3_columns import extend_columns
            x = extend_columns(x, arrays['ctx'])
        return x
    return view


def stream_spec(cfg, arm):
    """(common, spec, names, cfg view) with the loop's ``new_root`` and ``data`` form resolved for va.arm_spec."""
    if arm not in cfg['arms']:
        raise ValueError(f'arm {arm} is not declared')
    raw = cfg['arms'][arm]
    names = rs.arm_roots(cfg, raw)
    view = {**{k: v for k, v in cfg.items() if k != 'new_root'}, 'roots': rs.declared_roots(cfg),
            'arms': {**cfg['arms'], arm: {**raw, 'data': names}}}
    for k in STREAM_KEYS:   # stream-only keys
        view['arms'][arm].pop(k, None)
    common, spec = va.arm_spec(view, arm)
    spec = {**spec, **{k: raw[k] for k in STREAM_KEYS if k in raw}}
    check_options(spec, names)
    return common, spec, names, view


def check_options(spec, names):
    """Validate the optional ``aux`` / ``seat_weight`` blocks (module docstring)."""
    aux = spec.get('aux')
    if aux is not None:
        if not aux or set(aux) - set(AUX_KEYS):
            raise ValueError(f'aux names unknown or no heads: {sorted(aux or {})} (known {sorted(AUX_KEYS)})')
        for head, opt in aux.items():
            if set(opt) != AUX_KEYS[head] or not float(opt['weight']) > 0 or float(opt.get('scale', 1)) <= 0:
                raise ValueError(f'aux.{head} needs exactly {sorted(AUX_KEYS[head])} with positive values')
    if spec.get('aux_init') is not None:
        if spec['aux_init'] != 'init' or aux is None or spec.get('init_from') != 'init':
            raise ValueError('aux_init must be "init", with aux and init_from: init')
    k = spec.get('freeze_layers')
    if k is not None and (not isinstance(k, int) or not 1 <= k < ab.TILES_LAYERS or spec.get('init_from') != 'init'
                          or encoder_of(spec) != 'v3'):
        raise ValueError(f'freeze_layers takes 1..{ab.TILES_LAYERS - 1} layers of a warm (init_from: init) v3 arm')
    keep = spec.get('keep_epochs')
    if keep is not None and (not keep or any(not isinstance(e, int) or e < 1 for e in keep) or sorted(set(keep)) != keep):
        raise ValueError('keep_epochs: increasing pass numbers from 1')
    sw = spec.get('seat_weight')
    if sw is not None:
        if set(sw) - {'ours', 'other', 'roots', 'bot_ours'} or not all(float(sw[k]) > 0 for k in ('ours', 'other')):
            raise ValueError('seat_weight needs positive ours / other, roots and (for "bot" roots) bot_ours')
        roots = sw.get('roots') or {}
        if sorted(roots) != sorted(names) or set(roots.values()) - {'ours', 'other', 'bot'}:
            raise ValueError(f'seat_weight.roots must classify every trained root {sorted(names)} as ours/other/bot')
        if 'bot' in roots.values() and not sw.get('bot_ours'):
            raise ValueError('seat_weight: a "bot" root needs bot_ours (the producer bot codes of our seat)')


def seat_multiplier(sw, root, arrays, local):
    """Per fit row: the seat-type weight multiplier (1.0 without ``seat_weight``)."""
    if sw is None:
        return np.ones(len(local), np.float32)
    kind = sw['roots'][root]
    if kind != 'bot':
        return np.full(len(local), float(sw[kind]), np.float32)
    if 'bot' not in arrays:
        raise ValueError(f'{root}: seat_weight "bot" needs the shard\'s bot column')
    ours = np.isin(arrays['bot'][local], np.asarray(sw['bot_ours']))
    return np.where(ours, float(sw['ours']), float(sw['other'])).astype(np.float32)


def aux_targets(arrays, local):
    """(margin, rank index) per fit row: our final VP minus the best opponent's (NaN without ``final_vp``) and rank
    - 1 (-1 without ``rank``)."""
    if 'final_vp' in arrays:
        fv = arrays['final_vp'][local].astype(np.float32)
        margin = fv[:, 0] - fv[:, 1:].max(1)
    else:
        margin = np.full(len(local), np.nan, np.float32)
    rank = (arrays['rank'][local].astype(np.int8) - 1) if 'rank' in arrays else np.full(len(local), -1, np.int8)
    if ((rank < -1) | (rank >= RANKS)).any():
        raise ValueError('rank outside 1..4')
    return margin, rank


def make_aux(torch, d, aux):
    """The auxiliary heads (on the pooled ``d``-wide token)."""
    heads = torch.nn.ModuleDict()
    if 'margin' in aux:
        heads['margin'] = torch.nn.Linear(d, 1)
    if 'rank' in aux:
        heads['rank'] = torch.nn.Linear(d, RANKS)
    return heads


def init_aux_heads(heads, reference, aux):
    """``aux_init: init``: load the init checkpoint's auxiliary heads (same ``aux`` block, same shapes) or refuse."""
    if reference is None or not reference.get('aux_state') or reference.get('aux') != aux:
        raise ValueError('aux_init: the init checkpoint carries no auxiliary heads trained under this aux block')
    heads.load_state_dict(reference['aux_state'])   # strict: same heads, same shapes


def strata(labels, y, game, preds):
    """{label: rows, games, realised, and per net mean prediction / log loss / Brier / AUC} (descriptive)."""
    out = {}
    for lab in sorted(set(labels.tolist())):
        m = labels == lab
        ym = y[m]
        both = 0 < ym.sum() < len(ym)
        out[str(lab)] = {'rows': int(m.sum()), 'games': int(len(np.unique(game[m]))), 'realised': float(ym.mean()),
                         **{role: {'mean_pred': float(p[m].mean()), 'log_loss': ab.log_loss(p[m], ym),
                                   'brier': float(((p[m] - ym) ** 2).mean()),
                                   'auc': ab.fast_auc(p[m], ym) if both else None}
                            for role, p in preds.items()}}
    return out


def lineup_names(cfg, name):
    """The producer lineup names of a root (its declaration's ``lineups`` keys, in code order; [] without)."""
    decl = json.loads((rs.ROOT / 'experiments' / rs.declared_roots(cfg)[name]['declaration']).read_text())
    return list(decl.get('lineups') or {})


def lineup_labels(cfg, roots, lineup):
    """Lineup name per row from (root name, lineup code) arrays ('none': no lineup column or an unknown code)."""
    names = {r: lineup_names(cfg, r) for r in set(roots.tolist())}
    return np.asarray([names[r][c] if c < len(names[r]) else 'none' for r, c in zip(roots, lineup.astype(int))],
                      object)


def bot_labels(bot):
    return np.asarray([BOT_LABELS[b] if 0 <= b < len(BOT_LABELS) else 'none' for b in bot.astype(int)], object)


def row_shares(cfg, counts):
    """Per root and pooled over roots: fit / validation rows per lineup and per lineup/seat type after the masks."""
    per_root, pooled = {}, {}
    for root, cells in counts.items():
        names = lineup_names(cfg, root)
        rows = {}
        for (code, bot), (fit, val) in sorted(cells.items()):
            lu = names[code] if 0 <= code < len(names) else 'none'
            bt = BOT_LABELS[bot] if 0 <= bot < len(BOT_LABELS) else 'none'
            for key in (lu, f'{lu}/{bt}'):
                c = rows.setdefault(key, [0, 0])
                c[0], c[1] = c[0] + fit, c[1] + val
            for key in (lu, f'{lu}/{bt}'):
                c = pooled.setdefault(key, [0, 0])
                c[0], c[1] = c[0] + fit, c[1] + val
        per_root[root] = _shares(rows)
    return {'by_root': per_root, 'pooled': _shares(pooled)}


def _shares(rows):
    tf = sum(v[0] for k, v in rows.items() if '/' not in k)
    tv = sum(v[1] for k, v in rows.items() if '/' not in k)
    return {k: {'fit': f, 'validation': v, 'fit_share': f / max(1, tf), 'validation_share': v / max(1, tv)}
            for k, (f, v) in rows.items()}


def aux_loss(torch, heads, aux, pooled, margin, rank, w):
    """(sum of weighted auxiliary losses, {head: (loss sum, weight sum)}) over the rows that carry targets."""
    F = torch.nn.functional
    total, parts = pooled.new_zeros(()), {}
    if 'margin' in aux:
        m = torch.isfinite(margin)
        if bool(m.any()):
            pred = heads['margin'](pooled[m])[:, 0]
            per = F.huber_loss(pred, margin[m] / float(aux['margin']['scale']), reduction='none')
            ws = w[m]
            loss = (per * ws).sum() / ws.sum()
            total = total + float(aux['margin']['weight']) * loss
            parts['margin'] = (float((per * ws).detach().sum()), float(ws.sum()))
    if 'rank' in aux:
        m = rank >= 0
        if bool(m.any()):
            per = F.cross_entropy(heads['rank'](pooled[m]), rank[m].long(), reduction='none')
            ws = w[m]
            loss = (per * ws).sum() / ws.sum()
            total = total + float(aux['rank']['weight']) * loss
            parts['rank'] = (float((per * ws).detach().sum()), float(ws.sum()))
    return total, parts


def check_request(args, cfg, spec, selection):
    require = bool(args.require_all_rows or cfg.get('require_all_rows') or spec.get('require_all_rows'))
    if spec.get('sample'):
        raise ValueError('--stream does not sample: remove the arm\'s sample cap (stride is the explicit option)')
    if args.max_rows:
        raise ValueError('--stream takes no --max-rows (use --max-shards for a smoke)')
    if require:
        reasons = [r for r, bad in (('--max-shards', args.max_shards), ('a stride above 1', selection.stride > 1),
                                    ('dedup', selection.dedup)) if bad]
        if reasons:
            raise ValueError(f'--require-all-rows refuses {", ".join(reasons)}')
    return require


class Prepass:
    """The scan's visitor: selection-validation rows, per-root integer columns, standardization sums, identities."""

    def __init__(self, cfg, names, view, compact, scratch):
        self.cfg, self.view, self.compact, self.scratch = cfg, view, compact, scratch
        self.int_mask = {}
        self.val = {k: [] for k in ('x', 'y', 'game', 'seat', 'lineup', 'bot', 'root')}
        self.counts = {n: {} for n in names}   # root -> {(lineup code, bot code): [fit rows, validation rows]}
        self.n, self.s, self.ss, self.pending, self.pending_n = 0, None, None, [], 0
        self.texts = {n: [] for n in names}
        self.digests = {n: [] for n in names}
        self.width = None

    def __call__(self, plan, arrays):
        x = self.view(arrays)
        if self.width is None:
            self.width = x.shape[1]
        elif x.shape[1] != self.width:
            raise ValueError(f'{plan.label}: width {x.shape[1]} differs from {self.width}')
        if self.compact:
            m = va.integer_columns(x)
            self.int_mask[plan.root] = self.int_mask[plan.root] & m if plan.root in self.int_mask else m
        if plan.root in self.cfg['selection']:
            sel = plan.val
            for k, v in (('x', x[sel]), ('y', arrays['y'][sel]), ('game', arrays['game'][sel]),
                         ('seat', arrays.get('seat', np.full(len(sel), -1))[sel]),
                         ('lineup', arrays.get('lineup', np.full(len(sel), 255))[sel]),
                         ('bot', arrays.get('bot', np.full(len(sel), -1))[sel]),
                         ('root', np.full(int(sel.sum()), plan.root, object))):
                self.val[k].append(v)
        n = len(arrays['y'])
        lu = arrays.get('lineup', np.full(n, 255)).astype(np.int64)
        bt = arrays.get('bot', np.full(n, -1)).astype(np.int64)
        cells = self.counts[plan.root]
        for mask, i in ((plan.fit, 0), (plan.val, 1)):
            if mask.any():
                pairs, k = np.unique(np.stack([lu[mask], bt[mask]], 1), axis=0, return_counts=True)
                for (a, b), c in zip(pairs.tolist(), k.tolist()):
                    cells.setdefault((a, b), [0, 0])[i] += c
        if self.scratch:
            self._sums(x[plan.fit])
        root = plan.root
        self.digests[root].append(plan.digest)

    def _sums(self, rows):
        self.pending.append(rows)
        self.pending_n += len(rows)
        while self.pending_n >= STD_CHUNK:
            block = np.concatenate(self.pending)
            self._add(block[:STD_CHUNK])
            rest = block[STD_CHUNK:]
            self.pending, self.pending_n = ([rest] if len(rest) else []), len(rest)

    def _add(self, c):
        c = c.astype(np.float64)
        if self.s is None:
            self.s, self.ss = np.zeros(c.shape[1]), np.zeros(c.shape[1])
        self.n, self.s, self.ss = self.n + len(c), self.s + c.sum(0), self.ss + (c * c).sum(0)

    def standardization(self, torch, perms):
        """``arch_bakeoff.standardization`` from the streamed sums (same chunks, same float64 arithmetic)."""
        if self.pending_n:
            self._add(np.concatenate(self.pending))
            self.pending, self.pending_n = [], 0
        mean = self.s / self.n
        var = (self.ss - self.n * mean * mean) / max(1, self.n - 1)
        mean, var = torch.tensor(mean, dtype=torch.float32), torch.tensor(var, dtype=torch.float32)
        mean = torch.stack([mean[p] for p in perms]).mean(0)
        var = torch.stack([var[p] for p in perms]).mean(0)
        return mean, var.clamp_min(0).sqrt().clamp_min(1e-6)


def identities(roots, plans):
    """Per root: what value_arms checkpoints record (iter_shards' identity / arrays_sha256 formulas) + the seal."""
    import hashlib
    out = {}
    for name, root in roots.items():
        mine = [p for p in plans if p.root == name]
        texts = ''.join((root.dirs[p.key[0]] / f'{p.key[1]}.json').read_text() for p in mine)
        out[name] = {'identity': hashlib.sha256(texts.encode()).hexdigest(),
                     'arrays_sha256': hashlib.sha256(''.join(p.digest for p in mine).encode()).hexdigest(),
                     'done_sha256': root.seal if root.kind == 'DONE.json' else None, **root.record()}
    return out


def fill_group(roots, group, view, int_cols, compact, phase_of, weight_of, workers, encoder='v2', processes=0,
               seat_weight=None, targets=None):
    """One group's fit rows in a fresh buffer: (x, y, phase, weight, [(plan, local fit rows, buffer slice)]).
    ``seat_weight``: multiply each row's weight by its seat type's. ``targets``: a dict filled with the buffer's
    auxiliary ``margin`` / ``rank`` columns."""
    total = sum(int(p.fit.sum()) for p in group)
    x = None
    y, ph, wt = np.empty(total, np.uint8), np.empty(total, np.float32), np.empty(total, np.float32)
    if targets is not None:
        targets.update(margin=np.empty(total, np.float32), rank=np.empty(total, np.int8))
    spans, at = [], 0
    for plan, arrays in rs.read_group(roots, group, workers, None, encoder, processes):
        local = np.flatnonzero(plan.fit)
        rows = view(arrays)[local]
        if x is None:
            x = va.CompactRows(total, int_cols) if compact else np.empty((total, rows.shape[1]), np.float16)
        k = len(local)
        if compact:
            x.put(at, rows)
        else:
            x[at:at + k] = rows
        y[at:at + k] = arrays['y'][local]
        ph[at:at + k] = phase_of[plan.root]
        wt[at:at + k] = weight_of[plan.root] * seat_multiplier(seat_weight, plan.root, arrays, local)
        if targets is not None:
            targets['margin'][at:at + k], targets['rank'][at:at + k] = aux_targets(arrays, local)
        spans.append((plan, local, slice(at, at + k)))
        at += k
    return x, y, ph, wt, spans


def frozen_layers(net, k):
    """Stop gradients into the input layers and the first ``k`` transformer layers; returns those layers."""
    layers = list(net.encoder.layers[:k])
    for module in (net.tile, net.player, net.glob, *layers):
        module.requires_grad_(False)
    net.pos.requires_grad_(False)
    net.kind.requires_grad_(False)
    return layers


def groups_in_order(load, groups, prefetch):
    """``load(group)`` for each group, in order; with ``prefetch`` the next one loads while the caller trains."""
    if not prefetch:
        for group in groups:
            yield load(group)
        return
    with ThreadPoolExecutor(1) as pool:
        ahead = None
        for i in range(len(groups)):
            now = ahead or pool.submit(load, groups[i])
            loaded = now.result()
            now = None
            ahead = pool.submit(load, groups[i + 1]) if i + 1 < len(groups) else None
            yield loaded
            loaded = None


def resume_key(args, cfg, plans, groups):
    """What identifies a run: any difference refuses the resume file."""
    return hashlib.sha256(json.dumps([args.arm, cfg, args.epochs, args.max_shards, groups, args.buffer_rows,
                                      not args.no_group_shuffle, [[p.label, p.digest, int(p.fit.sum())] for p in plans]],
                                     sort_keys=True).encode()).hexdigest()


def rng_states(torch, device):
    return {'cpu': torch.get_rng_state(), **({'mps': torch.mps.get_rng_state()} if device.type == 'mps' else {})}


def to_cpu(obj):
    if hasattr(obj, 'detach'):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: to_cpu(v) for k, v in obj.items()}
    return [to_cpu(v) for v in obj] if isinstance(obj, list) else obj


def train_stream(args, cfg):
    import torch
    common, spec, names, view_cfg = stream_spec(cfg, args.arm)
    selection = rs.Selection(args.stride, args.stride_offset, args.dedup)
    require = check_request(args, cfg, spec, selection)
    pins = rs.parse_pins(args.pin_root)
    epochs = args.epochs or common['epochs']
    keep = spec.get('keep_epochs') or []
    if keep and keep[-1] > epochs:
        raise ValueError(f'keep_epochs {keep} beyond the {epochs} passes')
    resume = args.out / 'resume.pt'
    if not resume.exists():
        refuse_existing(*(args.out / f'{args.arm}-e{e}.pt' for e in keep))
    torch.manual_seed(common['seed'])
    device = ab.device_of(torch, args.device)
    board = ab.layout()
    roots = rs.bind_roots(cfg, args.runs, names, pins)
    if args.max_shards:   # smoke only: the first shards of each root
        for r in roots.values():
            r._inv['train'] = dict(list(r.inventory('train').items())[:args.max_shards])
    compact = va.storage_of(cfg) == 'compact-u8f16'
    use_phase = bool(spec.get('phase'))
    net, reference, size = va.init_net(torch, view_cfg, spec, args.runs, board, use_phase)
    view = row_view(spec)
    pre = Prepass(view_cfg, names, view, compact, scratch=reference is None)
    started = time.monotonic()
    plans, passes = rs.scan(view_cfg, roots, names, selection, visit=pre, read_workers=args.read_workers,
                            encoder=encoder_of(spec), processes=args.view_workers)
    rs.check_sealed_rows(roots, plans)
    scan_s = time.monotonic() - started
    if encoder_of(spec) == 'v3':
        import tiles_v3
        perms_cpu = tiles_v3.symmetry_index_v3(torch)
    else:
        perms_cpu = symmetry_index(torch)
    int_cols = np.logical_and.reduce(list(pre.int_mask.values())) if compact else None
    vx = np.concatenate(pre.val['x']) if pre.val['x'] else np.zeros((0, pre.width), np.float16)
    if compact:
        vx = va.CompactRows.from_array(vx, int_cols)
    vy = np.concatenate(pre.val['y']).astype(np.float64)
    n_fit = sum(int(p.fit.sum()) for p in plans)
    if not n_fit or not len(vy):
        raise ValueError('empty fit or selection-validation rows')
    if reference is not None:
        mean, sd = reference['mean'], reference['sd']
    else:
        mean, sd = pre.standardization(torch, perms_cpu)
    net = net.to(device)
    val_root = np.concatenate(pre.val['root'])
    val_game = np.concatenate(pre.val['game']).astype(np.int64)
    val_lu = lineup_labels(view_cfg, val_root, np.concatenate(pre.val['lineup']))
    val_lb = np.asarray([f'{a}/{b}' for a, b in zip(val_lu, bot_labels(np.concatenate(pre.val['bot'])))], object)
    val_key = np.asarray([f'{r}:{g}' for r, g in zip(val_root, val_game)], object)
    val_rl = np.asarray([f'{r}/{lu}' for r, lu in zip(val_root, val_lu)], object)
    p_init = None
    if reference is not None:   # the warm start's own net on the selection-validation rows (no step taken yet)
        p_init = ab.score(torch, net, 'tiles', vx, np.arange(len(vy)), mean.to(device), sd.to(device), device)[0]
    parity = va.step0_parity(torch, view_cfg, reference, net, args.runs, device) if spec.get('grow') else None
    groups = args.stream_groups or rs.group_count(plans, args.buffer_rows)
    schedule = [rs.plan_epoch(plans, names, groups, common['seed'], e, not args.no_group_shuffle)
                for e in range(epochs)]
    batch = common['batch']
    steps = sum(math.ceil(sum(int(p.fit.sum()) for p in g) / batch) for ep in schedule for g in ep)
    perms, dmean, dsd = perms_cpu.to(device), mean.to(device), sd.to(device)
    params = sum(p.numel() for p in net.parameters())
    frozen = frozen_layers(net, spec['freeze_layers']) if spec.get('freeze_layers') else []
    aux = spec.get('aux')
    heads, pooled = None, {}
    if aux:
        heads = make_aux(torch, net.norm.normalized_shape[0], aux)
        if spec.get('aux_init'):
            init_aux_heads(heads, reference, aux)
        heads = heads.to(device)
        net.norm.register_forward_hook(lambda _m, _i, out: pooled.__setitem__('h', out))
        opt, sched = make_optimizer(torch, torch.nn.ModuleList([net, heads]), common, steps)
    else:
        opt, sched = make_optimizer(torch, net, common, steps)
    gen = torch.Generator().manual_seed(common['seed'])
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    phase_of = {n: spec.get('phase', {}).get(n, 0) for n in names}
    weight_of = {n: spec.get('weight', {}).get(n, 1.0) for n in names}
    val_rows = np.arange(len(vy))
    print(json.dumps({'arm': args.arm, 'device': str(device), 'params': params, 'fit_rows': n_fit,
                      'selection_val_rows': len(vy), 'epochs': epochs, 'roots': names, 'groups': groups,
                      'scan_seconds': round(scan_s, 1)}), flush=True)
    best, history, coverage, timing = None, [], [], {'load_s': 0., 'train_s': 0., 'rows': 0}
    strat, kept = [], {}
    max_group_rows = 0
    key = resume_key(args, cfg, plans, groups)
    at = None
    if resume.exists():
        at = torch.load(resume, weights_only=False, map_location='cpu')
        if at['key'] != key:
            raise ValueError(f'{resume} belongs to another run (configuration, rows or grouping differ)')
        net.load_state_dict(at['net'])
        if aux:
            heads.load_state_dict(at['heads'])
        opt.load_state_dict(at['opt'])
        if sched is not None:
            sched.load_state_dict(at['sched'])
        gen.set_state(at['gen'])
        torch.set_rng_state(at['rng']['cpu'])
        if device.type == 'mps':
            torch.mps.set_rng_state(at['rng']['mps'])
        best, history, coverage, strat, kept, timing, max_group_rows = (
            at[k] for k in ('best', 'history', 'coverage', 'strat', 'kept', 'timing', 'max_group_rows'))
        print(json.dumps({'resumed': {'pass': at['epoch'] + 1, 'group': at['group']}}), flush=True)

    def load(group):
        tg = {} if aux else None
        t = time.monotonic()
        return (*fill_group(roots, group, view, int_cols, compact, phase_of, weight_of, args.read_workers,
                            encoder_of(spec), args.view_workers, spec.get('seat_weight'), tg), tg, time.monotonic() - t)

    def save_resume(epoch, group, cov, sums):
        tmp = resume.with_suffix('.tmp')
        torch.save({'key': key, 'epoch': epoch, 'group': group, 'net': to_cpu(net.state_dict()),
                    'heads': to_cpu(heads.state_dict()) if aux else None, 'opt': to_cpu(opt.state_dict()),
                    'sched': sched.state_dict() if sched is not None else None, 'gen': gen.get_state(),
                    'rng': rng_states(torch, device), 'cov': None if cov is None else cov.counts, 'sums': sums,
                    'best': best, 'history': history, 'coverage': coverage, 'strat': strat, 'kept': kept,
                    'timing': timing, 'max_group_rows': max_group_rows}, tmp)
        os.replace(tmp, resume)

    def checkpoint(value_arm, state, aux_state, epoch, val_bce):
        return {'arm': 'tiles', 'value_arm': value_arm, **({'encoder': 'v3'} if encoder_of(spec) == 'v3' else {}),
                'state': state, **({'aux': aux, 'aux_state': aux_state} if aux else {}),
                **{k: spec[k] for k in ('seat_weight', 'aux_init', 'freeze_layers') if spec.get(k)},
                'mean': mean, 'sd': sd, 'size': size, 'epoch': epoch, 'val_bce': val_bce, 'config': cfg, 'params': params,
                'smoke': bool(args.epochs or args.max_shards),
                'init_from_sha256': va.init_sha256(cfg, spec) if reference is not None else None}

    for epoch, plan_groups in enumerate(schedule):
        if at is not None and epoch < at['epoch']:
            continue
        net.train()
        for layer in frozen:
            layer.eval()   # no dropout in the frozen part
        cov = rs.Coverage(plans)
        loss_sum = w_sum = 0.
        aux_sums, first = {}, 0
        if at is not None:
            first = at['group']
            if at['cov'] is not None:
                cov.counts, (loss_sum, w_sum, aux_sums) = at['cov'], at['sums']
            at = None
        for gi, loaded in enumerate(groups_in_order(load, plan_groups[first:], args.prefetch), first + 1):
            x, y, ph, wt, spans, tg, load_s = loaded
            del loaded
            if aux:
                mt, rt_ = torch.from_numpy(tg['margin']), torch.from_numpy(tg['rank'])
            max_group_rows = max(max_group_rows, len(y))
            t1 = time.monotonic()
            yt, pt_, wtt = (torch.from_numpy(a.astype(np.float32)) for a in (y, ph, wt))
            visits = np.zeros(len(y), np.uint8)
            for idx in torch.randperm(len(y), generator=gen).split(batch):
                rows = np.sort(idx.numpy())
                visits[rows] += 1
                xb = ab.to_batch(torch, x, rows, dmean, dsd, device)
                pick = torch.randint(0, len(perms_cpu), (len(rows),), generator=gen).to(device)
                xb = torch.gather(xb, 1, perms[pick])
                rt = torch.from_numpy(rows)
                out = net(xb, pt_[rt].to(device)) if use_phase else net(xb)
                w = wtt[rt].to(device)
                loss = (bce(out, yt[rt].to(device), reduction='none') * w).sum() / w.sum()
                total = loss
                if aux:
                    extra, parts = aux_loss(torch, heads, aux, pooled.pop('h'), mt[rt].to(device),
                                            rt_[rt].to(device), w)
                    total = loss + extra
                    for k, (a, b) in parts.items():
                        s0 = aux_sums.setdefault(k, [0., 0.])
                        s0[0], s0[1] = s0[0] + a, s0[1] + b
                opt.zero_grad()
                total.backward()
                opt.step()
                if sched is not None:
                    sched.step()
                loss_sum += loss.item() * float(w.sum())
                w_sum += float(w.sum())
            for plan, local, span in spans:
                np.add.at(cov.counts[(plan.root, plan.key)], local, visits[span])
            timing['load_s'] += load_s
            timing['train_s'] += time.monotonic() - t1
            timing['rows'] += len(y)
            del x, y, ph, wt, yt, pt_, wtt, tg
            if args.save_groups and gi % args.save_groups == 0 and gi < len(plan_groups):
                save_resume(epoch, gi, cov, (loss_sum, w_sum, aux_sums))
        proof = cov.close(require)
        proof['groups'] = [[p.label for p in g] for g in plan_groups]
        coverage.append(proof)
        p, _ = ab.score(torch, net, 'tiles', vx, val_rows, dmean, dsd, device)
        entry = {'epoch': epoch, 'train_loss': loss_sum / w_sum, 'val_bce': ab.log_loss(p, vy),
                 'val_auc': ab.fast_auc(p, vy), 'seconds': time.monotonic() - started,
                 **({'train_aux': {k: a / b for k, (a, b) in sorted(aux_sums.items())}} if aux else {})}
        preds = {'net': p, **({'init': p_init} if p_init is not None else {})}
        strat.append({'epoch': epoch, 'by_lineup': strata(val_lu, vy, val_key, preds),
                      'by_lineup_seat': strata(val_lb, vy, val_key, preds),
                      'by_root': strata(val_root, vy, val_key, preds),
                      'by_root_lineup': strata(val_rl, vy, val_key, preds)})
        history.append(entry)
        print(json.dumps({**entry, 'visited_digest': proof['visited_digest']}), flush=True)
        if best is None or entry['val_bce'] < best[0]:
            best = (entry['val_bce'], epoch, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
                    {k: v.detach().cpu().clone() for k, v in heads.state_dict().items()} if aux else None)
        if epoch + 1 in keep:
            name = f'{args.arm}-e{epoch + 1}'
            path = args.out / f'{name}.pt'
            path.unlink(missing_ok=True)   # only a resumed run gets here with the file present
            saved = checkpoint(name, to_cpu(net.state_dict()), to_cpu(heads.state_dict()) if aux else None, epoch,
                               entry['val_bce'])
            publish(path, lambda tmp, saved=saved: torch.save(saved, tmp))
            kept[name] = va.sha256(path)
        if args.save_groups and epoch + 1 < epochs:
            save_resume(epoch + 1, 0, None, None)
    init_bce = ab.log_loss(p_init, vy) if p_init is not None else None
    smoke = bool(args.epochs or args.max_shards)
    ident = identities(roots, plans)
    storage = {'storage': va.storage_record(vx, {n: m for n, m in pre.int_mask.items()})} if compact else {}
    if compact:   # the stream's compact record: rows held are the validation rows; the group buffers are transient
        storage['storage'].update(rows=int(n_fit + len(vy)), buffer_rows_max=int(max_group_rows))
    stream = {'selection': selection.record(), 'require_all_rows': require, 'groups': groups,
              'buffer_rows': args.buffer_rows, 'max_group_rows': int(max_group_rows),
              'group_shuffle': not args.no_group_shuffle, 'read_workers': args.read_workers,
              'view_workers': args.view_workers,
              'shuffle': 'per-root seeded shard permutation dealt round-robin into K groups, seeded group order, '
                         'torch.randperm over each group buffer (row_stream module docstring)',
              'pins': pins, 'rows': rs.per_root_counts(plans), 'coverage': coverage,
              'row_shares': row_shares(view_cfg, pre.counts),
              'validation_strata': {'init': 'the init checkpoint before any step' if p_init is not None else None,
                                    'net': 'the net after each epoch', 'epochs': strat},
              **({'prefetch': True} if args.prefetch else {}), 'scan_passes_s': passes, 'scan_s': scan_s, 'load_s': timing['load_s'], 'train_s': timing['train_s'],
              'rows_per_s': timing['rows'] / max(1e-9, timing['load_s'] + timing['train_s']),
              'train_rows_per_s': timing['rows'] / max(1e-9, timing['train_s'])}
    path = args.out / f'{args.arm}.pt'
    if resume.exists():
        path.unlink(missing_ok=True)   # left by a stop before the run was sealed
    publish(path, lambda tmp: torch.save({
        'arm': 'tiles', 'value_arm': args.arm, **({'encoder': 'v3'} if encoder_of(spec) == 'v3' else {}),
        'state': best[2], **({'aux': aux, 'aux_state': best[3]} if aux else {}),
        **({'seat_weight': spec['seat_weight']} if spec.get('seat_weight') else {}),
        **({'aux_init': spec['aux_init']} if spec.get('aux_init') else {}),
        **({'freeze_layers': spec['freeze_layers']} if frozen else {}), 'mean': mean, 'sd': sd, 'size': size, 'epoch': best[1], 'val_bce': best[0],
        'config': cfg, 'train': ident, 'params': params, 'smoke': smoke,
        'init_from_sha256': va.init_sha256(cfg, spec) if reference is not None else None,
        'step0_parity': parity, 'peak_rss_bytes': va.peak_rss(), 'stream': stream,
        'provenance': provenance(), **storage}, tmp))
    return {'arm': args.arm, **{k: spec[k] for k in ('aux', 'seat_weight', 'aux_init', 'freeze_layers') if spec.get(k)},
            **({'kept': kept, 'init_val_bce': init_bce, 'beats_init': bool(best[0] < init_bce)} if keep else {}), 'fit_rows': n_fit, 'selection_val_rows': len(vy), 'chosen_epoch': best[1],
            'chosen_val_bce': best[0], 'history': history, 'params': params, 'device': str(device), 'smoke': smoke,
            'train': ident, 'model_sha256': va.sha256(path), 'seconds': time.monotonic() - started,
            'step0_parity': parity, 'peak_rss_bytes': va.peak_rss(), 'stream': stream,
            'provenance': provenance(), **storage}


def add_arguments(parser):
    g = parser.add_argument_group('streaming (--stream)')
    g.add_argument('--stream', action='store_true', help='train over shard groups with bounded memory (value_stream)')
    g.add_argument('--pin-root', action='append', default=[], metavar='NAME=SHA256',
                   help='bind a root (e.g. the loop cycle\'s uncommitted data) to the sha256 of its seal')
    g.add_argument('--require-all-rows', action='store_true',
                   help='refuse any sample, cap, stride or dedup; prove every row used exactly once per epoch')
    g.add_argument('--stride', type=int, default=1, help='training-time stride on fit rows: turn %% k == offset')
    g.add_argument('--stride-offset', type=int, default=0)
    g.add_argument('--dedup', action='store_true', help='drop exact duplicate fit rows (x bits and label)')
    g.add_argument('--buffer-rows', type=int, default=rs.DEFAULT_BUFFER_ROWS, help='fit rows held per group')
    g.add_argument('--stream-groups', type=int, default=None, help='K groups (default from --buffer-rows)')
    g.add_argument('--no-group-shuffle', action='store_true', help='canonical contiguous groups (parity tests)')
    g.add_argument('--read-workers', type=int, default=4, help='shards inflated ahead in threads')
    g.add_argument('--view-workers', type=int, default=0,
                   help='processes that read and rebuild v3 rows from ctx (compute-bound; 0: in the read threads)')
    g.add_argument('--prefetch', action='store_true', help='load the next group while the current one trains')
    g.add_argument('--save-groups', type=int, default=0, help='write resume.pt after every N groups (0: never)')
    g.add_argument('--max-shards', type=int, default=None, help='smoke only (per root)')
