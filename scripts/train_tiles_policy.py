"""Train a production tiles value net with an added plan-ranking (policy) head (experiments/tiles-policy-head.json).

Two arms share one recipe and differ only in the trunk: ``t12s`` (Release 14's value) and ``t15c`` (Release 15's).
The network is that tile-token transformer (``arch_bakeoff.make_net('tiles')``, same features, the trunk's own
standardization), warm-started from the arm's pinned checkpoint (``arm_reference``), plus a ranking head on the same pooled global
token (``norm`` output): Linear(d, d), GELU, Linear(d, 1). The value head and its objective are unchanged.

Ranking data are the S0 bulk ``afterstates.npz`` rows (scripts/s0_recorder.py ``--afterstates``): the encoder rows
the released t12s scored for every plan of every contested searched Release 13 decision. A plan's score is the
weight-averaged head output over its rows (one row; or one per non-winning card of a development purchase, weighted
by the deck prior). A first move's logit is the logsumexp of its plans' scores (the prior slot ranks first moves:
``joint_rank.adjust``). The ranking loss is cross-entropy over the decision's distinct plan first moves to the
first move of the search's final choice (hard label; ``chosen`` in the sidecar). Decisions whose choice wins at
once are dropped (an infinite score needs no prior).

Joint loss per step: BCE(value batch) + lambda * CE(rank batch). With lambda = 0 the trunk and value head take
exactly the value_arms step (tests/test_tiles_policy_head.py).

Before any training, the S0 input is validated against the S0 bulk declaration and sealed once (read-only on the
shards); training and the DEV bar refuse an unsealed root and re-validate every shard against the index:

    train_tiles_policy.py --s0 runs/s0-bulk --validate-only --write-index runs/s0-bulk/index.json
    train_tiles_policy.py --config experiments/tiles-policy-head.json --arm t12s --runs runs --s0 runs/s0-bulk \\
        --out runs/tiles-policy-head-v1 --device mps
"""
import argparse
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arch_bakeoff as ab  # noqa: E402
import value_arms as va  # noqa: E402
from artifact_guard import producer_provenance as provenance, publish  # noqa: E402
from train_value_v2 import make_optimizer, symmetry_index  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DECL = ROOT / 'experiments' / 'tiles-policy-head.json'
S0_DECL = ROOT / 'experiments' / 's0-bulk.json'
S0_PRODUCER = '15967f440e01811d4d13dd897f0e6135816b0d79'  # Codex PASS on #445 for the S0 recorder/bulk producer
S0_SCHEMA = 'catan-s0-search-sidecar-v1'
S0_WIDTH = 1324
FILL_CHUNK = 8192  # rows per staging copy in load_rank
MPS_CAP_GIB = 24  # safety net only: ~3x the measured ~8-9 GB MPS working set of a 4,096 + ~4,100 row step


# ------------------------------------------------------------------------------------------------ model
def make_policy_net(torch, size=None):
    """The t12s tiles value net (``.value``, state-dict compatible with value_arms checkpoints) plus ``.rank``."""
    nn = torch.nn

    class PolicyTiles(nn.Module):
        def __init__(self):
            super().__init__()
            self.value = ab.make_net(torch, 'tiles', ab.layout(), size=size)
            d = self.value.norm.normalized_shape[0]
            self.rank = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
            self._pooled = None
            self.value.norm.register_forward_hook(lambda _m, _i, out: setattr(self, '_pooled', out))

        def forward(self, x):
            """(value logit, rank score) per row; one trunk pass."""
            v = self.value(x)
            r = self.rank(self._pooled).squeeze(-1)
            self._pooled = None
            return v, r

    return PolicyTiles()


# ------------------------------------------------------------------------------------------------ ranking loss
def menu_logits(torch, scores, weight, row_plan, plan_group, n_groups):
    """First-move logits: plan score = weighted mean of its rows' scores; group logit = logsumexp of its plans."""
    n_plans = len(plan_group)
    num = torch.zeros(n_plans, dtype=scores.dtype, device=scores.device).index_add(0, row_plan, scores * weight)
    den = torch.zeros(n_plans, dtype=scores.dtype, device=scores.device).index_add(0, row_plan, weight)
    plan = num / den
    peak = torch.full((n_groups,), -torch.inf, dtype=plan.dtype, device=plan.device)
    peak = peak.scatter_reduce(0, plan_group, plan, reduce='amax').detach()
    acc = torch.zeros(n_groups, dtype=plan.dtype, device=plan.device).index_add(0, plan_group, (plan - peak[plan_group]).exp())
    return acc.log() + peak


def menu_ce(torch, group_logits, group_decision, target_group, n_decisions):
    """Mean over decisions of -log softmax(first-move logits)[target]."""
    peak = torch.full((n_decisions,), -torch.inf, dtype=group_logits.dtype, device=group_logits.device)
    peak = peak.scatter_reduce(0, group_decision, group_logits, reduce='amax').detach()
    acc = torch.zeros(n_decisions, dtype=group_logits.dtype, device=group_logits.device)
    acc = acc.index_add(0, group_decision, (group_logits - peak[group_decision]).exp())
    return (acc.log() + peak - group_logits[target_group]).mean()


# ------------------------------------------------------------------------------------------------ data
def shard_dirs(s0_root, role):
    return sorted(p.parent for p in (Path(s0_root) / role).glob('*/manifest.json'))


# ------------------------------------------------------------------------------------------------ sealed S0 input
def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()


def checked_bytes(path, sha256):
    """The bytes of ``path``, refused unless they hash to ``sha256`` (what is hashed is what is used)."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f'{path}: sha256 differs from the manifest')
    return raw


def shard_block(s0cfg, role, k):
    """(start, count) of shard ``k`` of ``role`` under the S0 bulk declaration (s0_recorder.shard_range)."""
    start, count = s0cfg['split'][role]
    size = s0cfg['shard_games']
    return start + k * size, min(size, count - k * size)


def check_manifest(d, role, k, s0cfg, producer=S0_PRODUCER):
    """The manifest of shard ``k`` of ``role``, refused unless it is a sealed S0 afterstates shard of ``producer``
    covering exactly its declared seed block with every artifact hash matching. Returns (manifest, sha256)."""
    raw = (Path(d) / 'manifest.json').read_bytes()
    m = json.loads(raw)
    start, count = shard_block(s0cfg, role, k)
    ident = m.get('bot_identity') or {}
    want = {
        'schema': (m.get('schema'), S0_SCHEMA),
        'producer': (m.get('revision'), {'head': producer, 'dirty': False}),
        'config': (m.get('config'), s0cfg),
        'backend': (m.get('backend'), 'cython'),
        'policy': (m.get('policy'), s0cfg['policy']),
        'role': (m.get('shard'), {'role': role, 'index': k, 'shard_games': s0cfg['shard_games']}),
        'seed_split': (m.get('seed_split'), {role: [start, count]}),
        'seeds': ([g.get('seed') for g in m.get('games', [])], list(range(start, start + count))),
        'truncated': ((m.get('truncated'), any(g.get('truncated') or g.get('winner') is None for g in m.get('games', []))),
                      (0, False)),
        'rotation': (m.get('rotation'), 0),
        'tiles': ((m.get('tiles_dtype'), m.get('tiles_accel'), set((ident.get('net_dtypes') or {}).values())),
                  ('float32', True, {'float32'})),
        'afterstates': ({k2: (m.get('afterstates') or {}).get(k2) for k2 in ('path', 'width', 'dtype')},
                        {'path': 'afterstates.npz', 'width': S0_WIDTH, 'dtype': 'float16'}),
    }
    bad = [name for name, (got, exp) in want.items() if got != exp]
    if bad:
        raise ValueError(f'{d}: not a sealed S0 {role} shard {k} of producer {producer[:12]}: {", ".join(bad)}')
    for part in ('replay', 'sidecar', 'afterstates'):
        if file_sha256(Path(d) / m[part]['path']) != m[part]['sha256']:
            raise ValueError(f'{d}: {m[part]["path"]} sha256 differs from the manifest')
    return m, hashlib.sha256(raw).hexdigest()


def validate_s0(s0_root, role, index=None, s0cfg=None, producer=S0_PRODUCER):
    """Fail closed unless ``<s0_root>/<role>`` is exactly the declared shard set of the S0 bulk producer.

    Every shard dir ``NNN`` for k < shards[role] exists and nothing else does; each manifest passes
    ``check_manifest`` (producer, role, shard index, seed block, hashes); the shards' seeds are unique and tile the
    role's declared block; all shards share one bot identity and one Tiles kernel. With ``index`` (the sealed
    ``index.json``) its producer and per-shard (dir, manifest sha256, role, start, count) must equal what is on disk.
    Returns the index entries [{dir, manifest_sha256, role, start, count}] in shard order."""
    s0cfg = s0cfg if s0cfg is not None else json.loads(S0_DECL.read_text())
    root = Path(s0_root)
    if role not in s0cfg['shard_roles']:
        raise ValueError(f'{role} is not a produced S0 role')
    n = s0cfg['shards'][role]
    names = {f'{k:03d}' for k in range(n)}
    found = {p.name for p in (root / role).iterdir()} if (root / role).is_dir() else set()
    if found != names:
        raise ValueError(f'{root / role}: expected exactly {n} shard dirs; missing {sorted(names - found)[:8]}, '
                         f'unexpected {sorted(found - names)[:8]}')
    entries, seeds, identities, kernels = [], Counter(), set(), set()
    for k in range(n):
        d = root / role / f'{k:03d}'
        m, digest = check_manifest(d, role, k, s0cfg, producer)
        seeds.update(g['seed'] for g in m['games'])
        identities.add(json.dumps(m['bot_identity'], sort_keys=True))
        kernels.add(json.dumps(m['tiles_kernel'], sort_keys=True))
        (start, count), = m['seed_split'].values()
        entries.append({'dir': f'{role}/{k:03d}', 'manifest_sha256': digest, 'role': role, 'start': start, 'count': count})
    start, count = s0cfg['split'][role]
    if any(c > 1 for c in seeds.values()) or set(seeds) != set(range(start, start + count)):
        raise ValueError(f'{role}: shard seeds are duplicated or do not tile [{start}, {count}]')
    if len(identities) != 1 or len(kernels) != 1:
        raise ValueError(f'{role}: shards disagree on bot identity or Tiles kernel')
    if index is not None:
        if index.get('producer') != producer:
            raise ValueError('sealed index names another producer')
        sealed = [e for e in index.get('shards', []) if e.get('role') == role]
        if sealed != entries:
            raise ValueError(f'{role}: shards on disk differ from the sealed index')
    return entries


def load_index(s0_root, path=None):
    """The sealed S0 index (``<s0_root>/index.json`` unless ``path``); refused if absent."""
    path = Path(path) if path else Path(s0_root) / 'index.json'
    if not path.is_file():
        raise ValueError(f'{path}: no sealed S0 index (train_tiles_policy.py --validate-only --write-index)')
    return json.loads(path.read_text()), file_sha256(path)


def sealed_dirs(s0_root, role, index):
    return [Path(s0_root) / e['dir'] for e in validate_s0(s0_root, role, index)]


class _MemFile(io.RawIOBase):
    """A read-only seekable file over a memoryview (no copy), for zipfile's directory and the npy headers."""

    def __init__(self, mv):
        self.mv, self.pos = mv, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = (off, self.pos + off, len(self.mv) + off)[whence]
        return self.pos

    def readinto(self, b):
        n = max(0, min(len(b), len(self.mv) - self.pos))
        b[:n] = self.mv[self.pos:self.pos + n]
        self.pos += n
        return n


class ShardReader:
    """Reads stored (uncompressed) ``afterstates.npz`` files into one reusable buffer sized for the largest shard.

    The file's bytes are hashed in the buffer before any array is made (what is hashed is what is used), and the
    arrays are zero-copy views on that buffer: values are exactly what ``np.load`` returns, but no per-shard
    allocation is made, so the allocator does not accumulate freed shard-sized blocks across 288 shards (measured on
    the Mini: +~0.15 GB footprint per shard otherwise). Views are valid only until the next ``read``; callers copy."""

    def __init__(self, paths):
        self.buf = bytearray(max([Path(p).stat().st_size for p in paths], default=0))

    def read(self, path, sha256, keys):
        n = Path(path).stat().st_size
        if n > len(self.buf):
            self.buf = bytearray(n)
        mv = memoryview(self.buf)[:n]
        with open(path, 'rb') as f:
            if f.readinto(mv) != n or f.read(1):
                raise ValueError(f'{path}: changed while reading')
        if hashlib.sha256(mv).hexdigest() != sha256:
            raise ValueError(f'{path}: sha256 differs from the manifest')
        out = {}
        with zipfile.ZipFile(_MemFile(mv)) as z:
            for key in keys:
                info = z.getinfo(f'{key}.npy')
                if info.compress_type != zipfile.ZIP_STORED:
                    raise ValueError(f'{path}: {key} is compressed (S0 afterstates are stored)')
                head = mv[info.header_offset:info.header_offset + 30]
                if bytes(head[:4]) != b'PK\x03\x04':
                    raise ValueError(f'{path}: bad zip member header for {key}')
                start = info.header_offset + 30 + int.from_bytes(head[26:28], 'little') + int.from_bytes(head[28:30], 'little')
                f = _MemFile(mv[start:start + info.file_size])
                version = np.lib.format.read_magic(f)
                shape, fortran, dtype = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                                         else np.lib.format.read_array_header_2_0)(f)
                count = int(np.prod(shape, dtype=np.int64))
                if fortran or dtype.hasobject or f.tell() + count * dtype.itemsize != info.file_size:
                    raise ValueError(f'{path}: unexpected npy layout for {key}')
                arr = np.frombuffer(self.buf, dtype, count, start + f.tell()).reshape(shape)
                arr.flags.writeable = False
                out[key] = arr
        return out


def load_rank(dirs, seeds=None, storage='float16', featurize=None):
    """Ranking arrays over the contested decisions of S0 shard dirs (optionally only ``seeds``).

    Returns dict with row arrays ``x`` (float16), ``weight``, ``row_plan``; plan array ``plan_group``; group arrays
    ``group_decision``, ``group_move`` (menu index), ``group_prior`` (Release 13's 158k log prior at that move);
    decision arrays ``target_group``, ``game``, ``decision_index``, ``row_start``/``row_stop`` (rows are contiguous
    per decision) and ``plan_start``/``plan_stop``, ``group_start``/``group_stop``.

    Index arrays are built per shard and kept as numpy arrays (no corpus-length Python lists). With ``storage``
    ``compact-u8f16`` the rows are held as ``value_arms.CompactRows`` (#455): a column is uint8 only if every kept
    row of every shard holds a whole number in [0, 255] that is not -0.0; indexing returns the float16 rows bit for
    bit and the fill re-checks every uint8 cell, so batches are identical to the float16 path.

    ``featurize`` (frozen trunk, experiments/t15c-frozen-head.json): a function from a float16 row block to a float32
    feature block; ``x`` then holds the features (one row per afterstate, same order) and the raw rows are never kept
    beyond one shard's staging block."""
    va.storage_of({'storage': storage})
    compact = storage == 'compact-u8f16'
    if featurize is not None and compact:
        raise ValueError('featurize reads the float16 rows; it takes no compact storage')
    names = ('weight', 'row_plan', 'plan_group', 'group_decision', 'group_move', 'group_prior', 'target_group',
             'game', 'decision_index', 'row_len', 'plan_len', 'group_len')
    dtypes = dict.fromkeys(names, np.int64) | {'weight': np.float32, 'group_prior': np.float64}
    parts, picks, integer = {k: [] for k in names}, [], None
    n_rows = n_plans = n_groups = n_dec = 0
    seen_dirs, seen_seeds, sums = set(), set(), {}
    dirs = [Path(d) for d in dirs]
    reader = ShardReader([d / 'afterstates.npz' for d in dirs if (d / 'afterstates.npz').is_file()])
    for d in dirs:
        if d.resolve() in seen_dirs:
            raise ValueError(f'{d}: shard supplied twice')
        seen_dirs.add(d.resolve())
        manifest = json.loads((d / 'manifest.json').read_text())
        if not manifest.get('afterstates'):
            raise ValueError(f'{d}: shard recorded without --afterstates')
        own = [g['seed'] for g in manifest.get('games', [])]
        if not own or len(set(own)) != len(own) or seen_seeds.intersection(own):
            raise ValueError(f'{d}: shard seeds are empty or duplicate another shard')
        seen_seeds.update(own)
        own = set(own)
        sums[d] = manifest['afterstates']['sha256']
        text = checked_bytes(d / manifest['sidecar']['path'], manifest['sidecar']['sha256']).decode()
        rows = {}
        for r in map(json.loads, text.splitlines()):
            key = (r['seed'], r['decision_index'])
            if r['seed'] not in own or key in rows:
                raise ValueError(f'{d}: sidecar row {key} is outside the shard or duplicated')
            rows[key] = r
        del text
        arr = reader.read(d / 'afterstates.npz', sums[d], ('game', 'decision', 'plan', 'weight') + (('x',) if compact else ()))
        if len(arr['game']) != manifest['afterstates']['rows']:
            raise ValueError(f'{d}: afterstates rows differ from the manifest')
        if not set(np.unique(arr['game']).tolist()) <= own:
            raise ValueError(f'{d}: afterstate rows outside the shard seeds')
        keys = np.stack([arr['game'], arr['decision']], 1)
        cuts = np.flatnonzero(np.any(keys[1:] != keys[:-1], 1)) + 1
        local = {k: [] for k in names if k != 'weight'}
        keep = []
        for lo, hi in zip(np.r_[0, cuts], np.r_[cuts, len(keys)]):
            seed, di = int(keys[lo, 0]), int(keys[lo, 1])
            if seeds is not None and seed not in seeds:
                continue
            r = rows[seed, di]
            if r['chosen'] is None or r['plans'][r['chosen']]['raw'] == 'inf':
                continue
            plans = arr['plan'][lo:hi].astype(np.int64)
            present = np.unique(plans)
            moves = list(dict.fromkeys(r['plans'][p]['first_move'] for p in present.tolist()))
            if len(moves) < 2 or r['plans'][r['chosen']]['first_move'] not in moves:
                continue
            gid = {m: n_groups + i for i, m in enumerate(moves)}
            keep.append((lo, hi))
            local['row_plan'].append(n_plans + np.searchsorted(present, plans))
            local['plan_group'].append([gid[r['plans'][p]['first_move']] for p in present.tolist()])
            local['group_decision'].append([n_dec] * len(moves))
            local['group_move'].append(moves)
            local['group_prior'].append([next(float(p['log_prior']) for p in r['plans'] if p['first_move'] == m)
                                         for m in moves])
            local['target_group'].append([gid[r['plans'][r['chosen']]['first_move']]])
            local['game'].append([seed])
            local['decision_index'].append([di])
            local['row_len'].append([hi - lo])
            local['plan_len'].append([len(present)])
            local['group_len'].append([len(moves)])
            n_rows += hi - lo
            n_plans += len(present)
            n_groups += len(moves)
            n_dec += 1
        del rows
        if not keep:
            continue
        idx = np.concatenate([np.arange(lo, hi) for lo, hi in keep])
        picks.append((d, idx))
        parts['weight'].append(arr['weight'][idx])
        for k, v in local.items():  # one shard's Python objects at a time, then compact arrays
            parts[k].append(np.concatenate([np.asarray(e, dtypes[k]) for e in v]))
        if compact:
            for lo in range(0, len(idx), FILL_CHUNK):
                mask = va.integer_columns(arr['x'][idx[lo:lo + FILL_CHUNK]])
                integer = mask if integer is None else integer & mask
        del arr, local, keep
    if not n_dec:
        raise ValueError('no contested decisions')
    out = {k: np.concatenate(v).astype(dtypes[k], copy=False) for k, v in parts.items()}
    del parts
    x, at = None, 0
    block = None
    for d, idx in picks:  # one preallocated array: never two copies of the rank rows (Ultra RAM)
        xs = reader.read(d / 'afterstates.npz', sums[d], ('x',))['x']
        if featurize is not None:
            for lo in range(0, len(idx), FILL_CHUNK):
                f = featurize(np.take(xs, idx[lo:lo + FILL_CHUNK], axis=0))
                if x is None:
                    x = np.empty((n_rows, f.shape[1]), np.float32)
                x[at:at + len(f)] = f
                at += len(f)
            del xs
            continue
        if x is None:
            x = va.CompactRows(n_rows, integer) if compact else np.empty((n_rows, xs.shape[1]), xs.dtype)
            block = np.empty((FILL_CHUNK, xs.shape[1]), xs.dtype)  # one fixed staging block, reused
        for lo in range(0, len(idx), FILL_CHUNK):  # mode='clip': unbuffered; every index is in range by construction
            part = idx[lo:lo + FILL_CHUNK]
            if compact:
                x.put(at, np.take(xs, part, axis=0, out=block[:len(part)], mode='clip'))
            else:
                np.take(xs, part, axis=0, out=x[at:at + len(part)], mode='clip')
            at += len(part)
        del xs
    if compact:
        x.split = va.storage_record(x, {'s0_train': integer})
    spans = {}
    for k in ('row', 'plan', 'group'):  # rows, plans and groups are contiguous per decision, in decision order
        n = out.pop(f'{k}_len')
        spans[f'{k}_stop'] = np.cumsum(n)
        spans[f'{k}_start'] = spans[f'{k}_stop'] - n
    return {'x': x, 'weight': out['weight'], 'row_plan': out['row_plan'], 'plan_group': out['plan_group'],
            'group_decision': out['group_decision'], 'group_move': out['group_move'],
            'group_prior': out['group_prior'], 'target_group': out['target_group'], 'game': out['game'],
            'decision_index': out['decision_index'],
            **{f'{k}_{e}': spans[f'{k}_{e}'] for k in ('row', 'plan', 'group') for e in ('start', 'stop')}}


def rank_batch(rank, decisions):
    """Local index arrays for a set of decisions (row order preserved): (rows, weight, row_plan, plan_group,
    group_decision, target_group, n_groups).

    A local index is the position of a global plan/group/decision id in the batch's sorted id array
    (``np.searchsorted``); the ids looked up all belong to the batch, so this equals the corpus-sized -1-filled maps
    it replaces (tests/test_tiles_policy_head.py) without allocating them every step."""
    decisions = np.sort(np.asarray(decisions, np.int64))
    rows = np.concatenate([np.arange(a, b) for a, b in zip(rank['row_start'][decisions], rank['row_stop'][decisions])])
    plans = np.concatenate([np.arange(a, b) for a, b in zip(rank['plan_start'][decisions], rank['plan_stop'][decisions])])
    groups = np.concatenate([np.arange(a, b) for a, b in zip(rank['group_start'][decisions], rank['group_stop'][decisions])])
    return (rows, rank['weight'][rows], np.searchsorted(plans, rank['row_plan'][rows]),
            np.searchsorted(groups, rank['plan_group'][plans]), np.searchsorted(decisions, rank['group_decision'][groups]),
            np.searchsorted(groups, rank['target_group'][decisions]), len(groups))


def release_mps_cache(torch, device):
    """Return the MPS allocator's cached free buffers to the system (no effect on any value computed).

    Rank batches have a different row count every step, so the MPS caching allocator kept a new set of buffers per
    shape and its cache grew ~0.25 GB per step until the 2026-12-14 Ultra run hit MPS OOM (other allocations
    120 GiB). Emptying it before each rank forward bounds the cache to one step's working set."""
    if getattr(device, 'type', None) == 'mps':
        torch.mps.empty_cache()


def rank_forward(torch, net, rank, decisions, mean, sd, device, perms=None, gen=None):
    """(first-move logits, local group_decision, local target_group, n_decisions) for ``decisions``."""
    release_mps_cache(torch, device)
    rows, w, rp, pg, gd, tg, ng = rank_batch(rank, decisions)
    xb = ab.to_batch(torch, rank['x'], rows, mean, sd, device)
    if perms is not None:
        pick = torch.randint(0, len(perms), (len(rows),), generator=gen).to(device)
        xb = torch.gather(xb, 1, perms[pick])
    _, scores = net(xb)
    t = {k: torch.from_numpy(v).to(device) for k, v in (('w', w), ('rp', rp), ('pg', pg), ('gd', gd), ('tg', tg))}
    logits = menu_logits(torch, scores, t['w'].to(scores.dtype), t['rp'], t['pg'], ng)
    return logits, t['gd'], t['tg'], len(decisions)


def joint_loss(torch, net, xb, yb, wb, lam, rank_inputs=None):
    """BCE on the value batch (value_arms' weighted form) + lam * menu CE on the rank batch."""
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    v, _ = net(xb)
    loss = (bce(v, yb, reduction='none') * wb).sum() / wb.sum()
    rank_loss = None
    if rank_inputs is not None and lam:
        logits, gd, tg, nd = rank_inputs()
        rank_loss = menu_ce(torch, logits, gd, tg, nd)
        loss = loss + lam * rank_loss
    return loss, rank_loss


# ------------------------------------------------------------------------------------------------ train
def arm_reference(cfg, arm):
    """The pinned trunk an arm warm-starts from: ``cfg[arms[arm].init_from]`` ({pt, pt_sha256, ...})."""
    key = cfg['arms'][arm].get('init_from')
    if key not in ('reference', 'reference_t15c') or key not in cfg:
        raise ValueError(f'{arm}: init_from {key!r} is not a declared reference')
    return cfg[key]


def split_seeds(cfg, role):
    start, count = cfg['data']['s0_split'][role]
    return range(start, start + count)


def train(args, cfg):
    import torch
    common, spec = va.arm_spec(cfg, args.arm)
    rcfg = cfg['rank']
    epochs = args.epochs or common['epochs']
    torch.manual_seed(common['seed'])
    device = ab.device_of(torch, args.device)
    if device.type == 'mps' and 'PYTORCH_MPS_HIGH_WATERMARK_RATIO' not in os.environ:
        # cap the MPS pool (the allocator frees its cache before refusing); the fix is release_mps_cache
        torch.mps.set_per_process_memory_fraction(min(1.7, MPS_CAP_GIB * 2 ** 30 / torch.mps.recommended_max_memory()))
    roots = va.check_roots(cfg, args.runs, spec['data'])
    (x, y, _phase, weight, val, select), ident = va.load(cfg, spec, roots, args.max_rows, common['seed'])
    fit_rows, val_rows = np.flatnonzero(~val), np.flatnonzero(val & select)
    train_seeds = split_seeds(cfg, 'train')
    hold = set(range(train_seeds.stop - rcfg['validation_games'], train_seeds.stop))
    index, index_sha = load_index(args.s0, args.index)
    dirs = sealed_dirs(args.s0, 'train', index)  # all 288 sealed TRAIN shards, even for a smoke
    if args.max_shards:
        dirs = dirs[:args.max_shards]
    storage = va.storage_of(cfg)  # declared row layout for both the value and the rank rows; batches are identical
    rank = load_rank(dirs, seeds=set(train_seeds), storage=storage)
    rank_val = np.flatnonzero(np.isin(rank['game'], list(hold)))
    rank_fit = np.flatnonzero(~np.isin(rank['game'], list(hold)))
    if not len(fit_rows) or not len(val_rows) or not len(rank_fit) or not len(rank_val):
        raise ValueError('empty fit or validation rows')
    ref_decl = arm_reference(cfg, args.arm)
    ref_path = Path(args.runs) / ref_decl['pt']
    if va.sha256(ref_path) != ref_decl['pt_sha256']:
        raise ValueError(f'reference checkpoint differs from the declared {ref_decl["pt"]}')
    reference = torch.load(ref_path, weights_only=False, map_location='cpu')
    net = make_policy_net(torch, reference.get('size'))
    net.value.load_state_dict(reference['state'])
    mean, sd = reference['mean'], reference['sd']
    net = net.to(device)
    perms_cpu = symmetry_index(torch)
    perms, dmean, dsd = perms_cpu.to(device), mean.to(device), sd.to(device)
    batch, lam = common['batch'], float(rcfg['lambda'])
    per_epoch = (len(fit_rows) + batch - 1) // batch
    rank_per_step = max(1, -(-len(rank_fit) // per_epoch))  # one pass over the rank decisions per value epoch
    opt, sched = make_optimizer(torch, net, common, epochs * per_epoch)
    gen = torch.Generator().manual_seed(common['seed'])
    yt, wt = (torch.from_numpy(a.astype(np.float32)) for a in (y, weight))
    yv = y[val_rows].astype(np.float64)
    params = sum(p.numel() for p in net.parameters())
    print(json.dumps({'arm': args.arm, 'device': str(device), 'params': params, 'fit_rows': len(fit_rows),
                      'rank_fit_decisions': len(rank_fit), 'rank_val_decisions': len(rank_val),
                      'rank_rows': len(rank['x']), 'rank_per_step': rank_per_step, 'lambda': lam,
                      'epochs': epochs, 'storage': storage}), flush=True)
    best, history, started = None, [], time.monotonic()
    for epoch in range(epochs):
        net.train()
        sums = np.zeros(3)
        rank_order = rank_fit[torch.randperm(len(rank_fit), generator=gen).numpy()]
        for step, idx in enumerate(torch.randperm(len(fit_rows), generator=gen).split(batch)):
            rows = np.sort(fit_rows[idx.numpy()])
            xb = ab.to_batch(torch, x, rows, dmean, dsd, device)
            pick = torch.randint(0, len(perms_cpu), (len(rows),), generator=gen).to(device)
            xb = torch.gather(xb, 1, perms[pick])
            rt = torch.from_numpy(rows)
            chunk = rank_order[step * rank_per_step:(step + 1) * rank_per_step]
            inputs = (lambda c=chunk: rank_forward(torch, net, rank, c, dmean, dsd, device, perms, gen)) if len(chunk) else None
            loss, rank_loss = joint_loss(torch, net, xb, yt[rt].to(device), wt[rt].to(device), lam, inputs)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            sums += [loss.item(), 0. if rank_loss is None else rank_loss.item(), 1]
        p, _ = ab.score(torch, net.value, 'tiles', x, val_rows, dmean, dsd, device)
        rv = rank_metrics(torch, net, rank, rank_val, dmean, dsd, device)
        entry = {'epoch': epoch, 'train_loss': sums[0] / sums[2], 'train_rank_ce': sums[1] / sums[2],
                 'val_bce': ab.log_loss(p, yv), 'val_auc': ab.fast_auc(p, yv), 'val_rank_ce': rv['ce'],
                 'val_rank_top1': rv['top1'], 'seconds': time.monotonic() - started}
        entry['val_objective'] = entry['val_bce'] + lam * entry['val_rank_ce']
        history.append(entry)
        print(json.dumps(entry), flush=True)
        if best is None or entry['val_objective'] < best[0]:
            best = (entry['val_objective'], epoch, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
    smoke = bool(args.max_rows or args.epochs or args.max_shards)
    state = best[2]
    path = args.out / f'{args.arm}.pt'
    args.out.mkdir(parents=True, exist_ok=True)
    blob = {'arm': 'tiles', 'value_arm': args.arm, 'state': {k[6:]: v for k, v in state.items() if k.startswith('value.')},
            'rank_state': {k[5:]: v for k, v in state.items() if k.startswith('rank.')}, 'mean': mean, 'sd': sd,
            'size': reference.get('size'), 'epoch': best[1], 'val_objective': best[0], 'config': cfg, 'train': ident,
            'rank_train': {'dirs': [str(d) for d in dirs], 'manifest_sha256': [va.sha256(d / 'manifest.json') for d in dirs],
                           'index_sha256': index_sha, 'producer': S0_PRODUCER,
                           'decisions': int(len(rank_fit)), 'validation_decisions': int(len(rank_val))},
            'params': params, 'smoke': smoke, 'init_from_sha256': ref_decl['pt_sha256'],
            'peak_rss_bytes': va.peak_rss(), 'provenance': provenance()}
    publish(path, lambda tmp: torch.save(blob, tmp))
    return {'arm': args.arm, 'chosen_epoch': best[1], 'history': history, 'params': params, 'device': str(device),
            'smoke': smoke, 'model_sha256': va.sha256(path), 'seconds': time.monotonic() - started,
            'peak_rss_bytes': va.peak_rss(), 'provenance': provenance(),
            **({'storage': {'value': x.split, 'rank': rank['x'].split}} if storage == 'compact-u8f16' else {})}


# ------------------------------------------------------------------------------------------------ frozen trunk
def trunk_features(torch, net, mean, sd, device, chunk=FILL_CHUNK):
    """``featurize`` for load_rank: the frozen trunk's pooled token (``value.norm`` output) per raw row, eval mode."""
    def featurize(rows):
        with torch.no_grad():
            # rows move to ``device`` first, then standardize there: ``mean``/``sd`` are on ``device`` (as the trainer
            # passes them), so every operand of the subtraction shares one device (Codex HOLD #485 on MPS)
            xb = (torch.as_tensor(np.asarray(rows, np.float32)).to(device) - mean) / sd
            net.value(xb)   # the hook stores the pooled token on net._pooled
            out = net._pooled.float().cpu().numpy()
            net._pooled = None
        return out
    return featurize


def value_probe(torch, value_net, rows, mean, sd):
    """Value logits of ``rows`` on CPU float32 (eval); the bit-identity witness of the frozen trunk."""
    with torch.no_grad():
        return value_net.cpu().eval()((torch.as_tensor(np.asarray(rows, np.float32)) - mean) / sd).clone()


def frozen_metrics(torch, head, rank, decisions, device, chunk=4096):
    """Mean CE and top-1 of the head (on cached trunk features) vs the search's choice over ``decisions``."""
    ce = hit = 0.
    head.eval()
    with torch.no_grad():
        for lo in range(0, len(decisions), chunk):
            logits, gd, tg, nd = frozen_forward(torch, head, rank, decisions[lo:lo + chunk], device)
            ce += float(menu_ce(torch, logits, gd, tg, nd)) * nd
            best = torch.full((nd,), -torch.inf, dtype=logits.dtype, device=logits.device)
            best = best.scatter_reduce(0, gd, logits, reduce='amax')
            hit += float((logits[tg] >= best).sum())
    head.train()
    return {'ce': ce / len(decisions), 'top1': hit / len(decisions)}


def frozen_forward(torch, head, rank, decisions, device):
    """``rank_forward`` on cached trunk features: the head alone, no trunk pass."""
    rows, w, rp, pg, gd, tg, ng = rank_batch(rank, decisions)
    scores = head(torch.from_numpy(rank['x'][rows]).to(device)).squeeze(-1)
    t = {k: torch.from_numpy(v).to(device) for k, v in (('w', w), ('rp', rp), ('pg', pg), ('gd', gd), ('tg', tg))}
    return menu_logits(torch, scores, t['w'].to(scores.dtype), t['rp'], t['pg'], ng), t['gd'], t['tg'], len(decisions)


def train_frozen(args, cfg):
    """Option A: train only the plan-ranking head on the FROZEN t15c trunk (experiments/t15c-frozen-head.json).

    The trunk runs once, in eval mode, over every S0 TRAIN afterstate row (identity orientation, the serving input) and
    its pooled token is cached; the head (the #445 architecture) trains on the cache with #445's optimizer, lr,
    schedule, epochs and rank batching. No value rows are loaded and no trunk or value-head parameter is in the
    optimizer; the checkpoint's value ``state`` is the reference's tensors, and value logits on probe rows are checked
    bit-identical (torch.equal) against the reference net before the checkpoint is published."""
    import torch
    spec = cfg['arms'][args.arm]
    if spec.get('trunk') != 'frozen':
        raise ValueError(f'{args.arm}: not a frozen-trunk arm')
    common = {**cfg['common'], **spec.get('common', {})}
    rcfg = cfg['rank']
    epochs = args.epochs or common['epochs']
    torch.manual_seed(common['seed'])
    device = ab.device_of(torch, args.device)
    ref_decl = arm_reference(cfg, args.arm)
    ref_path = Path(args.runs) / ref_decl['pt']
    if va.sha256(ref_path) != ref_decl['pt_sha256']:
        raise ValueError(f'reference checkpoint differs from the declared {ref_decl["pt"]}')
    reference = torch.load(ref_path, weights_only=False, map_location='cpu')
    net = make_policy_net(torch, reference.get('size'))
    net.value.load_state_dict(reference['state'])
    for p in net.value.parameters():
        p.requires_grad_(False)
    net = net.to(device).eval()
    mean, sd = reference['mean'].float(), reference['sd'].float()
    train_seeds = split_seeds(cfg, 'train')
    hold = set(range(train_seeds.stop - rcfg['validation_games'], train_seeds.stop))
    index, index_sha = load_index(args.s0, args.index)
    dirs = sealed_dirs(args.s0, 'train', index)
    if args.max_shards:
        dirs = dirs[:args.max_shards]
    started = time.monotonic()
    rank = load_rank(dirs, seeds=set(train_seeds), featurize=trunk_features(torch, net, mean.to(device), sd.to(device), device))
    feature_seconds = time.monotonic() - started
    probe_dir = dirs[0]
    probe_rows = ShardReader([probe_dir / 'afterstates.npz']).read(
        probe_dir / 'afterstates.npz', json.loads((probe_dir / 'manifest.json').read_text())['afterstates']['sha256'],
        ('x',))['x'][:rcfg['probe_rows']]
    before = value_probe(torch, make_ref_value(torch, reference), probe_rows, mean, sd)
    rank_val = np.flatnonzero(np.isin(rank['game'], list(hold)))
    rank_fit = np.flatnonzero(~np.isin(rank['game'], list(hold)))
    if not len(rank_fit) or not len(rank_val):
        raise ValueError('empty fit or validation decisions')
    per_epoch = int(rcfg['steps_per_epoch'])
    rank_per_step = max(1, -(-len(rank_fit) // per_epoch))
    head = net.rank.to(device).train()
    opt, sched = make_optimizer(torch, head, common, epochs * per_epoch)
    gen = torch.Generator().manual_seed(common['seed'])
    params = sum(p.numel() for p in head.parameters())
    print(json.dumps({'arm': args.arm, 'device': str(device), 'head_params': params, 'trunk': 'frozen',
                      'rank_fit_decisions': len(rank_fit), 'rank_val_decisions': len(rank_val),
                      'rank_rows': len(rank['x']), 'rank_per_step': rank_per_step, 'steps_per_epoch': per_epoch,
                      'epochs': epochs, 'feature_seconds': feature_seconds}), flush=True)
    best, history = None, []
    for epoch in range(epochs):
        sums = np.zeros(2)
        order = rank_fit[torch.randperm(len(rank_fit), generator=gen).numpy()]
        for step in range(per_epoch):
            chunk = order[step * rank_per_step:(step + 1) * rank_per_step]
            if not len(chunk):
                break
            loss = menu_ce(torch, *frozen_forward(torch, head, rank, chunk, device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            sums += [loss.item(), 1]
        rv = frozen_metrics(torch, head, rank, rank_val, device)
        entry = {'epoch': epoch, 'train_rank_ce': sums[0] / max(sums[1], 1), 'val_rank_ce': rv['ce'],
                 'val_rank_top1': rv['top1'], 'seconds': time.monotonic() - started}
        history.append(entry)
        print(json.dumps(entry), flush=True)
        if best is None or entry['val_rank_ce'] < best[0]:
            best = (entry['val_rank_ce'], epoch, {k: v.detach().cpu().clone() for k, v in head.state_dict().items()})
    state = {k: v.detach().cpu().clone() for k, v in net.value.state_dict().items()}   # the trunk the head trained on
    after = value_probe(torch, net.value, probe_rows, mean, sd)
    identical = set(state) == set(reference['state']) and all(torch.equal(state[k], reference['state'][k]) for k in reference['state']) and torch.equal(before, after)
    if not identical:
        raise ValueError('frozen trunk: value parameters or probe logits differ from the reference')
    smoke = bool(args.epochs or args.max_shards)
    path = args.out / f'{args.arm}.pt'
    args.out.mkdir(parents=True, exist_ok=True)
    blob = {'arm': 'tiles', 'value_arm': args.arm, 'state': state, 'rank_state': best[2], 'mean': reference['mean'],
            'sd': reference['sd'], 'size': reference.get('size'), 'epoch': best[1], 'val_objective': best[0],
            'config': cfg, 'trunk': 'frozen',
            'rank_train': {'dirs': [str(d) for d in dirs], 'manifest_sha256': [va.sha256(d / 'manifest.json') for d in dirs],
                           'index_sha256': index_sha, 'producer': S0_PRODUCER,
                           'decisions': int(len(rank_fit)), 'validation_decisions': int(len(rank_val))},
            'params': params, 'smoke': smoke, 'init_from_sha256': ref_decl['pt_sha256'],
            'peak_rss_bytes': va.peak_rss(), 'provenance': provenance()}
    publish(path, lambda tmp: torch.save(blob, tmp))
    return {'arm': args.arm, 'trunk': 'frozen', 'chosen_epoch': best[1], 'history': history, 'head_params': params,
            'device': str(device), 'smoke': smoke, 'model_sha256': va.sha256(path), 'seconds': time.monotonic() - started,
            'feature_seconds': feature_seconds, 'rank_per_step': rank_per_step, 'steps_per_epoch': per_epoch,
            'value_identity': {'parameters_equal': True, 'probe_rows': int(len(probe_rows)), 'probe_logits_equal': True,
                               'probe_sha256': hashlib.sha256(after.numpy().tobytes()).hexdigest()},
            'peak_rss_bytes': va.peak_rss(), 'provenance': provenance()}


def make_ref_value(torch, reference):
    net = make_policy_net(torch, reference.get('size'))
    net.value.load_state_dict(reference['state'])
    return net.value


def rank_metrics(torch, net, rank, decisions, mean, sd, device, chunk=2048):
    """Mean CE and top-1 of the head's first-move distribution vs the search's choice over ``decisions``."""
    net.eval()
    ce = hit = 0.
    with torch.no_grad():
        for lo in range(0, len(decisions), chunk):
            logits, gd, tg, nd = rank_forward(torch, net, rank, decisions[lo:lo + chunk], mean, sd, device)
            ce += float(menu_ce(torch, logits, gd, tg, nd)) * nd
            best = torch.full((nd,), -torch.inf, dtype=logits.dtype, device=logits.device)
            best = best.scatter_reduce(0, gd, logits, reduce='amax')
            hit += float((logits[tg] >= best).sum())
    net.train()
    return {'ce': ce / len(decisions), 'top1': hit / len(decisions)}


def validate_only(s0_root, cfg, index_path=None, write_index=None):
    """Validate every produced role against the declaration (and a sealed index when one exists); read-only unless
    ``write_index`` names a new file. Returns totals."""
    s0cfg = json.loads(S0_DECL.read_text())
    if {r: s0cfg['split'][r] for r in ('train', 'dev')} != cfg['data']['s0_split'] or s0cfg['shards'] != cfg['data']['s0_shards']:
        raise ValueError('tiles-policy-head data split differs from the S0 bulk declaration')
    path = Path(index_path) if index_path else Path(s0_root) / 'index.json'
    index = json.loads(path.read_text()) if path.is_file() else None
    entries, totals = [], {}
    for role in s0cfg['shard_roles']:
        got = validate_s0(s0_root, role, index, s0cfg)
        entries += got
        games = rows = afterstate_rows = searched = 0
        for e in got:
            m = json.loads((Path(s0_root) / e['dir'] / 'manifest.json').read_text())
            games += len(m['games'])
            rows += m['sidecar']['rows']
            afterstate_rows += m['afterstates']['rows']
            searched += sum(g['searched'] for g in m['games'])
        totals[role] = {'shards': len(got), 'games': games, 'sidecar_rows': rows, 'afterstate_rows': afterstate_rows,
                        'searched_decisions': searched, 'truncated': 0}
    if index is not None and len(index.get('shards', [])) != len(entries):
        raise ValueError('sealed index lists shards outside the produced roles')
    sealed = {'producer': S0_PRODUCER, 'declaration_sha256': file_sha256(S0_DECL), 'shards': entries}
    if write_index:
        with Path(write_index).open('x') as f:
            json.dump(sealed, f, indent=1)
    return {'valid': True, 'producer': S0_PRODUCER, 'index': str(path) if index is not None else None,
            'index_sha256': hashlib.sha256(json.dumps(sealed, indent=1).encode()).hexdigest(), 'totals': totals}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, default=DECL)
    parser.add_argument('--arm', default='t12s', help='t12s or t15c (experiments/tiles-policy-head.json arms)')
    parser.add_argument('--runs', type=Path)
    parser.add_argument('--s0', type=Path, required=True, help='S0 bulk root (runs/s0-bulk)')
    parser.add_argument('--index', type=Path, default=None, help='sealed S0 index (default <s0>/index.json)')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--validate-only', action='store_true',
                        help='validate every TRAIN and DEV shard (and the sealed index if present); no torch, no training')
    parser.add_argument('--write-index', type=Path, default=None,
                        help='with --validate-only: write the sealed index of the validated shards here (new file only)')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--max-rows', type=int, default=None, help='smoke only')
    parser.add_argument('--max-shards', type=int, default=None, help='smoke only')
    parser.add_argument('--epochs', type=int, default=None, help='smoke only')
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text())
    if args.validate_only:
        print(json.dumps(validate_only(args.s0, cfg, args.index, args.write_index)))
        return
    if args.runs is None or args.out is None:
        parser.error('--runs and --out are required for training')
    out = (train_frozen if cfg['arms'].get(args.arm, {}).get('trunk') == 'frozen' else train)(args, cfg)
    with (args.out / f'{args.arm}-train.json').open('x') as f:
        json.dump(out, f, indent=1, default=va.json_default)
    print(json.dumps({k: out[k] for k in ('chosen_epoch', 'model_sha256', 'seconds')}, default=va.json_default))


if __name__ == '__main__':
    main()
