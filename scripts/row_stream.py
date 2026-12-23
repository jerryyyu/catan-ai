"""Shard-streaming row access for value training: bounded memory, every row of every root, exactly-once proofs.

No torch here. ``value_stream.py`` (``value_arms.py --stream``) and ``value_stream_gate.py`` build on it.

Roots
    A *root* is a named training source from a value declaration's ``roots`` (or its ``new_root``). Its ``shards``
    is one sealed directory (``DONE.json``) or a list of sealed directories (*slices*: one per generation host, the
    ``claude/gen500k-search-rec`` two-host plan; also a ``MERGED.json`` whose ``slices`` names them). Each slice's
    inventory is its ``DONE.json`` ``shards`` map (producer-sealed roots: per-host slices hold only their own shards)
    or, for historical roots without that map, the shards its declaration implies (``train_value_v2.expected_shards``).
    Stems must be unique across the slices of a root and no npz digest may appear twice across all roots.

    A *host root* (``host`` in the root spec) is one host's independently sealed directory of a two-host declaration
    (``hosts.<host>.split``; ``onpolicy_rows`` specializes ``DONE.config.split`` per host and writes no merge): it is
    one directory with its own ``DONE.json``, whose ``host`` and identity host must name that host and whose config
    must equal the declaration's data keys with the split replaced by exactly ``hosts.<host>.split``. A host root
    trains only when its ``DONE.json`` digest is pinned (committed ``pin.done_sha256`` or ``--pin-root``). Two host
    roots of one declaration are two roots, so each keeps its own stems (``train-0000`` in both is fine; a stem twice
    within one root still refuses). Across all bound roots: no two roots may resolve to one directory, no npz digest
    may repeat and no two shards' seed blocks may overlap.

    A root is *pinned* by ``--pin-root NAME=SHA``: SHA is the sha256 of the root's seal (``DONE.json`` of a
    one-directory root, ``MERGED.json`` when present, else the sha256 of the comma-joined slice ``DONE.json``
    digests in listed order). That is how an uncommitted local root (a loop cycle's fresh data) is bound: by hash,
    recorded in the receipt, never by a committed file.

Rows
    ``read_shard`` verifies a shard before any row is used: the npz bytes against the sidecar and the slice seal,
    the sidecar's split and seed block, row count and game range (``train_value_v2.check_shard``). Malformed shards
    (missing arrays, unequal lengths, wrong width, non-finite features, rows outside the seed block) refuse.

Selection (fit rows; validation rows are never strided or deduplicated)
    * ``stride`` k (with ``offset`` o): keep fit rows whose ``turn`` % k == o. Needs a ``turn`` array (producer
      shards have one; historical reencode shards do not and refuse a stride above 1).
    * ``dedup``: drop a fit row whose (x bits, y) equals an earlier fit row's in canonical order (roots in arm
      order, slices in listed order, stems sorted, rows in stored order). The key is two independent 64-bit
      multiply-xorshift hashes of the row's float16 bits and label (128 bits; collision odds ~n^2/2^129).

Epoch plan and shuffle (documented contract; ``plan_epoch``)
    1. Shard-group shuffle: for epoch e, each root's shard list is permuted with ``Random(f'{seed}:{e}:{root}')``
       and dealt round-robin into K groups, so every group holds ~1/K of every root (stratified mix). The group
       order is permuted with ``Random(f'{seed}:{e}:groups')``. Inside a group, shards are concatenated in canonical
       order (the in-buffer shuffle randomizes anyway). K = ceil(selected rows / buffer_rows), at least 1.
    2. In-buffer shuffle: the trainer draws ``torch.randperm`` over the buffer's fit rows (the same generator call
       the in-RAM path makes over all fit rows), so with K = 1 and the group shuffle off (``group_shuffle=False``:
       canonical order) the stream reproduces the in-RAM path's batches, and therefore its loss, bit for bit.
    Mixing is weaker than a global permutation only across group boundaries: two rows of one shard are always in the
    same group, and rows of different shards meet in a batch only when dealt to the same group.

Exactly-once accounting (``Coverage``)
    Every fit row visited by a training batch is counted per shard. At the end of an epoch the counts must equal
    the plan's fit mask exactly (each selected fit row once, every other row zero); ``digest`` hashes, per root and
    shard in canonical order, the shard's npz digest and the packed bit mask of rows visited once. The receipt holds
    per-root ``rows_sealed / rows_validation / rows_fit / rows_stride_dropped / rows_dedup_dropped`` and the digest,
    and under ``require_all_rows`` asserts ``rows_fit + rows_validation == rows_sealed`` for every root.
"""
import hashlib
import io
import json
import math
from pathlib import Path
import random
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_value_v2 import ARRAYS, DATA_KEYS, check_shard, expected_shards  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUFFER_ROWS = 10_000_000   # ~22 GB of v3 compact rows (2,160 B) + validation + overhead: < 40 GB on Ultra
OPTIONAL = ('turn', 'seat', 'lineup', 'ctx', 'bot', 'final_vp', 'rank', 'target')   # bot on: value_stream only


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


# ------------------------------------------------------------------------------------------------ roots and pins
def root_slices(path):
    """(slice directories, seal digest, seal kind) for a root's ``shards`` entry (a path or a list of paths)."""
    if isinstance(path, (list, tuple)):
        dirs = [Path(p) for p in path]
        if not dirs or len({str(d.resolve()) for d in dirs}) != len(dirs):
            raise ValueError(f'root slices must be distinct and non-empty: {path}')
        return dirs, sha256_text(','.join(sha256_file(d / 'DONE.json') for d in dirs)), 'slices'
    path = Path(path)
    if (path / 'DONE.json').exists():
        return [path], sha256_file(path / 'DONE.json'), 'DONE.json'
    merged = path / 'MERGED.json'
    if merged.exists():
        doc = json.loads(merged.read_text())
        slices, sealed = doc.get('slices'), doc.get('done_sha256')
        if not isinstance(slices, list) or not slices or not all(isinstance(x, str) for x in slices):
            raise ValueError(f'{merged}: no slices listed')
        if len(set(slices)) != len(slices):
            raise ValueError(f'{merged}: a slice is listed twice')
        if not isinstance(sealed, dict) or set(sealed) != set(slices):
            raise ValueError(f'{merged}: done_sha256 must bind exactly every listed slice')
        dirs = [path / x if not Path(x).is_absolute() else Path(x) for x in slices]
        if len({str(d.resolve()) for d in dirs}) != len(dirs):
            raise ValueError(f'{merged}: two slice names point at one directory')
        for x, d in zip(slices, dirs):
            if not (d / 'DONE.json').is_file() or sha256_file(d / 'DONE.json') != sealed[x]:
                raise ValueError(f'{d}: DONE.json missing or differs from the digest MERGED.json binds')
        return dirs, sha256_file(merged), 'MERGED.json'
    raise ValueError(f'{path}: no DONE.json or MERGED.json (not a sealed root)')


def parse_pins(items):
    """``['NAME=SHA', ...]`` -> {NAME: SHA}; refuses duplicates and anything but 64 hex digits."""
    pins = {}
    for item in items or ():
        name, _, sha = item.partition('=')
        if not name or len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha) or name in pins:
            raise ValueError(f'--pin-root takes NAME=<64-hex sha256> once per root, not {item!r}')
        pins[name] = sha
    return pins


def declared_roots(cfg):
    """The declaration's roots plus its ``new_root`` (the learning loop's cycle root), by name."""
    roots = dict(cfg.get('roots') or {})
    new = cfg.get('new_root')
    if new:
        if new['name'] in roots:
            raise ValueError(f'new_root {new["name"]} shadows a declared root')
        roots[new['name']] = {'shards': new['shards'], 'declaration': new['declaration'], 'new_root': True}
    return roots


def arm_roots(cfg, spec):
    """The arm's root names in order. ``data`` is a list, or the loop template's ``all roots + new_root``."""
    data = spec['data']
    if data == 'all roots + new_root':   # a cycle that generates no data (new_root null) trains on its roots
        data = [*(cfg.get('roots') or {}), *([cfg['new_root']['name']] if cfg.get('new_root') else [])]
    if not isinstance(data, list) or len(set(data)) != len(data):
        raise ValueError('arm data must be a list of distinct root names')
    return data


def bind_roots(cfg, runs, names, pins):
    """{name: Root} for the arm's roots: sealed, made under their declaration's data keys, pinned where pinned.

    A new_root (the loop's fresh, uncommitted data) must be pinned; a pin naming no arm root refuses."""
    declared = declared_roots(cfg)
    stray = sorted(set(pins) - set(names))
    if stray:
        raise ValueError(f'--pin-root names roots the arm does not train on: {stray}')
    out = {}
    for name in names:
        if name not in declared:
            raise ValueError(f'{name}: root not declared')
        root = declared[name]
        shards = root['shards']
        where = [Path(runs) / s for s in shards] if isinstance(shards, list) else Path(runs) / shards
        dirs, seal, kind = root_slices(where)
        decl = json.loads((ROOT / 'experiments' / root['declaration']).read_text())
        want = host_config(name, root, decl)
        if root.get('host') is not None:
            check_host_root(name, root, dirs, kind, seal, pins)
        for d in dirs:
            made = json.loads((d / 'DONE.json').read_text())['config']
            differ = [k for k in DATA_KEYS if made.get(k) != want.get(k)]
            if differ:
                raise ValueError(f'{name}: {d} not made under {root["declaration"]}'
                                 f'{" host " + root["host"] if root.get("host") else ""} (differs on {differ})')
        if name in pins and pins[name] != seal:
            raise ValueError(f'{name}: seal {kind} sha256 {seal} differs from --pin-root {pins[name]}')
        if root.get('new_root') and name not in pins:
            raise ValueError(f'{name}: a new_root trains only when pinned (--pin-root {name}=<sha256>)')
        committed = root.get('pin') or {}
        if committed.get('done_sha256') and kind == 'DONE.json' and committed['done_sha256'] != seal:
            raise ValueError(f'{name}: DONE.json differs from the declared pin')
        if committed.get('arrays_sha256') and len(dirs) == 1:
            if json.loads((dirs[0] / 'DONE.json').read_text()).get('arrays_sha256') != committed['arrays_sha256']:
                raise ValueError(f'{name}: shard arrays differ from the pinned dataset digest')
        out[name] = Root(name, dirs, want['split'], seal, kind, pinned=name in pins)
    shared = {name: declared[name]['games_from'] for name in names if declared[name].get('games_from')}
    check_disjoint_roots(out, shared)
    for name, other in shared.items():
        if other in out:   # never train on a game the partner holds out for validation
            lo, n = out[other].split['train']
            held = lo + n - declared[other].get('validation_games', cfg['common']['validation_games'])
            mine_lo, mine_n = out[name].split['train']
            if mine_lo < lo + n and held < mine_lo + mine_n:
                raise ValueError(f'{name}: holds validation games of {other}')
    return out


def host_config(name, root, decl):
    """The data keys a root's DONE.json config must equal: the declaration's, with a host root's split replaced by
    exactly ``hosts.<host>.split``. A two-host declaration bound without naming the host refuses."""
    host, hosts = root.get('host'), decl.get('hosts')
    if host is None:
        if hosts:
            raise ValueError(f'{name}: {root["declaration"]} declares per-host roots {sorted(hosts)}; '
                             'bind each as its own root with "host"')
        return decl
    if not isinstance(hosts, dict) or host not in hosts:
        raise ValueError(f'{name}: host {host!r} is not one of {root["declaration"]} hosts '
                         f'{sorted(hosts) if isinstance(hosts, dict) else []}')
    split = hosts[host].get('split')
    if not isinstance(split, dict) or not split:
        raise ValueError(f'{name}: {root["declaration"]} hosts.{host} declares no split')
    return {**decl, 'split': split}


def check_host_root(name, root, dirs, kind, seal, pins):
    """A host root: one sealed directory written by that host, its DONE.json digest pinned."""
    host = root['host']
    if kind != 'DONE.json' or len(dirs) != 1:
        raise ValueError(f'{name}: a host root is one directory sealed by its own DONE.json (not {kind})')
    done = json.loads((dirs[0] / 'DONE.json').read_text())
    named = {'DONE.host': done.get('host'), 'DONE.identity.host': (done.get('identity') or {}).get('host'),
             'DONE.declaration.host': (done.get('declaration') or {}).get('host')}
    wrong = {k: v for k, v in named.items() if v != host}
    if wrong:
        raise ValueError(f'{name}: {dirs[0]} was not sealed by host {host} ({wrong})')
    committed = (root.get('pin') or {}).get('done_sha256')
    if not committed and name not in pins:
        raise ValueError(f'{name}: a host root trains only with its DONE.json digest pinned '
                         f'(pin.done_sha256 or --pin-root {name}=<sha256>)')
    if committed and committed != seal:
        raise ValueError(f'{name}: DONE.json sha256 {seal} differs from the declared pin {committed}')


def check_disjoint_roots(roots, shared=None):
    """Across every bound root: no directory bound twice (aliases resolved), no npz digest twice, no two shards
    (any root, any split) with overlapping seed blocks. ``shared`` {root: other}: a root that declares ``games_from``
    holds other rows of ``other``'s very games (``turn_rows``: positions inside turns beside the ends of turns). It may
    overlap that root alone, shard for shard under the same stem and seeds, and never its validation games. Several roots
    may share one partner's games (``opening_rows``), if no training game is in two of them."""
    shared = {name: other for name, other in (shared or {}).items() if name in roots and other in roots}
    if set(shared) & set(shared.values()):
        raise ValueError(f'games_from names a root that holds its own games, not {shared}')
    where = {}
    for r in roots.values():
        for d in r.dirs:
            real = str(Path(d).resolve())
            if real in where:
                raise ValueError(f'{r.name}: {d} is the same directory as {where[real]} (one root bound twice)')
            where[real] = f'{r.name}:{d}'
    seen, blocks = {}, []
    for r in roots.values():
        if 'train' not in r.split:
            raise ValueError(f'{r.name}: declares no train split')
        for split in [x for x in ('train', 'test') if x in r.split]:   # every declared split, train always
            for s, (lo, hi) in r.inventory(split).items():
                key = r.npz_sha(s)
                if key is not None and key in seen:
                    raise ValueError(f'shard {s} of {r.name} repeats {seen[key]} (same npz digest)')
                seen[key] = f'{r.name}/{s}'
                blocks.append((lo, hi, r.name, split, s[1]))
    blocks.sort()
    for name, other in shared.items():
        theirs = {b[3:]: b[:2] for b in blocks if b[2] == other}
        for lo, hi, _, *shard in [b for b in blocks if b[2] == name]:
            if theirs.get(tuple(shard)) != (lo, hi):
                raise ValueError(f'{name}/{shard[1]}: not the games of {other}/{shard[1]}')
    # each sharer's blocks are now exactly some of its one partner's, so a third root overlapping either still refuses;
    # two sharers of one partner overlap exactly where they hold the same shard of it
    taken = {}
    for _, _, name, *shard in blocks:
        if name in shared and shard[0] == 'train' and taken.setdefault((shared[name], shard[1]), name) != name:
            raise ValueError(f'{name}/{shard[1]}: games already shared with {taken[shared[name], shard[1]]}')
    blocks = [b for b in blocks if b[2] not in shared]
    for (_, hi, *a), (lo, _, *b) in zip(blocks, blocks[1:]):
        if lo <= hi:
            raise ValueError(f'{b[0]}/{b[2]}: seed block overlaps {a[0]}/{a[2]} (games would count twice)')


def named_shards(config, split):
    """``expected_shards``, for a root made from some shards of a batch: it keeps that batch's stems, whose numbering starts at
    ``producer_split`` (``turn_rows.shard_list``)."""
    first = (config.get('producer_split') or {}).get(split)
    if first is None:
        return expected_shards(config, split)
    skipped = (config['split'][split][0] - first) // config['shard_games']
    return {f'{split}-{int(stem.split("-")[1]) + skipped:04d}': seeds for stem, seeds in expected_shards(config, split).items()}


class Root:
    """One root's verified shard inventory across its slices. Shard keys are ``(slice index, stem)``."""

    def __init__(self, name, dirs, split, seal, kind, pinned=False):
        self.name, self.dirs, self.split, self.seal, self.kind, self.pinned = name, dirs, split, seal, kind, pinned
        self.done = [json.loads((d / 'DONE.json').read_text()) for d in dirs]
        self._inv = {}

    def inventory(self, split):
        """{(slice, stem): seeds} of ``split`` across slices, sorted; stems unique across slices."""
        if split in self._inv:
            return self._inv[split]
        inv, stems = {}, {}
        for i, (d, done) in enumerate(zip(self.dirs, self.done)):
            if split not in (done['config'].get('split') or {}):   # train-only roots (t14a, catanrl_all): no test
                raise ValueError(f'{self.name}: {d.name} declares no {split} split')
            expected = named_shards(done['config'], split)
            sealed = done.get('shards') if isinstance(done.get('shards'), dict) else None
            names = sorted(s for s in sealed if s.startswith(f'{split}-')) if sealed is not None else sorted(expected)
            for stem in names:
                if stem not in expected:
                    raise ValueError(f'{self.name}: {d.name}/{stem} is not a shard of the declared {split} split')
                if stem in stems:
                    raise ValueError(f'{self.name}: shard {stem} appears in two slices')
                stems[stem] = i
                inv[(i, stem)] = expected[stem]
            found = {f.stem for f in d.glob(f'{split}-*.npz')}
            missing = sorted(s for s in names if s not in found)
            if missing:
                raise ValueError(f'{self.name}: sealed shards missing on disk: {missing[:5]}')
        self._inv[split] = dict(sorted(inv.items(), key=lambda kv: (kv[0][1], kv[0][0])))
        return self._inv[split]

    def shards(self, split):
        return list(self.inventory(split))

    def npz_sha(self, key):
        i, stem = key
        sealed = self.done[i].get('shards')
        if isinstance(sealed, dict):
            return sealed.get(stem)
        meta = self.dirs[i] / f'{stem}.json'
        return json.loads(meta.read_text()).get('npz_sha256') if meta.exists() else None

    def sidecar_rows(self, key):
        i, stem = key
        return int(json.loads((self.dirs[i] / f'{stem}.json').read_text())['rows'])

    def record(self):
        return {'slices': [str(d) for d in self.dirs], 'seal_kind': self.kind, 'seal_sha256': self.seal,
                'pinned': self.pinned,
                'slice_arrays_sha256': [d.get('arrays_sha256') for d in self.done]}


def read_shard(root, key, split, extra=(), width=None):
    """The verified arrays of one shard (``ARRAYS`` plus present ``OPTIONAL`` and requested ``extra``)."""
    i, stem = key
    d = root.dirs[i]
    seeds = root.inventory(split)[key]
    meta_text = (d / f'{stem}.json').read_text()
    meta = json.loads(meta_text)
    raw = (d / f'{stem}.npz').read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    claimed = meta.get('npz_sha256') or (json.loads((d / 'SEAL.json').read_text())['shards'].get(stem, {})
                                         .get('npz_sha256') if (d / 'SEAL.json').exists() else None)
    if digest != claimed:
        raise ValueError(f'{root.name}/{stem}: npz bytes differ from the recorded sha256')
    sealed = root.done[i].get('shards')
    if isinstance(sealed, dict) and sealed.get(stem) != digest:
        raise ValueError(f'{root.name}/{stem}: npz digest contradicts the sealed DONE.json')
    try:
        with np.load(io.BytesIO(raw)) as z:
            missing = [k for k in (*ARRAYS, *extra) if k not in z.files]
            if missing:
                raise ValueError(f'{root.name}/{stem}: malformed shard, arrays {missing} absent')
            arrays = {k: z[k] for k in (*ARRAYS, *extra, *(o for o in OPTIONAL if o in z.files and o not in extra))}
    except (OSError, EOFError) as exc:
        raise ValueError(f'{root.name}/{stem}: malformed shard ({exc})') from exc
    if any(len(v) != len(arrays['y']) for v in arrays.values()):
        raise ValueError(f'{root.name}/{stem}: malformed shard, arrays of unequal length')
    x = arrays['x']
    if x.dtype != np.float16 or x.ndim != 2 or (width is not None and x.shape[1] != width):
        raise ValueError(f'{root.name}/{stem}: malformed shard, x is {x.dtype} {x.shape} (want float16 width {width})')
    if not np.isfinite(x).all():
        raise ValueError(f'{root.name}/{stem}: malformed shard, non-finite features')
    if not np.isin(arrays['y'], (0, 1)).all():
        raise ValueError(f'{root.name}/{stem}: malformed shard, labels outside {{0, 1}}')
    if meta.get('rows') != len(arrays['y']):
        raise ValueError(f'{root.name}/{stem}: shard holds {len(arrays["y"])} rows, sidecar declares {meta.get("rows")}')
    check_shard(stem, split, seeds, meta, arrays)
    arrays['digest'] = digest
    return arrays


# ------------------------------------------------------------------------------------------------ selection
_MUL = {}


def _multipliers(width, salt):
    if (width, salt) not in _MUL:
        rng = np.random.default_rng([width, salt])
        _MUL[(width, salt)] = rng.integers(1, 2 ** 63, size=width + 1, dtype=np.uint64) | np.uint64(1)
    return _MUL[(width, salt)]


def row_keys(x, y, chunk=8192):
    """[n, 2] uint64: two independent hashes of each row's float16 bits plus its label."""
    out = np.empty((len(x), 2), np.uint64)
    bits = np.ascontiguousarray(x).view(np.uint16)
    with np.errstate(over='ignore'):
        for salt in (0, 1):
            m = _multipliers(x.shape[1], salt)
            for lo in range(0, len(x), chunk):
                v = bits[lo:lo + chunk].astype(np.uint64)
                h = (v * m[:-1]).sum(1, dtype=np.uint64) + np.asarray(y[lo:lo + chunk], np.uint64) * m[-1]
                h ^= h >> np.uint64(33)
                h *= np.uint64(0xff51afd7ed558ccd)
                h ^= h >> np.uint64(33)
                out[lo:lo + chunk, salt] = h
    return out


class Selection:
    """The training-time row selection rule (recorded verbatim in the receipt)."""

    def __init__(self, stride=1, offset=0, dedup=False):
        if stride < 1 or not 0 <= offset < stride:
            raise ValueError('stride must be >= 1 and 0 <= offset < stride')
        self.stride, self.offset, self.dedup = int(stride), int(offset), bool(dedup)

    @property
    def everything(self):
        return self.stride == 1 and not self.dedup

    def record(self):
        return {'stride': self.stride, 'offset': self.offset, 'dedup': self.dedup,
                'stride_rule': 'fit rows with turn % stride == offset', 'dedup_rule':
                'drop a fit row whose (float16 bits, label) equals an earlier fit row in canonical order (128-bit key)',
                'validation_rows': 'never strided or deduplicated'}


class ShardPlan:
    """Per-shard masks fixed before training: ``val`` (validation rows), ``fit`` (selected fit rows)."""

    def __init__(self, root, key, n, val, fit, stride_dropped, dedup_dropped, digest):
        self.root, self.key, self.n, self.val, self.fit = root, key, n, val, fit
        self.stride_dropped, self.dedup_dropped, self.digest = stride_dropped, dedup_dropped, digest

    @property
    def label(self):
        return f'{self.root}/{self.key[1]}'


def validation_mask(root, cfg, games):
    lo, n = root.split['train']
    k = (declared_roots(cfg)[root.name]).get('validation_games', cfg['common']['validation_games'])
    return games >= lo + n - k


def scan(cfg, roots, names, selection, visit=None, read_workers=1, width=None, encoder='v2', processes=0):
    """One verifying pass over every train shard of every root: the per-shard ``ShardPlan`` list (canonical order).

    ``visit(plan, arrays)`` is called per shard in canonical order (after selection is final when ``dedup`` is off;
    with ``dedup`` the first pass only hashes and ``visit`` runs in a second pass). Returns (plans, seconds by pass)."""
    import time
    keys = [(name, key) for name in names for key in roots[name].shards('train')]
    if not keys:
        raise ValueError('no train shards')
    started, passes = time.monotonic(), {}

    def masks(name, key, arrays):
        root = roots[name]
        val = validation_mask(root, cfg, arrays['game'])
        fit = ~val
        dropped = 0
        if selection.stride > 1:
            if 'turn' not in arrays:
                raise ValueError(f'{name}/{key[1]}: stride {selection.stride} needs a turn array (not in this shard)')
            keep = (arrays['turn'].astype(np.int64) % selection.stride) == selection.offset
            dropped = int((fit & ~keep).sum())
            fit &= keep
        return val, fit, dropped

    plans = []
    if selection.dedup:
        seen = []
        for name, key, arrays in _read_all(roots, keys, read_workers, width, encoder, processes):
            val, fit, dropped = masks(name, key, arrays)
            k = row_keys(arrays['x'], arrays['y'])
            seen.append(k[fit])
            plans.append(ShardPlan(name, key, len(arrays['y']), val, fit, dropped, 0, arrays['digest']))
        allk = np.concatenate(seen) if seen else np.zeros((0, 2), np.uint64)
        flat = allk.view([('a', np.uint64), ('b', np.uint64)]).ravel()
        _, idx = np.unique(flat, return_index=True)
        keep = np.zeros(len(flat), bool)
        keep[idx] = True
        at = 0
        for p, k in zip(plans, seen):
            sel = keep[at:at + len(k)]
            at += len(k)
            where = np.flatnonzero(p.fit)
            p.dedup_dropped = int((~sel).sum())
            p.fit = p.fit.copy()
            p.fit[where[~sel]] = False
        passes['dedup_s'] = time.monotonic() - started
        if visit is not None:
            for p, (_, _, arrays) in zip(plans, _read_all(roots, keys, read_workers, width, encoder, processes)):
                if arrays['digest'] != p.digest:
                    raise ValueError(f'{p.label}: shard changed between passes')
                visit(p, arrays)
    else:
        for name, key, arrays in _read_all(roots, keys, read_workers, width, encoder, processes):
            val, fit, dropped = masks(name, key, arrays)
            p = ShardPlan(name, key, len(arrays['y']), val, fit, dropped, 0, arrays['digest'])
            plans.append(p)
            if visit is not None:
                visit(p, arrays)
    passes['scan_s'] = time.monotonic() - started
    return plans, passes


def read_view(root, key, split, width=None, encoder='v2'):
    """``read_shard`` plus the arm's row view: an encoder-v3 read of a producer shard (v2 rows + ``ctx``) returns
    ``x`` already rebuilt as v3 rows (``v3_columns.extend_columns``; the loader's costly step, ~26k rows/s per core
    at best, so it runs in worker processes when ``processes`` > 0)."""
    arrays = read_shard(root, key, split, width=width)
    if encoder == 'v3' and arrays['x'].shape[1] != 1797:
        if 'ctx' not in arrays:
            raise ValueError(f'{root.name}/{key[1]}: an encoder-v3 arm needs v3 rows or v2 rows with ctx columns')
        from v3_columns import extend_columns
        arrays['x'] = extend_columns(arrays['x'], arrays['ctx'])
    return arrays


def _read_all(roots, keys, workers, width, encoder='v2', processes=0):
    """Yield (root name, key, arrays) in ``keys`` order, reading up to ``workers`` shards ahead in threads (zlib
    inflation releases the GIL), or in ``processes`` worker processes when the view is compute-bound (v3 rebuild);
    at most ``max(workers, processes)`` + 1 shards are resident."""
    ahead = max(workers, processes)
    if ahead <= 1:
        for name, key in keys:
            yield name, key, read_view(roots[name], key, 'train', width, encoder)
        return
    import concurrent.futures as cf
    if processes > 0:
        import multiprocessing
        pool = cf.ProcessPoolExecutor(processes, mp_context=multiprocessing.get_context('spawn'))
    else:
        pool = cf.ThreadPoolExecutor(workers)
    with pool:
        pending = []
        it = iter(keys)
        for name, key in it:
            pending.append((name, key, pool.submit(read_view, roots[name], key, 'train', width, encoder)))
            if len(pending) >= ahead:
                break
        while pending:
            name, key, fut = pending.pop(0)
            nxt = next(it, None)
            if nxt is not None:
                pending.append((*nxt, pool.submit(read_view, roots[nxt[0]], nxt[1], 'train', width, encoder)))
            yield name, key, fut.result()


def read_group(roots, plans, workers, width, encoder='v2', processes=0):
    """Yield (plan, arrays) for ``plans`` in order (threaded read-ahead as ``scan``)."""
    by = {(p.root, p.key): p for p in plans}
    for name, key, arrays in _read_all(roots, [(p.root, p.key) for p in plans], workers, width, encoder, processes):
        p = by[(name, key)]
        if arrays['digest'] != p.digest:
            raise ValueError(f'{p.label}: shard changed since the scan')
        yield p, arrays


# ------------------------------------------------------------------------------------------------ epoch plan
def plan_epoch(plans, names, groups, seed, epoch, group_shuffle=True):
    """K lists of ShardPlan (see the module docstring). ``group_shuffle=False``: canonical contiguous groups."""
    if groups < 1:
        raise ValueError('at least one group')
    if not group_shuffle:
        fit = [p for p in plans]
        size = math.ceil(len(fit) / groups)
        return [fit[i:i + size] for i in range(0, len(fit), size)]
    out = [[] for _ in range(groups)]
    order = {id(p): i for i, p in enumerate(plans)}
    for name in names:
        mine = [p for p in plans if p.root == name]
        random.Random(f'{seed}:{epoch}:{name}').shuffle(mine)
        for j, p in enumerate(mine):
            out[j % groups].append(p)
    out = [sorted(g, key=lambda p: order[id(p)]) for g in out if g]
    random.Random(f'{seed}:{epoch}:groups').shuffle(out)
    return out


def group_count(plans, buffer_rows):
    """K = ceil(selected rows / buffer_rows), at least 1 (validation rows are held separately)."""
    total = sum(int(p.fit.sum()) for p in plans)
    return max(1, math.ceil(total / max(1, buffer_rows)))


# ------------------------------------------------------------------------------------------------ accounting
class Coverage:
    """Per-shard visit counts for one epoch; ``close`` proves exactly-once against the plan's fit masks."""

    def __init__(self, plans):
        self.plans = plans
        self.counts = {(p.root, p.key): np.zeros(p.n, np.uint8) for p in plans}

    def visit(self, plan, local_rows):
        c = self.counts[(plan.root, plan.key)]
        if np.any(c[local_rows] == 255):
            raise ValueError('visit counter overflow')
        np.add.at(c, local_rows, 1)

    @staticmethod
    def digest(plans, masks):
        h = hashlib.sha256()
        for p, m in zip(plans, masks):
            h.update(f'{p.root}\0{p.key[0]}\0{p.key[1]}\0{p.digest}\0'.encode())
            h.update(np.packbits(m).tobytes())
        return h.hexdigest()

    def close(self, require_all_rows=False):
        """The epoch's coverage record; raises unless every selected fit row was visited exactly once."""
        bad = []
        for p in self.plans:
            c = self.counts[(p.root, p.key)]
            if not np.array_equal(c == 1, p.fit) or (c > 1).any() or (c[~p.fit] != 0).any():
                bad.append(p.label)
        if bad:
            raise ValueError(f'coverage: rows not visited exactly once in {bad[:5]}')
        expected = self.digest(self.plans, [p.fit for p in self.plans])
        observed = self.digest(self.plans, [self.counts[(p.root, p.key)] == 1 for p in self.plans])
        per_root = per_root_counts(self.plans)
        if require_all_rows:
            short = {r: c for r, c in per_root.items() if c['rows_fit'] + c['rows_validation'] != c['rows_sealed']}
            if short:
                raise ValueError(f'require_all_rows: roots with unused rows {short}')
        return {'exactly_once': True, 'expected_digest': expected, 'visited_digest': observed,
                'rows_visited': int(sum(int((c == 1).sum()) for c in self.counts.values())), 'per_root': per_root}


def per_root_counts(plans):
    out = {}
    for p in plans:
        r = out.setdefault(p.root, {'shards': 0, 'rows_sealed': 0, 'rows_validation': 0, 'rows_fit': 0,
                                    'rows_stride_dropped': 0, 'rows_dedup_dropped': 0})
        r['shards'] += 1
        r['rows_sealed'] += p.n
        r['rows_validation'] += int(p.val.sum())
        r['rows_fit'] += int(p.fit.sum())
        r['rows_stride_dropped'] += p.stride_dropped
        r['rows_dedup_dropped'] += p.dedup_dropped
    return out


def check_sealed_rows(roots, plans):
    """Sidecar row counts (what the producer sealed) must equal the rows read, per root."""
    got = per_root_counts(plans)
    for name, root in roots.items():
        sealed = sum(root.sidecar_rows(k) for k in root.shards('train'))
        if got[name]['rows_sealed'] != sealed:
            raise ValueError(f'{name}: read {got[name]["rows_sealed"]} rows, sidecars seal {sealed}')
