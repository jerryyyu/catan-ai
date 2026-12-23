"""Train one value-arms arm (experiments/value-arms.json; board #1 T7/T8/T9 and S1/S2).

Every arm is the served tile-token transformer recipe (arch_bakeoff ``tiles``: AdamW, cosine with warmup,
batch 4096, one of the 12 hex symmetries per row per batch, epoch chosen on held-out train games) changed only
as its declaration says:

* ``data``: the declared shard roots it trains on (each bound to its data declaration; see ``check_roots``);
* ``size``: tiles {d, heads, mlp, layers, dropout} (T7);
* ``init_from: reference`` warm-starts from the declared reference checkpoint (the served T9 for T8/T12/OH1; a T12
  arm for OH2) at that checkpoint's own size and keeps its standardization;
* ``init_from: init`` warm-starts from the declaration's top-level ``init`` block {``arm``, ``declaration``, ``pt``,
  ``pt_sha256``} (T17w: the served t15c): a full, non-smoke checkpoint of that arm trained under that declaration,
  refused unless its sha256 equals the pin; loaded at its own size with its standardization, as ``reference``;
* ``grow``: with ``init_from: reference``, appends that many encoder layers whose attention output projection and second
  feed-forward linear start at zero, so the grown net computes exactly the reference at step 0 (pre-norm
  residual blocks; issue #92, the zero-init expansion borrowed from Qatan's method);
* ``phase``: per-root 0/1 flag added to the global token through a learned vector (S1); served rows are phase 0;
* ``weight``: per-root loss weight (S2);
* ``sample``: per-root row count drawn (seeded, without replacement) from that root's train rows (OH1: an
  equal-size on-policy sample beside the OpenHex rows).

A declaration may set top-level ``storage: compact-u8f16`` (T16): the loaded ``x`` is held as ``CompactRows``, every
column that is a whole number in [0, 255] in every loaded row of every root as uint8 and the rest as float16. Row
indexing decodes the stored float16 rows bit for bit, so standardization, the symmetry gather and every batch tensor
are identical to the float16 path; only resident memory changes. Without ``storage`` the path is unchanged.

An arm may set ``encoder: v3`` (experiments/value-t16v3.json): its roots must be encoder-v3 shards (their DONE.json
config records ``encoder: v3``), the net is ``tiles_v3.make_net_v3`` (the tiles recipe with v3 token routing) and the
symmetry gather is ``tiles_v3.symmetry_index_v3``; it takes no ``grow`` or ``phase``, and ``init_from: init`` only
from an encoder-v3 checkpoint (the learning loop's warm start). Under ``--stream`` a v3 arm also reads producer roots
that store v2 rows plus the 19 ``ctx`` integers (scripts/v3_columns.py rebuilds the v3 rows bit for bit). Without
``encoder`` (or with ``v2``) every path is unchanged.

A root may declare its own ``validation_games`` (default ``common``'s), for roots with few games (OpenHex).
A root may name ``declaration_root`` (T18) when its data declaration seals several roots (openhex-replay-data.json:
``pilot``, ``full``): the shards are checked against that root's block (``declared_root``) and must carry a
``pin.done_sha256``.

Validation rows are each root's last ``validation_games`` train games; the epoch is chosen on the validation
rows of the ``selection`` roots only (end-of-turn rows of the original and on-policy data).

    value_arms.py --config experiments/value-arms.json --arm t9 --runs runs --out runs/value-arms-v1 --device mps

``--stream`` (scripts/value_stream.py, scripts/row_stream.py) trains the same recipe over seeded shard groups with
bounded memory: ``--pin-root NAME=SHA`` binds a local root by its seal digest, ``--require-all-rows`` refuses any
sample/cap/stride/dedup and proves in the receipt that every row of every root was used exactly once per epoch,
``--stride``/``--dedup`` are explicit training-time selections, and roots may be lists of per-host slices.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arch_bakeoff as ab  # noqa: E402
from artifact_guard import producer_provenance as provenance, publish, refuse_existing  # noqa: E402
from train_value_v2 import DATA_KEYS, iter_shards, make_optimizer, shard_rows, shards, symmetry_index  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DECL = ROOT / 'experiments' / 'value-arms.json'
STORAGES = ('float16', 'compact-u8f16')


def peak_rss():
    """Peak resident set size of this process in bytes (ru_maxrss is bytes on macOS, KiB on Linux)."""
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == 'darwin' else rss * 1024


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def root_identity(path, split='train'):
    """What a checkpoint records for one training root: shard identity, array digest, the sealing DONE.json."""
    d = shards(path, split)
    return {'identity': d['identity'], 'arrays_sha256': d['arrays_sha256'], 'done_sha256': sha256(Path(path) / 'DONE.json')}


def storage_of(cfg):
    """The declared in-RAM row storage; ``float16`` (the unchanged default) when the declaration names none."""
    storage = cfg.get('storage', 'float16')
    if storage not in STORAGES:
        raise ValueError(f'unknown storage {storage!r} (one of {STORAGES})')
    return storage


def integer_columns(x, chunk=65_536):
    """Boolean mask of the float16 columns whose every value is a whole number in [0, 255] that is not -0.0: exactly
    the values a uint8 holds and casts back to the same float16 bits. NaN, negatives, fractions and -0.0 stay float16."""
    if x.dtype != np.float16:
        raise ValueError(f'compact storage needs float16 rows, not {x.dtype}')
    mask = np.ones(x.shape[1], bool)
    for lo in range(0, len(x), chunk):
        c = x[lo:lo + chunk]
        mask &= ((c >= 0) & (c <= 255) & (c == np.floor(c)) & ~np.signbit(c)).all(0)
    return mask


def columns_sha256(columns):
    """Digest of a column list as recorded in receipts: sha256 of the comma-joined decimal indices."""
    return hashlib.sha256(','.join(str(int(c)) for c in columns).encode()).hexdigest()


class CompactRows:
    """Lossless in-RAM rows (``storage: compact-u8f16``): the ``integer`` columns as uint8, the rest float16.

    ``rows[idx]`` (an index array or slice) returns float16 rows bit-identical to the stored ones, so callers that
    index a float16 ``x`` (``arch_bakeoff.standardization``, ``to_batch``, ``score``) see the same arrays. ``put``
    refuses any integer-column value that would not cast back to the same float16 bits."""

    def __init__(self, n, integer):
        integer = np.asarray(integer, bool)
        self.int_cols, self.frac_cols = np.flatnonzero(integer), np.flatnonzero(~integer)
        self.u8 = np.empty((n, len(self.int_cols)), np.uint8)
        self.f16 = np.empty((n, len(self.frac_cols)), np.float16)
        self.shape, self.dtype, self.split = (n, len(integer)), np.dtype(np.float16), {}
        # Decode plan: maximal runs of same-kind columns as (integer?, output slice, source slice). Slice copies beat
        # the two fancy-index scatters (Codex perf lead, runs/perf-offer-20261216-0725: 7.69 -> 3.00 ms per 4,096
        # T16r rows, 60 runs over 1,324 columns) and cast uint8 -> float16 the same way, so the bits are identical.
        edges = [0, *(np.flatnonzero(integer[1:] != integer[:-1]) + 1).tolist(), len(integer)]
        self.runs, at = [], [0, 0]
        for lo, hi in zip(edges, edges[1:]):
            if hi > lo:
                kind = bool(integer[lo])
                self.runs.append((kind, slice(lo, hi), slice(at[kind], at[kind] + hi - lo)))
                at[kind] += hi - lo

    @classmethod
    def from_array(cls, x, integer):
        out = cls(len(x), integer)
        out.put(0, x)
        return out

    def __len__(self):
        return self.shape[0]

    @property
    def nbytes(self):
        return self.u8.nbytes + self.f16.nbytes

    def put(self, at, block, chunk=65_536):
        if block.dtype != np.float16 or block.ndim != 2 or block.shape[1] != self.shape[1]:
            raise ValueError('compact storage takes float16 rows of the declared width')
        for lo in range(0, len(block), chunk):  # chunked: the round-trip check's temporaries stay small
            part = block[lo:lo + chunk]
            ints = np.ascontiguousarray(part[:, self.int_cols])
            with np.errstate(invalid='ignore'):
                u8 = ints.astype(np.uint8)
            if not np.array_equal(u8.astype(np.float16).view(np.uint16), ints.view(np.uint16)):
                raise ValueError('compact storage: an integer column holds a value uint8 cannot return bit for bit')
            self.u8[at + lo:at + lo + len(part)] = u8
            self.f16[at + lo:at + lo + len(part)] = part[:, self.frac_cols]

    def __getitem__(self, rows):
        src = (self.f16[rows], self.u8[rows])
        out = np.empty((len(src[0]), self.shape[1]), np.float16)
        for kind, dst, cols in self.runs:
            out[:, dst] = src[kind][:, cols]
        return out


def storage_record(x, per_root):
    """The receipt's storage block: the integer column list and digest (global and per root) and the bytes held."""
    cols = [int(c) for c in x.int_cols]
    return {'storage': 'compact-u8f16', 'integer_columns': cols, 'integer_columns_sha256': columns_sha256(cols),
            'fractional_columns': len(x.frac_cols), 'rule': 'integer: every loaded value whole, in [0, 255], not -0.0',
            'per_root': {name: {'integer_columns': int(m.sum()),
                                'integer_columns_sha256': columns_sha256(np.flatnonzero(m))}
                         for name, m in per_root.items()},
            'rows': len(x), 'x_bytes': x.nbytes, 'bytes_per_row': x.nbytes / max(1, len(x)),
            'float16_bytes': x.shape[0] * x.shape[1] * 2}


def check_training(cfg, arm, saved, runs):
    """The checkpoint must record exactly its arm's declared roots, each matching the shards on disk now."""
    _, spec = arm_spec(cfg, arm)
    recorded = saved.get('train') or {}
    if sorted(recorded) != sorted(spec['data']):
        raise ValueError(f'{arm}: checkpoint records roots {sorted(recorded)}, declared {sorted(spec["data"])}')
    for name, (path, _) in check_roots(cfg, runs, spec['data']).items():
        now = root_identity(path)
        for key in ('identity', 'arrays_sha256', 'done_sha256'):
            if recorded[name].get(key) != now[key]:
                raise ValueError(f'{arm}: {name} {key} differs from the shards on disk')


def arm_spec(cfg, name):
    if name not in cfg['arms']:
        raise ValueError(f'arm {name} is not declared')
    spec = cfg['arms'][name]
    unknown = set(spec) - {'purpose', 'data', 'size', 'init_from', 'phase', 'weight', 'common', 'grow', 'sample',
                           'encoder'}
    if unknown:
        raise ValueError(f'{name}: undeclared keys {sorted(unknown)}')
    if any(r not in cfg['roots'] for r in spec['data']):
        raise ValueError(f'{name}: data root not declared')
    if spec.get('init_from') not in (None, 'reference', 'init'):
        raise ValueError(f'{name}: init_from must be reference or init')
    if spec.get('init_from') == 'init' and (spec.get('size') or not all(
            (cfg.get('init') or {}).get(k) for k in ('arm', 'declaration', 'pt', 'pt_sha256'))):
        raise ValueError(f'{name}: init_from init needs a pinned init block (arm, declaration, pt, pt_sha256) and no size')
    if spec.get('grow') and (spec.get('init_from') != 'reference' or spec.get('size')):
        raise ValueError(f'{name}: grow needs init_from reference and no size override')
    if any(r not in spec['data'] or int(n) <= 0 for r, n in spec.get('sample', {}).items()):
        raise ValueError(f'{name}: sample names a root it does not train on, or a non-positive count')
    if encoder_of(spec) not in ('v2', 'v3'):
        raise ValueError(f'{name}: unknown encoder {spec["encoder"]!r}')
    if encoder_of(spec) == 'v3' and (spec.get('init_from') not in (None, 'init') or spec.get('grow') or spec.get('phase')):
        raise ValueError(f'{name}: an encoder-v3 arm takes no grow or phase, and warm-starts only from init')
    return {**cfg['common'], **spec.get('common', {})}, spec


def encoder_of(spec):
    return spec.get('encoder', 'v2')


def check_encoder(roots, spec):
    """Every root of an arm holds rows of the arm's encoder (a v2 root records no encoder)."""
    want = encoder_of(spec)
    for name, (path, _) in roots.items():
        made = json.loads((Path(path) / 'DONE.json').read_text())['config'].get('encoder', 'v2')
        if made != want:
            raise ValueError(f'{name}: {made} rows, the arm trains encoder {want}')


def grow_from(torch, net, state, base_layers):
    """Load ``state`` (a ``base_layers``-layer tiles net) into the deeper ``net`` and zero the new layers' residual
    branches: the pre-norm block x + attn(norm1 x) + ff(norm2 .) is then the identity, so outputs are unchanged."""
    missing, unexpected = net.load_state_dict(state, strict=False)
    new = [i for i in range(len(net.encoder.layers)) if i >= base_layers]
    if unexpected or any(not k.startswith(tuple(f'encoder.layers.{i}.' for i in new)) for k in missing):
        raise ValueError(f'grow: state does not match the base net (missing {missing[:3]}, unexpected {unexpected[:3]})')
    with torch.no_grad():
        for i in new:
            layer = net.encoder.layers[i]
            for t in (layer.self_attn.out_proj.weight, layer.self_attn.out_proj.bias, layer.linear2.weight,
                      layer.linear2.bias):
                t.zero_()
    return new


ROOT_PIN_KEYS = ('games', 'game_ids_sha256', 'test_ids_sha256', 'index_offset')


def declared_root(decl, name):
    """The data keys one root of a multi-root data declaration was produced under (openhex-replay-data.json: the
    sealed DONE.json config of ``roots[name]`` is its game-set pin, the declaration's value point, stride 1 and
    shard size, and the root's own split). The sealed config also records manifest and replay digests, which the
    root's ``pin.done_sha256`` binds."""
    block, value = decl['roots'][name], decl['value']
    return {'roots': [{k: block[k] for k in ROOT_PIN_KEYS}], 'point': value['point'], 'stride': value['stride'],
            'max_turns': value.get('max_turns'), 'shard_games': decl['shard_games'], 'split': block['split']}


def check_roots(cfg, runs, names):
    """Each root's shards must be completed under its declaration's data keys (Codex HOLD @3b390e8 pattern)."""
    out = {}
    for name in names:
        root = cfg['roots'][name]
        decl = json.loads((ROOT / 'experiments' / root['declaration']).read_text())
        done = Path(runs) / root['shards'] / 'DONE.json'
        if not done.exists():
            raise ValueError(f'{name}: {done} missing (not a completed shard set)')
        made = json.loads(done.read_text())['config']
        pin = root.get('pin')
        if root.get('declaration_root'):  # a multi-root data declaration (openhex-replay-data.json: pilot, full)
            if not (pin or {}).get('done_sha256'):
                raise ValueError(f'{name}: declaration_root needs a pin with done_sha256')
            decl, made = declared_root(decl, root['declaration_root']), {
                **made, 'roots': [{k: r.get(k) for k in ROOT_PIN_KEYS} for r in made.get('roots') or []]}
        differ = [k for k in DATA_KEYS if made.get(k) != decl.get(k)]
        if differ:
            raise ValueError(f'{name}: shards not made under {root["declaration"]} (differs on {differ})')
        if pin:  # Codex HOLD @66e1289: the declared dataset digest and its producing engine bind admission
            sealed = json.loads(done.read_text())
            if 'arrays_sha256' not in pin and not {'game_ids_sha256', 'test_ids_sha256'} <= set(pin):
                raise ValueError(f'{name}: a pin binds the arrays digest or the game and test id digests')
            if 'arrays_sha256' in pin and sealed.get('arrays_sha256') != pin['arrays_sha256']:
                raise ValueError(f'{name}: shard arrays differ from the pinned dataset digest')
            if 'done_sha256' in pin and sha256(done) != pin['done_sha256']:
                raise ValueError(f'{name}: {done} differs from the pinned DONE.json digest')
            # a root predeclared before conversion (placement-oh) pins its game set instead of its unknown digest
            for key in ('game_ids_sha256', 'test_ids_sha256'):
                if key in pin and sealed.get(key) != pin[key]:
                    raise ValueError(f'{name}: sealed {key} differs from the pin')
            if 'openhex_commit' in pin and (sealed.get('openhex') or {}).get('commit') != pin['openhex_commit']:
                raise ValueError(f'{name}: shards were not produced on the pinned OpenHex engine')
        out[name] = (Path(runs) / root['shards'], decl['split'])
    return out


def load(cfg, spec, roots, max_rows, seed):
    """Concatenated train rows with per-row phase, weight, validation and selection masks.

    A full run (no ``max_rows``) fills one preallocated array shard by shard, holding a single shard beyond the
    result (Codex HOLD @ba6db8b: concatenating ~16.5M rows held the data twice on a 96 GiB host). Rows, order
    and identities are the same as the concatenating path, which smoke runs keep (they subsample per root)."""
    if not max_rows:
        return load_bounded(cfg, spec, roots, seed)
    parts, ident = [], {}
    for name in spec['data']:
        path, split = roots[name]
        d = ab.subsample(shards(path, 'train'), max_rows, seed)
        if name in spec.get('sample', {}):
            d = ab.subsample(d, int(spec['sample'][name]), seed)
        lo, n = split['train']
        if d['game'].min() < lo or d['game'].max() >= lo + n:
            raise ValueError(f'{name}: train rows outside the declared split')
        val = d['game'] >= lo + n - cfg['roots'][name].get('validation_games', cfg['common']['validation_games'])
        k = len(d['y'])
        parts.append((d['x'], d['y'], np.full(k, spec.get('phase', {}).get(name, 0), np.float32),
                      np.full(k, spec.get('weight', {}).get(name, 1.0), np.float32), val,
                      np.full(k, name in cfg['selection'], bool)))
        ident[name] = {'identity': d['identity'], 'arrays_sha256': d['arrays_sha256'],
                       'done_sha256': sha256(Path(path) / 'DONE.json')}
    cat = [np.concatenate([p[i] for p in parts]) for i in range(6)]
    if storage_of(cfg) == 'compact-u8f16':
        per_root = {name: integer_columns(p[0]) for name, p in zip(spec['data'], parts)}
        cat[0] = CompactRows.from_array(cat[0], np.logical_and.reduce(list(per_root.values())))
        cat[0].split = storage_record(cat[0], per_root)
    return cat, ident


def load_bounded(cfg, spec, roots, seed):
    sizes = {name: shard_rows(roots[name][0], 'train') for name in spec['data']}
    # A sampled root keeps exactly the rows ab.subsample would (same generator, same draw over the root's rows).
    keeps = {name: np.sort(np.random.default_rng(seed).choice(sizes[name], int(k), replace=False))
             for name, k in spec.get('sample', {}).items() if int(k) < sizes[name]}
    total = sum(len(keeps[name]) if name in keeps else sizes[name] for name in spec['data'])
    compact = storage_of(cfg) == 'compact-u8f16'
    per_root = {}
    if compact:  # first pass: the integer columns of every loaded shard of every root (one shard held at a time)
        for name in spec['data']:
            for arrays in iter_shards(roots[name][0], 'train', {}):
                mask = integer_columns(arrays['x'])
                per_root[name] = per_root[name] & mask if name in per_root else mask
    x = y = game = None
    phase, weight = np.empty(total, np.float32), np.empty(total, np.float32)
    val, select = np.empty(total, bool), np.empty(total, bool)
    ident, at = {}, 0
    for name in spec['data']:
        path, split = roots[name]
        lo, n = split['train']
        info, start, seen = {}, at, 0
        keep = keeps.get(name)
        for arrays in iter_shards(path, 'train', info):
            n_rows = len(arrays['y'])
            if keep is not None:
                local = keep[(keep >= seen) & (keep < seen + n_rows)] - seen
                arrays = {k: arrays[k][local] for k in ('x', 'y', 'game')}
            seen += n_rows
            k = len(arrays['y'])
            if x is None:
                x = (CompactRows(total, np.logical_and.reduce(list(per_root.values()))) if compact
                     else np.empty((total, arrays['x'].shape[1]), arrays['x'].dtype))
                y, game = np.empty(total, arrays['y'].dtype), np.empty(total, arrays['game'].dtype)
            if seen > sizes[name]:
                raise ValueError(f'{name}: shards hold more rows than their sidecars declare')
            if compact:
                x.put(at, arrays['x'])
            else:
                x[at:at + k] = arrays['x']
            y[at:at + k], game[at:at + k] = arrays['y'], arrays['game']
            at += k
        if seen != sizes[name]:
            raise ValueError(f'{name}: shards hold {seen} rows, sidecars declare {sizes[name]}')
        g = game[start:at]
        if g.min() < lo or g.max() >= lo + n:
            raise ValueError(f'{name}: train rows outside the declared split')
        phase[start:at] = spec.get('phase', {}).get(name, 0)
        weight[start:at] = spec.get('weight', {}).get(name, 1.0)
        val[start:at] = g >= lo + n - cfg['roots'][name].get('validation_games', cfg['common']['validation_games'])
        select[start:at] = name in cfg['selection']
        ident[name] = {'identity': info['identity'], 'arrays_sha256': info['arrays_sha256'],
                       'done_sha256': sha256(Path(path) / 'DONE.json')}
    if compact:
        x.split = storage_record(x, per_root)
    return [x, y, phase, weight, val, select], ident


def step0_parity(torch, cfg, reference, net, runs, device):
    """t12b's declared check (Codex HOLD @ba6db8b): the grown net's logits equal the pinned reference's on a fixed
    batch of real rows (the first ``rows`` rows of the declared root's split, stored order), with the reference's
    standardization, on the training device. Returns the evidence; raises when it exceeds the tolerance."""
    decl = cfg.get('step0_parity')
    if not decl:
        raise ValueError('grow arms need a declared step0_parity check')
    path, _ = check_roots(cfg, runs, [decl['root']])[decl['root']]
    data = shards(path, decl['split'])
    xs = np.ascontiguousarray(data['x'][:decl['rows']])
    if len(xs) != decl['rows']:
        raise ValueError('step0_parity: fewer rows than declared')
    base = ab.make_net(torch, 'tiles', ab.layout(), size=reference.get('size'))
    base.load_state_dict(reference['state'])
    mean, sd = reference['mean'].to(device), reference['sd'].to(device)
    base, net = base.to(device).eval(), net.eval()
    worst = 0.
    with torch.no_grad():
        for lo in range(0, len(xs), 1024):
            xb = (torch.from_numpy(xs[lo:lo + 1024]).to(device).float() - mean) / sd
            a, b = base(xb), net(xb)
            if not (bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all())):
                raise ValueError('step0_parity: non-finite logits (Codex HOLD @14a5a6e: max() would skip a NaN)')
            worst = max(worst, float((a - b).abs().max()))
    out = {'root': decl['root'], 'split': decl['split'], 'rows': decl['rows'], 'tolerance': decl['tolerance'],
           'rows_sha256': hashlib.sha256(xs.tobytes()).hexdigest(), 'split_identity': data['identity'],
           'reference_pt_sha256': cfg['reference']['pt_sha256'], 'device': str(device),
           'max_abs_logit_error': worst, 'pass': worst <= decl['tolerance']}
    if not out['pass']:
        raise ValueError(f'step0_parity: max |logit error| {worst} exceeds {decl["tolerance"]}')
    return out


def init_sha256(cfg, spec):
    """The pinned sha256 of the checkpoint an arm starts from, or None for a scratch arm."""
    return {'reference': (cfg.get('reference') or {}).get('pt_sha256'),
            'init': (cfg.get('init') or {}).get('pt_sha256')}.get(spec.get('init_from'))


def load_init(torch, cfg, runs):
    """The declared ``init`` checkpoint: refused unless its sha256 equals the pin and it is a full, non-smoke
    checkpoint of the named arm trained under the named declaration (byte-equal config)."""
    init = cfg['init']
    path = Path(runs) / init['pt']
    if sha256(path) != init['pt_sha256']:
        raise ValueError(f'{path} differs from the pinned init checkpoint (init.pt_sha256)')
    saved = torch.load(path, weights_only=False, map_location='cpu')
    decl = json.loads((ROOT / 'experiments' / init['declaration']).read_text())
    if saved.get('value_arm') != init['arm'] or saved.get('config') != decl or saved.get('smoke'):
        raise ValueError(f'{path} is not a full {init["arm"]} checkpoint trained under {init["declaration"]}')
    return saved


def init_net(torch, cfg, spec, runs, board, use_phase=False):
    """(net, reference checkpoint or None, size) for one arm, on the CPU, before any optimizer step.

    ``init_from: reference`` loads the pinned ``cfg['reference']`` checkpoint. Without ``grow`` the net is built at
    the reference's own saved size, so a deeper reference (OH2: t12b, 6 layers after its T12 growth) loads exactly
    as saved, with no re-growth; with ``grow`` it appends zero-initialized layers to the reference's depth."""
    size, reference = spec.get('size'), None
    if spec.get('init_from') == 'init':
        reference = load_init(torch, cfg, runs)
        size = reference.get('size')
    elif spec.get('init_from') == 'reference':
        ref_path = Path(runs) / cfg['reference']['pt']
        if sha256(ref_path) != cfg['reference']['pt_sha256']:
            raise ValueError('reference checkpoint differs from the declared served checkpoint')
        reference = torch.load(ref_path, weights_only=False, map_location='cpu')
        base_layers = (reference.get('size') or {}).get('layers', ab.TILES_LAYERS)
        if spec.get('grow'):
            size = {**(reference.get('size') or {}), 'layers': base_layers + int(spec['grow'])}
        elif size is None:
            size = reference.get('size')
    if encoder_of(spec) == 'v3':   # the learning loop's v3 warm start: init must be an encoder-v3 checkpoint
        import tiles_v3
        if reference is not None and reference.get('encoder') != 'v3':
            raise ValueError('an encoder-v3 arm warm-starts only from an encoder-v3 init checkpoint')
        net = tiles_v3.make_net_v3(torch, size=size)
        if reference is not None:
            net.load_state_dict(reference['state'])
        return net, reference, size
    net = ab.make_net(torch, 'tiles', board, size=size, phase=use_phase)
    if reference is not None:
        if spec.get('grow'):
            grow_from(torch, net, reference['state'], base_layers)
        else:
            net.load_state_dict(reference['state'])
    return net, reference, size


def train(args, cfg):
    import torch
    common, spec = arm_spec(cfg, args.arm)
    epochs = args.epochs or common['epochs']
    torch.manual_seed(common['seed'])
    device = ab.device_of(torch, args.device)
    board = ab.layout()
    roots = check_roots(cfg, args.runs, spec['data'])
    check_encoder(roots, spec)
    (x, y, phase, weight, val, select), ident = load(cfg, spec, roots, args.max_rows, common['seed'])
    storage = {'storage': x.split} if isinstance(x, CompactRows) else {}  # absent on the default float16 path
    fit_rows, val_rows = np.flatnonzero(~val), np.flatnonzero(val & select)
    if not len(fit_rows) or not len(val_rows):
        raise ValueError('empty fit or selection-validation rows')
    if encoder_of(spec) == 'v3':
        import tiles_v3
        perms_cpu = tiles_v3.symmetry_index_v3(torch)
    else:
        perms_cpu = symmetry_index(torch)
    use_phase = bool(spec.get('phase'))
    net, reference, size = init_net(torch, cfg, spec, args.runs, board, use_phase)
    if reference is not None:
        mean, sd = reference['mean'], reference['sd']
    else:
        mean, sd = ab.standardization(torch, x, fit_rows, perms_cpu)
    net = net.to(device)
    parity = step0_parity(torch, cfg, reference, net, args.runs, device) if spec.get('grow') else None
    net.train()
    perms, dmean, dsd = perms_cpu.to(device), mean.to(device), sd.to(device)
    params = sum(p.numel() for p in net.parameters())
    batch = common['batch']
    steps = epochs * ((len(fit_rows) + batch - 1) // batch)
    opt, sched = make_optimizer(torch, net, common, steps)
    gen = torch.Generator().manual_seed(common['seed'])
    yt, pt_, wt = (torch.from_numpy(a.astype(np.float32)) for a in (y, phase, weight))
    yv = y[val_rows].astype(np.float64)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    print(json.dumps({'arm': args.arm, 'device': str(device), 'params': params, 'fit_rows': len(fit_rows),
                      'selection_val_rows': len(val_rows), 'epochs': epochs, 'roots': spec['data']}), flush=True)
    best, history, started = None, [], time.monotonic()
    for epoch in range(epochs):
        net.train()
        loss_sum = w_sum = 0.
        for idx in torch.randperm(len(fit_rows), generator=gen).split(batch):
            rows = np.sort(fit_rows[idx.numpy()])
            xb = ab.to_batch(torch, x, rows, dmean, dsd, device)
            pick = torch.randint(0, len(perms_cpu), (len(rows),), generator=gen).to(device)
            xb = torch.gather(xb, 1, perms[pick])
            rt = torch.from_numpy(rows)
            out = net(xb, pt_[rt].to(device)) if use_phase else net(xb)
            w = wt[rt].to(device)
            loss = (bce(out, yt[rt].to(device), reduction='none') * w).sum() / w.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            loss_sum += loss.item() * float(w.sum())
            w_sum += float(w.sum())
        p, _ = ab.score(torch, net, 'tiles', x, val_rows, dmean, dsd, device)  # phase 0: selection rows are end-of-turn
        entry = {'epoch': epoch, 'train_loss': loss_sum / w_sum, 'val_bce': ab.log_loss(p, yv),
                 'val_auc': ab.fast_auc(p, yv), 'seconds': time.monotonic() - started}
        history.append(entry)
        print(json.dumps(entry), flush=True)
        if best is None or entry['val_bce'] < best[0]:
            best = (entry['val_bce'], epoch, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
    smoke = bool(args.max_rows or args.epochs)
    path = args.out / f'{args.arm}.pt'
    publish(path, lambda tmp: torch.save({
        'arm': 'tiles', 'value_arm': args.arm, **({'encoder': 'v3'} if encoder_of(spec) == 'v3' else {}),
        'state': best[2], 'mean': mean, 'sd': sd, 'size': size,
        'epoch': best[1], 'val_bce': best[0], 'config': cfg, 'train': ident, 'params': params, 'smoke': smoke,
        'init_from_sha256': init_sha256(cfg, spec) if reference is not None else None,
        'step0_parity': parity, 'peak_rss_bytes': peak_rss(),
        'provenance': provenance(), **storage}, tmp))
    return {'arm': args.arm, 'fit_rows': len(fit_rows), 'selection_val_rows': len(val_rows), 'chosen_epoch': best[1],
            'chosen_val_bce': best[0], 'history': history, 'params': params, 'device': str(device), 'smoke': smoke,
            'train': ident, 'model_sha256': sha256(path), 'seconds': time.monotonic() - started,
            'step0_parity': parity, 'peak_rss_bytes': peak_rss(),
            'provenance': provenance(), **storage}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DECL)
    parser.add_argument('--arm', required=True)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--max-rows', type=int, default=None, help='smoke only (per root)')
    parser.add_argument('--epochs', type=int, default=None, help='smoke only')
    import value_stream
    value_stream.add_arguments(parser)
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text())
    streaming = [f for f, on in (('--pin-root', args.pin_root), ('--require-all-rows', args.require_all_rows),
                                 ('--stride', args.stride != 1), ('--dedup', args.dedup),
                                 ('--max-shards', args.max_shards)) if on]
    if streaming and not args.stream:
        raise ValueError(f'{", ".join(streaming)} need --stream (the in-RAM path never strides, pins or proves)')
    if not args.stream and (args.require_all_rows or cfg.get('require_all_rows')):
        raise ValueError('require_all_rows is proved by --stream only')
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / f'{args.arm}-train.json'
    refuse_existing(output, args.out / f'{args.arm}.pt', *([args.out / 'DONE.json'] if args.stream else []))
    result = value_stream.train_stream(args, cfg) if args.stream else train(args, cfg)
    result.update({'config_sha256': sha256(args.config), 'script_sha256': sha256(__file__)})
    publish(output, lambda tmp: tmp.write_text(json.dumps(result, indent=1)))
    if args.stream:   # the learning loop's stage seal: binds the receipt and the checkpoint
        publish(args.out / 'DONE.json', lambda tmp: tmp.write_text(json.dumps({
            'kind': 'value-stream-done', 'arm': args.arm, 'model_sha256': result['model_sha256'],
            'receipt_sha256': sha256(output), 'smoke': result['smoke']}, indent=1)))
    print(json.dumps({k: v for k, v in result.items() if k != 'history'}, indent=1))
    return result


if __name__ == '__main__':
    main()
