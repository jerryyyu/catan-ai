"""T16 compact row storage (scripts/value_arms.py ``storage: compact-u8f16``): lossless, same batches, same fit."""
import json
import random
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
np = pytest.importorskip('numpy')
DECL = json.loads((ROOT / 'experiments' / 'value-arms.json').read_text())


def _real_rows(seed, games=3, every=7):
    """Encoder-v2 rows of real positions (heuristic self-play, actions phase), float16 as the shards store them."""
    from catan_ai.bots import HeuristicBot
    from catan_ai.encoding import encode_world
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    out = []
    for g in range(games):
        game = Game.new(['a', 'b', 'c', 'd'], seed + g)
        bots = [HeuristicBot(random.Random(seed * 10 + g * 4 + s)) for s in range(4)]
        for step in range(900):
            if game.winner is not None:
                break
            seat = game.current
            if step % every == 0 and game.phase == 'actions':
                out.append(encode_world(game, seat))
            game.apply(seat, bots[seat].choose(Observation.for_policy(game, seat, bots[seat]), seat))
    return np.asarray(out, np.float32).astype(np.float16)


def _root(tmp, name, lo, x, rows_per_game=3):
    """A train_value_v2 shard root over the given rows (``rows_per_game`` consecutive rows per game id)."""
    from value_shards import write_shard
    n = len(x) // rows_per_game
    out = tmp / f'{name}-shards'
    out.mkdir()
    decl = {'name': name, 'roots': [{'root': name}], 'point': name, 'stride': 1, 'max_turns': 1000,
            'shard_games': n, 'split': {'train': [lo, n], 'test': [lo + n, 1]}}
    rng = np.random.default_rng(lo)
    for split, (a, k) in decl['split'].items():
        res = []
        for i, s in enumerate(range(a, a + k)):
            rows = x[i * rows_per_game:(i + 1) * rows_per_game] if split == 'train' else x[:rows_per_game]
            res.append((s, [r.astype(np.float32) for r in rows], [int(rng.random() < .3) for _ in rows],
                        [(1, 0, 0., 0.)] * len(rows), 'h', False))
        write_shard(out, split, 0, list(range(a, a + k)), res)
    (out / 'DONE.json').write_text(json.dumps({'config': decl}))
    path = tmp / f'{name}.json'
    path.write_text(json.dumps(decl))
    return {'shards': str(out), 'declaration': str(path)}


def _cfg(tmp, storage=None):
    cfg = json.loads(json.dumps(DECL))
    cfg['roots'] = {'original': _root(tmp, 'a', 100, _real_rows(11)), 'roll': _root(tmp, 'b', 300, _real_rows(23))}
    cfg['selection'] = ['original']
    cfg['common'].update(validation_games=2, batch=8)
    cfg['arms'] = {'s1': {'data': ['original', 'roll'], 'phase': {'roll': 1}, 'weight': {'roll': 2.0}}}
    if storage:
        cfg['storage'] = storage
    return cfg


def _bits(a):
    return np.ascontiguousarray(a).view(np.uint16)


def _loaded(tmp_path, max_rows=None):
    from scripts import value_arms as va
    plain = _cfg(tmp_path)
    compact = {**plain, 'storage': 'compact-u8f16'}
    spec = plain['arms']['s1']
    roots = va.check_roots(plain, '/', spec['data'])
    return va, va.load(plain, spec, roots, max_rows, 0), va.load(compact, spec, roots, max_rows, 0)


@pytest.mark.parametrize('max_rows', [None, 10 ** 9])
def test_compact_decode_equals_the_float16_path(tmp_path, max_rows):
    """(a) Every row and column decodes to the float16 path's exact bits (bounded fill and the smoke path)."""
    va, (plain, ip), (compact, ic) = _loaded(tmp_path, max_rows)
    x, cx = plain[0], compact[0]
    assert isinstance(cx, va.CompactRows) and not isinstance(x, va.CompactRows)
    assert ip == ic and cx.shape == x.shape and cx.dtype == x.dtype == np.float16
    assert all(np.array_equal(a, b) for a, b in zip(plain[1:], compact[1:]))
    every = np.arange(len(x))
    assert np.array_equal(_bits(cx[every]), _bits(x))
    rng = np.random.default_rng(5)
    for _ in range(20):
        rows = np.sort(rng.choice(len(x), 17, replace=False))
        assert np.array_equal(_bits(cx[rows]), _bits(x[rows]))
    assert np.array_equal(_bits(cx[3:40]), _bits(x[3:40]))
    split = cx.split
    assert 0 < len(split['integer_columns']) < x.shape[1]          # real rows have both kinds
    assert split['integer_columns_sha256'] == va.columns_sha256(split['integer_columns'])
    assert set(split['per_root']) == {'original', 'roll'}
    ints = np.asarray(split['integer_columns'])
    assert np.array_equal(x[:, ints], np.floor(x[:, ints])) and x[:, ints].max() <= 255


def test_training_batches_and_fit_are_identical(tmp_path):
    """(b) Given the seed, the training batch tensors (standardization, decode, symmetry gather) and the trained
    checkpoint are identical between the float16 path and compact storage."""
    torch = pytest.importorskip('torch')
    from scripts import arch_bakeoff as ab
    from scripts.train_value_v2 import symmetry_index
    va, (plain, _), (compact, _) = _loaded(tmp_path)
    perms = symmetry_index(torch)
    fit = np.flatnonzero(~plain[4])
    m1, s1 = ab.standardization(torch, plain[0], fit, perms)
    m2, s2 = ab.standardization(torch, compact[0], fit, perms)
    assert torch.equal(m1, m2) and torch.equal(s1, s2)
    batches = []
    for x in (plain[0], compact[0]):
        gen, seq = torch.Generator().manual_seed(0), []
        for _ in range(2):
            for idx in torch.randperm(len(fit), generator=gen).split(8):
                rows = np.sort(fit[idx.numpy()])
                xb = ab.to_batch(torch, x, rows, m1, s1, 'cpu')
                pick = torch.randint(0, len(perms), (len(rows),), generator=gen)
                seq.append(torch.gather(xb, 1, perms[pick]))
        batches.append(seq)
    assert len(batches[0]) == len(batches[1]) > 4
    assert all(torch.equal(a, b) for a, b in zip(*batches))
    outs = {}
    for storage in ('float16', 'compact-u8f16'):
        (tmp_path / storage).mkdir()
        cfg = _cfg(tmp_path / storage, None if storage == 'float16' else storage)
        conf = tmp_path / storage / 'arms.json'
        conf.write_text(json.dumps(cfg))
        out = va.main(['--config', str(conf), '--arm', 's1', '--runs', '/', '--out', str(tmp_path / storage / 'o'),
                       '--device', 'cpu', '--epochs', '2'])
        outs[storage] = (out, torch.load(tmp_path / storage / 'o' / 's1.pt', weights_only=False))
    (a, pa), (b, pb) = outs['float16'], outs['compact-u8f16']
    assert 'storage' not in a and 'storage' not in pa                      # default receipts unchanged in shape
    assert b['storage']['storage'] == 'compact-u8f16' and pb['storage'] == b['storage']
    assert [(h['train_loss'], h['val_bce']) for h in a['history']] == [(h['train_loss'], h['val_bce']) for h in b['history']]
    assert torch.equal(pa['mean'], pb['mean']) and torch.equal(pa['sd'], pb['sd'])
    assert all(torch.equal(pa['state'][k], pb['state'][k]) for k in pa['state'])


def test_a_non_integer_value_never_goes_to_uint8():
    """(c) Fractions, negatives, -0.0, NaN, inf and values above 255 keep a column in float16; only whole values in
    [0, 255] go to uint8, and ``put`` refuses an integer column that later sees anything else."""
    from scripts import value_arms as va
    x = np.zeros((6, 10), np.float16)
    x[:, 0] = [0, 1, 2, 3, 4, 255]          # integer
    x[:, 1] = [0, 1, 2, 3, 4, 0.5]          # one fraction
    x[:, 2] = [0, 1, 2, 3, 4, -1]           # negative
    x[:, 3] = [0, 0, 0, 0, 0, -0.0]         # negative zero (uint8 would return +0.0)
    x[:, 4] = [0, 1, 2, 3, 4, np.nan]
    x[:, 5] = [0, 1, 2, 3, 4, np.inf]
    x[:, 6] = [0, 1, 2, 3, 4, 256]          # above uint8
    x[:, 7] = 1 / 19                        # a typical encoder fraction
    x[:, 8] = [0, 2, 4, 6, 8, 10]           # integer
    # column 9 all zeros: integer
    mask = va.integer_columns(x)
    assert mask.tolist() == [True, False, False, False, False, False, False, False, True, True]
    assert np.array_equal(va.integer_columns(x, chunk=2), mask)     # chunking does not change the split
    cx = va.CompactRows.from_array(x, mask)
    assert cx.u8.shape == (6, 3) and cx.f16.shape == (6, 7)
    assert np.array_equal(_bits(cx[np.arange(6)]), _bits(x))      # NaN, inf, -0.0 survive in float16 exactly
    for bad in (0.5, -0.0, 256, -1, np.nan):
        block = x.copy()
        block[5, 0] = bad          # in the second chunk
        with pytest.raises(ValueError, match='bit for bit'):
            cx.put(0, block, chunk=4)
    with pytest.raises(ValueError, match='float16'):
        va.integer_columns(x.astype(np.float32))
    with pytest.raises(ValueError, match='storage'):
        va.storage_of({'storage': 'u8'})
    assert va.storage_of({}) == 'float16'


def test_memory_accounting():
    """(d) Bytes held are one byte per integer cell plus two per fractional cell, in two owned arrays."""
    from scripts import value_arms as va
    n, width, n_frac = 1000, 1324, 106
    mask = np.ones(width, bool)
    mask[np.random.default_rng(0).choice(width, n_frac, replace=False)] = False
    cx = va.CompactRows(n, mask)
    assert cx.u8.base is None and cx.f16.base is None and cx.u8.flags.c_contiguous and cx.f16.flags.c_contiguous
    assert cx.nbytes == cx.u8.nbytes + cx.f16.nbytes == n * ((width - n_frac) + 2 * n_frac) == n * 1430
    cx.put(0, np.zeros((n, width), np.float16))
    record = va.storage_record(cx, {'r': mask})
    assert record['x_bytes'] == n * 1430 and record['bytes_per_row'] == 1430
    assert record['float16_bytes'] == n * width * 2 == n * 2648
    assert record['fractional_columns'] == n_frac and len(record['integer_columns']) == width - n_frac
    assert record['per_root']['r']['integer_columns'] == width - n_frac
    assert 1 - record['x_bytes'] / record['float16_bytes'] > 0.45   # the ~46% cut at the measured 106 columns


def _scatter_decode(cx, rows):
    """``CompactRows.__getitem__`` before the column-run decode (cd22f99): two fancy-index scatters."""
    u8, f16 = cx.u8[rows], cx.f16[rows]
    out = np.empty((len(u8), cx.shape[1]), np.float16)
    out[:, cx.int_cols] = u8
    out[:, cx.frac_cols] = f16
    return out


@pytest.mark.parametrize('pattern', ['random', 'all_int', 'all_frac', 'alternate', 'edges', 'empty'])
def test_column_run_decode_is_the_scatter_decode_bit_for_bit(pattern):
    """(e) The contiguous-column-run decode (Codex perf lead, runs/perf-offer-20261216-0725) returns exactly the
    two-scatter decode's bits for index arrays, slices and empty selections, on any integer/fractional mask, with
    -0.0, NaN, inf and subnormals in the float16 columns."""
    from scripts import value_arms as va
    rng = np.random.default_rng(476)
    width = 0 if pattern == 'empty' else 97
    mask = {'random': rng.random(width) < .8, 'all_int': np.ones(width, bool), 'all_frac': np.zeros(width, bool),
            'alternate': np.arange(width) % 2 == 0, 'edges': np.r_[False, np.ones(max(width - 2, 0), bool), False],
            'empty': np.zeros(0, bool)}[pattern]
    cx = va.CompactRows(300, mask)
    cx.u8[:] = rng.integers(0, 256, cx.u8.shape, dtype=np.uint8)
    cx.f16[:] = rng.standard_normal(cx.f16.shape).astype(np.float16)
    if cx.f16.size:
        cx.f16.flat[:4] = [-0.0, np.nan, np.inf, 6e-8]
    assert sum(d.stop - d.start for _, d, _ in cx.runs) == width
    assert len(cx.runs) == (0 if width == 0 else 1 + int((mask[1:] != mask[:-1]).sum()))
    for rows in (np.arange(300), np.sort(rng.choice(300, 64, replace=False)), rng.choice(300, 40),
                 slice(5, 200, 3), slice(0, 0), np.array([], int)):
        got, want = cx[rows], _scatter_decode(cx, rows)
        assert got.dtype == np.float16 and got.flags.c_contiguous and got.shape == want.shape
        assert np.array_equal(_bits(got), _bits(want))
