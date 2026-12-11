"""Unit, symmetry-invariance, and parity tests for scripts/train_recipe.py and training speedups."""
from argparse import Namespace
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))

import train_recipe as tr  # noqa: E402
from catan_ai.encoding import symmetry_permutations  # noqa: E402
from catan_ai.engine import Game  # noqa: E402


def test_concat_preallocated_matches_numpy_concatenate():
    rng = np.random.default_rng(7)
    parts = [
        {'x': rng.normal(size=(13, 8)).astype(np.float16), 'y': np.zeros(13, dtype=np.int8)},
        {'x': rng.normal(size=(0, 8)).astype(np.float16), 'y': np.zeros(0, dtype=np.int8)},
        {'x': rng.normal(size=(29, 8)).astype(np.float16), 'y': np.ones(29, dtype=np.int8)},
    ]
    for key in ('x', 'y'):
        got = tr.concat_preallocated(parts, key)
        want = np.concatenate([p[key] for p in parts])
        assert got.dtype == want.dtype
        assert np.array_equal(got, want)


def test_hex_pair_buckets_are_invariant_under_all_12_hex_symmetries():
    board = Game.new(list('abcd'), 0).board
    buckets, n_buckets = tr.hex_pair_buckets(board)
    assert buckets.shape == (24, 24)
    assert n_buckets > 20
    assert np.all(buckets >= 0) and np.all(buckets < n_buckets)

    # Derive the 19-tile permutation implied by each of the 12 encoder-v2 symmetries.
    perms = symmetry_permutations(board)
    assert len(perms) == 12
    for perm in perms:
        tile_perm = [perm[t * 8] // 8 for t in range(19)]
        assert sorted(tile_perm) == list(range(19))
        for i in range(19):
            for j in range(19):
                assert buckets[tile_perm[i], tile_perm[j]] == buckets[i, j]


def test_hl_gauss_targets_properties():
    edges = np.linspace(0.0, 10.0, 11)
    vals = np.array([-5.0, 0.0, 2.5, 5.0, 9.7, 20.0])
    probs = tr.hl_gauss_targets(vals, edges, sigma=0.75)
    assert probs.shape == (len(vals), 10)
    assert probs.dtype == np.float32
    assert np.all(probs >= 0.0)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    # Peak bin for interior values matches the value's bin.
    assert int(np.argmax(probs[2])) in (2, 3)
    assert int(np.argmax(probs[3])) in (4, 5)
    assert int(np.argmax(probs[0])) == 0
    assert int(np.argmax(probs[-1])) == 9


def test_fit_temperature_recovers_overconfident_logits():
    rng = np.random.default_rng(42)
    true_z = rng.normal(0.0, 1.5, size=8000)
    p = 1.0 / (1.0 + np.exp(-true_z))
    y = (rng.uniform(size=len(p)) < p).astype(np.float64)
    # Overconfident logits scaled by 2.5x -> optimal temperature should be ~2.5.
    temp, raw_nll, cal_nll = tr.fit_temperature(true_z * 2.5, y)
    assert cal_nll < raw_nll
    assert 2.0 < temp < 3.0


def test_sym_tile_index_exact_equivalence():
    torch = pytest.importorskip('torch')
    import arch_bakeoff as ab
    from train_value_v2 import symmetry_index

    board = ab.layout()
    perms = symmetry_index(torch)
    tidx = ab.tile_index(board)
    sym_tidx = torch.from_numpy(tr.sym_tile_index(perms.numpy(), tidx))
    assert sym_tidx.shape == (12, 19, 116)

    rng = torch.Generator().manual_seed(0)
    x = torch.randn(32, ab.WIDTH, generator=rng)
    pick = torch.randint(0, 12, (32,), generator=rng)

    ref = torch.gather(x, 1, perms[pick])[:, torch.from_numpy(tidx)]
    flat = sym_tidx[pick].reshape(32, -1)
    got = torch.gather(x, 1, flat).reshape(32, 19, 116)
    assert torch.equal(got, ref)


def test_tiles_upgraded_multi_head_hex_bias_ema_and_decoupled_wd():
    torch = pytest.importorskip('torch')
    import arch_bakeoff as ab

    board = ab.layout()
    net = tr.make_tiles_upgraded(
        torch, board,
        size={'d': 32, 'heads': 4, 'mlp': 64, 'layers': 2, 'dropout': 0.0},
        multi_head=True, hex_bias=True,
    )
    net.eval()
    x = torch.randn(8, ab.WIDTH)
    pick = torch.randint(0, 12, (8,))
    win_logits, turns_pred = net(x, sym_pick=pick)
    assert win_logits.shape == (8, 4)
    assert turns_pred.shape == (8,)

    # Exact identity between binary win_logit and softmax P(seat 0 wins).
    probs = torch.softmax(win_logits, dim=-1)
    bin_p = torch.sigmoid(net.win_logit(win_logits))
    assert torch.allclose(bin_p, probs[:, 0], atol=1e-6)

    # Decoupled weight decay separates 2D weights from biases/norms/embeddings/rel_bias.
    groups = tr.decoupled_param_groups(net, 0.05)
    assert len(groups) == 2
    assert groups[0]['weight_decay'] == 0.05 and groups[1]['weight_decay'] == 0.0
    no_decay_ids = {id(p) for p in groups[1]['params']}
    for name, p in net.named_parameters():
        if 'rel_bias' in name or 'norm' in name or name in ('pos', 'kind') or name.endswith('bias'):
            assert id(p) in no_decay_ids

    # ModelEMA updates and restores original weights cleanly.
    opt, sched, fused_active = tr.make_fast_optimizer(
        torch, net, optimizer='adamw', lr=1e-3, weight_decay=0.05, steps=4, decoupled=True, fused=True,
    )
    assert isinstance(fused_active, bool)
    # Refuses silently swapping Adam -> AdamW when decoupled/fused is requested.
    with pytest.raises(ValueError, match='refusing'):
        tr.make_fast_optimizer(torch, net, optimizer='adam', lr=1e-3, weight_decay=0.05, steps=4, fused=True)
    # CPU fallback with fused=True and decoupled=False must never raise empty-parameter error.
    opt_cpu, _, fused_cpu = tr.make_fast_optimizer(
        torch, net.cpu(), optimizer='adamw', lr=1e-3, weight_decay=0.05, steps=4, decoupled=False, fused=True,
    )
    assert fused_cpu is False and len(opt_cpu.param_groups[0]['params']) > 0
    # make_net accepts size and phase for tiles_multi.
    net_phase = ab.make_net(
        torch, 'tiles_multi', board,
        size={'d': 32, 'heads': 4, 'mlp': 64, 'layers': 1, 'dropout': 0.0},
        phase=True,
    )
    w_p, _ = net_phase(x, phase=torch.ones(len(x)))
    assert w_p.shape == (8, 4)
    ema = tr.ModelEMA(torch, net, decay=0.9)
    net.train()
    before = {k: v.clone() for k, v in net.state_dict().items()}
    w_out, t_out = net(x)
    loss = torch.nn.functional.cross_entropy(w_out, torch.zeros(8, dtype=torch.long)) + (t_out ** 2).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    sched.step()
    ema.update(net)
    after = {k: v.clone() for k, v in net.state_dict().items()}
    assert any(not torch.equal(before[k], after[k]) for k in before if before[k].is_floating_point())
    with ema.apply(net):
        ema_w = net.tile.weight.clone()
        assert not torch.equal(ema_w, after['tile.weight'])
    assert torch.equal(net.tile.weight, after['tile.weight'])


def test_finetune_batch_decision_indices_matches_torch_isin():
    torch = pytest.importorskip('torch')
    import finetune_value_v2 as ft

    items = [
        (0, [{'won_now': False, 'x': [1.0, 2.0], 'wins': 1, 'playouts': 4},
             {'won_now': True, 'x': [3.0, 4.0], 'wins': 4, 'playouts': 4},
             {'won_now': False, 'x': [5.0, 6.0], 'wins': 2, 'playouts': 4}]),
        (1, [{'won_now': False, 'x': [7.0, 8.0], 'wins': 3, 'playouts': 4}]),
        (2, [{'won_now': True, 'x': [9.0, 10.0], 'wins': 4, 'playouts': 4}]),
        (3, [{'won_now': False, 'x': [11.0, 12.0], 'wins': 0, 'playouts': 4},
             {'won_now': False, 'x': [13.0, 14.0], 'wins': 2, 'playouts': 4}]),
    ]
    dx, drate, dseg, dn, offsets = ft.decision_tensors(torch, items)
    pick_ids = [0, 2, 3]
    rows, remapped = ft.batch_decision_indices(torch, pick_ids, offsets)

    pick_t = torch.tensor(pick_ids)
    mask = torch.isin(dseg, pick_t)
    remap = torch.full((dn,), -1, dtype=torch.long)
    remap[pick_t] = torch.arange(len(pick_t))
    assert torch.equal(dx.index_select(0, rows), dx[mask])
    assert torch.equal(drate.index_select(0, rows), drate[mask])
    assert torch.equal(remapped, remap[dseg[mask]])


def test_device_stats_and_batchers_on_available_device():
    torch = pytest.importorskip('torch')
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    stats = tr.DeviceStats(torch, device, ('loss', 'count'))
    stats.add('loss', torch.tensor(2.5, device=device), 4.0)
    stats.add('count', 4.0)
    vals = stats.values()
    assert abs(vals['loss'] - 10.0) < 1e-5
    assert abs(vals['count'] - 4.0) < 1e-5

    rng = np.random.default_rng(1)
    x_np = rng.normal(size=(40, 16)).astype(np.float16)
    y = torch.from_numpy(rng.integers(0, 2, size=40).astype(np.float32))
    fit = np.arange(30)
    mean, sd = torch.zeros(16), torch.ones(16)
    for cls in (tr.ResidentBatcher, tr.PrefetchBatcher):
        b = cls(torch, x_np, fit, mean, sd, device, {'y': y})
        total = 0
        for xb, ex in b.iter_batches(12, torch.Generator().manual_seed(0)):
            assert xb.device.type == device.type
            assert ex['y'].device.type == device.type
            total += len(xb)
        assert total == 30


def test_prefetch_batcher_early_close_does_not_deadlock():
    torch = pytest.importorskip('torch')
    import time

    rng = np.random.default_rng(2)
    x_np = rng.normal(size=(200, 16)).astype(np.float16)
    y = torch.from_numpy(rng.integers(0, 2, size=200).astype(np.float32))
    batcher = tr.PrefetchBatcher(
        torch, x_np, np.arange(200), torch.zeros(16), torch.ones(16),
        torch.device('cpu'), {'y': y}, depth=1,
    )
    it = batcher.iter_batches(8, torch.Generator().manual_seed(0))
    xb, _ = next(it)
    assert len(xb) == 8
    t0 = time.monotonic()
    it.close()
    assert time.monotonic() - t0 < 2.0



@pytest.mark.parametrize('explicit', [False, True])
def test_gate_refuses_undeclared_tiles_multi(tmp_path, explicit):
    import arch_bakeoff

    (tmp_path / 'base.pt').touch()
    if not explicit:
        (tmp_path / 'tiles_multi.pt').touch()
    args = Namespace(out=tmp_path, arm='tiles_multi' if explicit else None, device='cpu')
    with pytest.raises(ValueError, match='tiles_multi has no predeclared gate'):
        arch_bakeoff.gate(args, {})
    assert not (tmp_path / 'gate.json').exists()
