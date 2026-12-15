"""Tiles plan-ranking head (experiments/tiles-policy-head.json): ranking loss, lambda = 0 value step, serving hook."""
import json
import math
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

DECL = json.loads((ROOT / 'experiments' / 'tiles-policy-head.json').read_text())


# ------------------------------------------------------------------------------------------ declaration (no numpy)
def test_declaration_pins_lambda_bar_and_disjoint_dev():
    assert DECL['rank']['lambda'] == 1.0 and DECL['arms']['t12s']['init_from'] == 'reference'
    assert DECL['bar']['search_agreement']['diff_lo_gt'] == 0.0
    assert DECL['bar']['value_retention']['tests'] == {'original': -0.005, 'onpolicy': -0.005, 't13': -0.005}
    bulk = json.loads((ROOT / 'experiments' / 's0-bulk.json').read_text())
    assert DECL['data']['s0_split'] == {k: bulk['split'][k] for k in ('train', 'dev')}
    assert bulk['afterstates'] is True
    (t0, tn), (d0, _dn) = DECL['data']['s0_split']['train'], DECL['data']['s0_split']['dev']
    assert t0 + tn <= d0  # rank validation games come from TRAIN, never DEV
    assert DECL['rank']['validation_games'] < tn


# ------------------------------------------------------------------------------------------ prior hook (no numpy)
class _Head:
    def scores(self, rows):
        return [r[0] for r in rows]


def test_head_prior_groups_plans_by_first_move(monkeypatch):
    import tiles_prior_seat as seat
    a, b, c = ({'type': 'build_road', 'edge': [i, i + 1]} for i in range(3))
    moves = [{'type': 'end_turn'}, a, b, c]
    scored = [([a], 0., None), ([a, b], 0., None), ([b], 0., None), ([], 0., None), ([c, a], math.inf, None)]
    spans = [([[1.0]], [1.0]), ([[2.0]], [1.0]), ([[0.5], [1.5]], [.25, .75]), ([[-1.0]], [1.0]), ([], [])]
    monkeypatch.setattr(seat, 'plan_rows', lambda view, s, sc: spans)
    out = seat.head_prior(_Head(), None, 0, scored, moves)
    la = math.log(math.exp(1.0) + math.exp(2.0))
    lb, le = .25 * .5 + .75 * 1.5, -1.0
    norm = math.log(math.exp(la) + math.exp(lb) + math.exp(le))
    assert out[1] == pytest.approx(la - norm) and out[2] == pytest.approx(lb - norm)
    assert out[0] == pytest.approx(le - norm)
    assert out[3] == pytest.approx(max(out[:3]))  # an immediate win's move carries no penalty
    assert sum(math.exp(v) for v in out[:3]) == pytest.approx(1.0)


def test_head_prior_fills_unplanned_moves_with_the_minimum(monkeypatch):
    import tiles_prior_seat as seat
    a = {'type': 'build_road', 'edge': [0, 1]}
    moves = [{'type': 'end_turn'}, a, {'type': 'build_road', 'edge': [1, 2]}]
    monkeypatch.setattr(seat, 'plan_rows', lambda view, s, sc: [([[0.0]], [1.0]), ([[3.0]], [1.0])])
    out = seat.head_prior(_Head(), None, 0, [([], 0., None), ([a], 0., None)], moves)
    assert out[2] == min(out[:2]) and len(out) == len(moves)


def test_unpinned_checkpoint_is_refused():
    import tiles_prior_seat as seat
    with pytest.raises(ValueError):
        seat.load_head('runs/tiles-policy-head-v1/t12s.pt')


# ------------------------------------------------------------------------------------------ ranking loss (torch)
def test_menu_ce_on_a_toy_menu():
    torch = pytest.importorskip('torch')
    import train_tiles_policy as tp
    # decision 0: plans p0,p1 share move g0; p2 -> g1 (purchase plan, two weighted rows). decision 1: p3 -> g2, p4 -> g3
    scores = torch.tensor([1.0, 2.0, 0.0, 2.0, 0.5, -1.0], dtype=torch.float64)
    weight = torch.tensor([1, 1, .25, .75, 1, 1], dtype=torch.float64)
    row_plan = torch.tensor([0, 1, 2, 2, 3, 4])
    plan_group = torch.tensor([0, 0, 1, 2, 3])
    logits = tp.menu_logits(torch, scores, weight, row_plan, plan_group, 4)
    g0, g1 = math.log(math.e + math.e ** 2), .75 * 2.0
    assert logits.tolist() == pytest.approx([g0, g1, .5, -1.0])
    ce = tp.menu_ce(torch, logits, torch.tensor([0, 0, 1, 1]), torch.tensor([1, 2]), 2)
    want = ((math.log(math.exp(g0) + math.exp(g1)) - g1) + (math.log(math.exp(.5) + math.exp(-1.)) - .5)) / 2
    assert float(ce) == pytest.approx(want)
    s = scores.clone().requires_grad_()
    tp.menu_ce(torch, tp.menu_logits(torch, s, weight, row_plan, plan_group, 4), torch.tensor([0, 0, 1, 1]),
               torch.tensor([1, 2]), 2).backward()
    assert torch.isfinite(s.grad).all() and float(s.grad[2]) < 0 and float(s.grad[0]) > 0


def _rows(torch, n=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 1324, generator=g), (torch.rand(n, generator=g) > .5).float()


def test_lambda_zero_reproduces_the_t12s_value_step():
    torch = pytest.importorskip('torch')
    import arch_bakeoff as ab
    import train_tiles_policy as tp
    from train_value_v2 import make_optimizer
    common = {**DECL['common'], **DECL['arms']['t12s']['common']}
    torch.manual_seed(5)
    joint = tp.make_policy_net(torch)
    plain = ab.make_net(torch, 'tiles', ab.layout())
    plain.load_state_dict(joint.value.state_dict())
    oj, sj = make_optimizer(torch, joint, common, 10)
    op, sp = make_optimizer(torch, plain, common, 10)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    rx, _ = _rows(torch, 12, seed=9)
    rank_inputs = lambda: (joint(rx)[1][:4], torch.tensor([0, 0, 1, 1]), torch.tensor([0, 2]), 2)  # noqa: E731
    for step in range(3):
        x, y = _rows(torch, seed=step)
        w = torch.ones(len(y))
        torch.manual_seed(100 + step)  # same dropout masks for both nets
        loss_j, rank_loss = tp.joint_loss(torch, joint.train(), x, y, w, 0.0, rank_inputs)
        torch.manual_seed(100 + step)
        loss_p = (bce(plain.train()(x), y, reduction='none') * w).sum() / w.sum()  # value_arms.train's step
        assert rank_loss is None and torch.equal(loss_j, loss_p)
        for opt, sched, loss in ((oj, sj, loss_j), (op, sp, loss_p)):
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    after = joint.value.state_dict()
    assert all(torch.equal(after[k], v) for k, v in plain.state_dict().items())


def test_positive_lambda_moves_the_trunk():
    torch = pytest.importorskip('torch')
    import train_tiles_policy as tp
    torch.manual_seed(5)
    net = tp.make_policy_net(torch).eval()
    x, y = _rows(torch, 16)
    rx, _ = _rows(torch, 6, seed=3)
    inputs = lambda: (net(rx)[1][:4], torch.tensor([0, 0, 1, 1]), torch.tensor([1, 3]), 2)  # noqa: E731
    loss, rank_loss = tp.joint_loss(torch, net, x, y, torch.ones(16), 1.0, inputs)
    loss.backward()
    assert rank_loss is not None and float(net.value.encoder.layers[0].linear1.weight.grad.abs().sum()) > 0
    assert float(net.rank[0].weight.grad.abs().sum()) > 0


# ------------------------------------------------------------------------------------------ S0 afterstates -> rank arrays
def _shard(tmp_path, decisions):
    """A synthetic S0 shard: (plans as (first_move, raw), chosen, n rows per plan) per decision."""
    np = pytest.importorskip('numpy')
    from scripts import s0_recorder as s0
    rows, items = [], []
    for i, (plans, chosen, spans) in enumerate(decisions):
        rows.append({'seed': 31210000, 'decision_index': i, 'kind': 'searched', 'chosen': chosen,
                     'first_moves': [m for m, _ in plans],
                     'plans': [{'first_move': m, 'raw': r, 'log_prior': -float(m)} for m, r in plans]})
        for p, k in enumerate(spans):
            items.extend((31210000, i, p, 1.0 / k, np.full(1324, i + p / 10)) for _ in range(k))
    d = tmp_path / 'train' / '000'
    d.mkdir(parents=True)
    (d / 'sidecar.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    meta = s0.write_afterstates(d / 'afterstates.npz', items)
    (d / 'manifest.json').write_text(json.dumps({'afterstates': meta, 'games': [{'seed': 31210000}],
                                                 'sidecar': {'path': 'sidecar.jsonl', 'sha256': _sha(d / 'sidecar.jsonl')}}))
    return d


def _sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_load_rank_builds_first_move_groups(tmp_path):
    pytest.importorskip('numpy')
    import train_tiles_policy as tp
    d = _shard(tmp_path, [
        ([(0, -1.0), (2, -.5), (2, -.4), (1, -.9)], 2, [1, 1, 2, 1]),   # contested: groups 0, 2, 1
        ([(0, -1.0), (3, 'inf')], 1, [1, 0]),                           # immediate win chosen: dropped
        ([(1, -1.0), (2, -.2)], 0, [1, 3]),                              # contested, purchase plan with 3 rows
    ])
    rank = tp.load_rank([d])
    assert rank['game'].tolist() == [31210000, 31210000] and rank['decision_index'].tolist() == [0, 2]
    assert rank['group_move'].tolist() == [0, 2, 1, 1, 2]
    assert rank['target_group'].tolist() == [1, 3]
    assert rank['group_prior'].tolist() == [0., -2., -1., -1., -2.]
    assert rank['plan_group'].tolist() == [0, 1, 1, 2, 3, 4]
    assert len(rank['x']) == 5 + 4 and rank['weight'][-3:].tolist() == pytest.approx([1 / 3] * 3)
    rows, w, rp, pg, gd, tg, ng = tp.rank_batch(rank, [1])
    assert rows.tolist() == [5, 6, 7, 8] and rp.tolist() == [0, 1, 1, 1] and pg.tolist() == [0, 1]
    assert gd.tolist() == [0, 0] and tg.tolist() == [0] and ng == 2


def _rank_batch_with_maps(rank, decisions):
    """rank_batch as reviewed at 4c918db: corpus-sized -1-filled id -> local maps built every step."""
    import numpy as np
    decisions = np.sort(np.asarray(decisions, np.int64))
    rows = np.concatenate([np.arange(a, b) for a, b in zip(rank['row_start'][decisions], rank['row_stop'][decisions])])
    plans = np.concatenate([np.arange(a, b) for a, b in zip(rank['plan_start'][decisions], rank['plan_stop'][decisions])])
    groups = np.concatenate([np.arange(a, b) for a, b in zip(rank['group_start'][decisions], rank['group_stop'][decisions])])
    plan_local = np.full(int(plans.max()) + 1, -1, np.int64)
    plan_local[plans] = np.arange(len(plans))
    group_local = np.full(int(groups.max()) + 1, -1, np.int64)
    group_local[groups] = np.arange(len(groups))
    dec_local = np.full(int(decisions.max()) + 1, -1, np.int64)
    dec_local[decisions] = np.arange(len(decisions))
    return (rows, rank['weight'][rows], plan_local[rank['row_plan'][rows]], group_local[rank['plan_group'][plans]],
            dec_local[rank['group_decision'][groups]], group_local[rank['target_group'][decisions]], len(groups))


def _index_corpus(n_decisions, seed):
    """load_rank's index arrays (no x) with S0-like structure: 2-7 first moves, 1-2 plans each, 15% multi-row plans."""
    np = pytest.importorskip('numpy')
    rng = np.random.default_rng(seed)
    k = rng.integers(2, 8, n_decisions)
    group_decision = np.repeat(np.arange(n_decisions), k)
    per_group = rng.integers(1, 3, len(group_decision))
    plan_group = np.repeat(np.arange(len(group_decision)), per_group)
    per_plan = np.where(rng.random(len(plan_group)) < .85, 1, rng.integers(2, 5, len(plan_group)))
    row_plan = np.repeat(np.arange(len(plan_group)), per_plan)
    gstop, pstop = np.cumsum(k), np.cumsum(np.add.reduceat(per_group, np.r_[0, np.cumsum(k)[:-1]]))
    rstop = np.cumsum(per_plan)[pstop - 1]
    starts = lambda stop: np.r_[0, stop[:-1]]  # noqa: E731
    return {'weight': (1.0 / per_plan[row_plan]).astype(np.float32), 'row_plan': row_plan, 'plan_group': plan_group,
            'group_decision': group_decision, 'target_group': starts(gstop) + rng.integers(0, k),
            'row_start': starts(rstop), 'row_stop': rstop, 'plan_start': starts(pstop), 'plan_stop': pstop,
            'group_start': starts(gstop), 'group_stop': gstop}


def test_rank_batch_searchsorted_equals_the_corpus_maps():
    np = pytest.importorskip('numpy')
    import train_tiles_policy as tp
    rank = _index_corpus(20000, seed=3)
    assert (rank['group_decision'][rank['target_group']] == np.arange(20000)).all()
    rng = np.random.default_rng(4)
    batches = [rng.permutation(20000)[:n] for n in (1, 2, 403, 468, 2048, 5000)] + [np.arange(19000, 20000), [19999], [0]]
    for decisions in batches:
        new, old = tp.rank_batch(rank, decisions), _rank_batch_with_maps(rank, decisions)
        assert new[-1] == old[-1]
        for a, b in zip(new[:-1], old[:-1]):
            assert a.dtype == b.dtype and np.array_equal(a, b)
        assert min(a.min() for a in new[2:-1]) >= 0


def _contested(tmp_path):
    return _shard(tmp_path, [([(0, -1.0), (2, -.5), (1, -.9)], 1, [1, 2, 1]), ([(1, -1.0), (2, -.2)], 0, [1, 1])])


def test_load_rank_refuses_tampered_afterstates(tmp_path):
    """Codex's #445 repro: x changed without updating the NPZ hash."""
    np = pytest.importorskip('numpy')
    import train_tiles_policy as tp
    d = _contested(tmp_path)
    with np.load(d / 'afterstates.npz') as a:
        arrays = {k: a[k] for k in a.files}
    arrays['x'] = arrays['x'] + np.float16(1)
    np.savez(d / 'afterstates.npz', **arrays)
    with pytest.raises(ValueError, match='sha256'):
        tp.load_rank([d])


def test_load_rank_refuses_the_same_shard_twice(tmp_path):
    """Codex's #445 repro: one shard supplied twice (directly, and as a copy under another name)."""
    pytest.importorskip('numpy')
    import shutil
    import train_tiles_policy as tp
    d = _contested(tmp_path)
    assert len(tp.load_rank([d])['game']) == 2
    with pytest.raises(ValueError, match='twice'):
        tp.load_rank([d, d])
    shutil.copytree(d, d.parent / '001')
    with pytest.raises(ValueError, match='duplicate'):
        tp.load_rank([d, d.parent / '001'])


def test_load_rank_refuses_a_tampered_sidecar_and_foreign_rows(tmp_path):
    pytest.importorskip('numpy')
    import train_tiles_policy as tp
    d = _contested(tmp_path)
    m = json.loads((d / 'manifest.json').read_text())
    (d / 'manifest.json').write_text(json.dumps({**m, 'games': [{'seed': 31210001}]}))
    with pytest.raises(ValueError, match='outside the shard'):
        tp.load_rank([d])
    (d / 'manifest.json').write_text(json.dumps(m))
    with (d / 'sidecar.jsonl').open('a') as f:
        f.write('\n')
    with pytest.raises(ValueError, match='sha256'):
        tp.load_rank([d])


# ------------------------------------------------------------------------------------------ sealed S0 bulk layout
PRODUCER = 'a' * 40


def _s0cfg():
    cfg = json.loads((ROOT / 'experiments' / 's0-bulk.json').read_text())
    return {**cfg, 'split': {'train': [100, 4], 'dev': [200, 2], 'reserve': [300, 2]}, 'shard_games': 2,
            'shards': {'train': 2, 'dev': 1}}


def _bulk(tmp_path, cfg, producer=PRODUCER):
    """A synthetic sealed S0 bulk root: every declared shard with a full manifest, one contested decision per game."""
    np = pytest.importorskip('numpy')
    from scripts import s0_recorder as s0
    for role in cfg['shard_roles']:
        for k in range(cfg['shards'][role]):
            start, count = cfg['split'][role][0] + 2 * k, 2
            d = tmp_path / role / f'{k:03d}'
            d.mkdir(parents=True)
            rows, items = [], []
            for seed in range(start, start + count):
                rows.append({'seed': seed, 'decision_index': 0, 'kind': 'searched', 'chosen': 1, 'first_moves': [0, 1],
                             'plans': [{'first_move': m, 'raw': -1.0, 'log_prior': -1.0} for m in (0, 1)]})
                items += [(seed, 0, p, 1.0, np.full(1324, seed % 7 + p)) for p in (0, 1)]
            (d / 'sidecar.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
            (d / 'replay.actions.jsonl.gz').write_bytes(b'replay %d' % start)
            after = s0.write_afterstates(d / 'afterstates.npz', items)
            manifest = {
                'schema': 'catan-s0-search-sidecar-v1', 'revision': {'head': producer, 'dirty': False}, 'config': cfg,
                'backend': 'cython', 'policy': cfg['policy'], 'rotation': 0, 'truncated': 0,
                'shard': {'role': role, 'index': k, 'shard_games': 2}, 'seed_split': {role: [start, count]},
                'games': [{'seed': g, 'winner': 0, 'truncated': False, 'searched': 1} for g in range(start, start + count)],
                'tiles_dtype': 'float32', 'tiles_accel': True, 'tiles_kernel': {'binary': 'k.so', 'sha256': 'k'},
                'bot_identity': {'net_dtypes': {'setup_net': 'float32', 'value_net': 'float32'}},
                'replay': {'path': 'replay.actions.jsonl.gz', 'sha256': _sha(d / 'replay.actions.jsonl.gz')},
                'sidecar': {'path': 'sidecar.jsonl', 'sha256': _sha(d / 'sidecar.jsonl'), 'rows': len(rows)},
                'afterstates': after}
            (d / 'manifest.json').write_text(json.dumps(manifest))
    return tmp_path


def _rewrite(d, **changes):
    m = json.loads((d / 'manifest.json').read_text())
    (d / 'manifest.json').write_text(json.dumps({**m, **changes}))


def test_validate_s0_accepts_the_declared_layout_and_its_index(tmp_path):
    import train_tiles_policy as tp
    cfg = _s0cfg()
    root = _bulk(tmp_path, cfg)
    train = tp.validate_s0(root, 'train', s0cfg=cfg, producer=PRODUCER)
    dev = tp.validate_s0(root, 'dev', s0cfg=cfg, producer=PRODUCER)
    assert [(e['dir'], e['start'], e['count']) for e in train + dev] == [('train/000', 100, 2), ('train/001', 102, 2),
                                                                        ('dev/000', 200, 2)]
    index = {'producer': PRODUCER, 'shards': train + dev}
    assert tp.validate_s0(root, 'train', index, s0cfg=cfg, producer=PRODUCER) == train
    rank = tp.load_rank([root / e['dir'] for e in train])
    assert sorted(rank['game'].tolist()) == [100, 101, 102, 103]
    stale = {'producer': PRODUCER, 'shards': [dict(train[0], manifest_sha256='0' * 64), train[1]]}
    with pytest.raises(ValueError, match='sealed index'):
        tp.validate_s0(root, 'train', stale, s0cfg=cfg, producer=PRODUCER)
    with pytest.raises(ValueError, match='another producer'):
        tp.validate_s0(root, 'train', {**index, 'producer': 'b' * 40}, s0cfg=cfg, producer=PRODUCER)


def test_validate_s0_refuses_a_missing_shard(tmp_path):
    import shutil
    import train_tiles_policy as tp
    cfg = _s0cfg()
    root = _bulk(tmp_path, cfg)
    shutil.rmtree(root / 'train' / '001')
    with pytest.raises(ValueError, match='missing'):
        tp.validate_s0(root, 'train', s0cfg=cfg, producer=PRODUCER)
    (root / 'train' / '001').mkdir()  # an empty stand-in has no manifest
    with pytest.raises(FileNotFoundError):
        tp.validate_s0(root, 'train', s0cfg=cfg, producer=PRODUCER)


def test_validate_s0_refuses_a_duplicate_standing_in_for_a_missing_shard(tmp_path):
    """Codex's #445 note: replacing a missing shard with a copy of another must not pass the count check."""
    import shutil
    import train_tiles_policy as tp
    cfg = _s0cfg()
    root = _bulk(tmp_path, cfg)
    shutil.rmtree(root / 'train' / '001')
    shutil.copytree(root / 'train' / '000', root / 'train' / '001')
    with pytest.raises(ValueError, match='role, seed_split, seeds'):
        tp.validate_s0(root, 'train', s0cfg=cfg, producer=PRODUCER)
    _rewrite(root / 'train' / '001', shard={'role': 'train', 'index': 1, 'shard_games': 2})
    with pytest.raises(ValueError, match='seed_split, seeds'):
        tp.validate_s0(root, 'train', s0cfg=cfg, producer=PRODUCER)
    (root / 'extra').mkdir()
    shutil.copytree(root / 'train' / '000', root / 'train' / '002')
    with pytest.raises(ValueError, match='unexpected'):
        tp.validate_s0(root, 'train', s0cfg=cfg, producer=PRODUCER)


def test_validate_s0_refuses_hash_mismatches(tmp_path):
    np = pytest.importorskip('numpy')
    import train_tiles_policy as tp
    cfg = _s0cfg()
    root = _bulk(tmp_path, cfg)
    d = root / 'train' / '001'
    with np.load(d / 'afterstates.npz') as a:
        arrays = {k: a[k] for k in a.files}
    arrays['x'][0, 0] += 1
    np.savez(d / 'afterstates.npz', **arrays)
    with pytest.raises(ValueError, match='afterstates.npz sha256'):
        tp.validate_s0(root, 'train', s0cfg=cfg, producer=PRODUCER)
    d = root / 'dev' / '000'
    (d / 'replay.actions.jsonl.gz').write_bytes(b'other')
    with pytest.raises(ValueError, match='replay.actions.jsonl.gz sha256'):
        tp.validate_s0(root, 'dev', s0cfg=cfg, producer=PRODUCER)


def test_validate_s0_refuses_wrong_producer_role_or_truncation(tmp_path):
    import shutil
    import train_tiles_policy as tp
    cfg = _s0cfg()
    root = _bulk(tmp_path, cfg)
    with pytest.raises(ValueError, match='producer'):
        tp.validate_s0(root, 'train', s0cfg=cfg, producer='b' * 40)
    _rewrite(root / 'train' / '000', revision={'head': PRODUCER, 'dirty': True})
    with pytest.raises(ValueError, match='producer'):
        tp.validate_s0(root, 'train', s0cfg=cfg, producer=PRODUCER)
    shutil.rmtree(root / 'train')
    _bulk(tmp_path / 'b', cfg)
    shutil.copytree(tmp_path / 'b' / 'train', root / 'train')
    _rewrite(root / 'train' / '001', truncated=1)
    with pytest.raises(ValueError, match='truncated'):
        tp.validate_s0(root, 'train', s0cfg=cfg, producer=PRODUCER)
    shutil.rmtree(root / 'dev' / '000')
    shutil.copytree(tmp_path / 'b' / 'train' / '000', root / 'dev' / '000')  # a TRAIN shard filed as DEV
    with pytest.raises(ValueError, match='role'):
        tp.validate_s0(root, 'dev', s0cfg=cfg, producer=PRODUCER)
    with pytest.raises(ValueError, match='not a produced'):
        tp.validate_s0(root, 'reserve', s0cfg=cfg, producer=PRODUCER)


def test_training_and_s0dev_refuse_an_unsealed_root(tmp_path):
    pytest.importorskip('numpy')
    import train_tiles_policy as tp
    with pytest.raises(ValueError, match='no sealed S0 index'):
        tp.load_index(tmp_path)


# ------------------------------------------------------------------------------------------ two arms (2026-12-14)
def test_two_arms_share_one_recipe_and_differ_only_in_the_trunk():
    t12s, t15c = DECL['arms']['t12s'], DECL['arms']['t15c']
    assert set(DECL['arms']) == {'t12s', 't15c'}
    assert {k: v for k, v in t12s.items() if k not in ('purpose', 'init_from')} == \
        {k: v for k, v in t15c.items() if k not in ('purpose', 'init_from')}
    assert (t12s['init_from'], t15c['init_from']) == ('reference', 'reference_t15c')
    assert DECL['reference']['pt_sha256'].startswith('570f2b3d')  # served T12s (Release 14)
    meta = json.loads((ROOT / 'checkpoints' / 'value-t15c.meta.json').read_text())
    ref = DECL['reference_t15c']
    assert (meta['pt_sha256'], meta['npz_sha256']) == (ref['pt_sha256'], ref['npz_sha256'])
    # the S0 rows feed this trunk: same 1,324 raw encoder features (standardized by its own mean/sd), 24 tokens
    assert meta['arrays']['mean'] == meta['arrays']['sd'] == [1324] and meta['arrays']['types'] == [24]


def test_arm_reference_and_bonferroni_over_two_arms():
    import train_tiles_policy as tp
    assert tp.arm_reference(DECL, 't12s') is DECL['reference']
    assert tp.arm_reference(DECL, 't15c') is DECL['reference_t15c']
    with pytest.raises(ValueError, match='not a declared reference'):
        tp.arm_reference({**DECL, 'arms': {'x': {'init_from': 'served'}}}, 'x')
    assert tp.S0_WIDTH == 1324
    mult = DECL['bar']['multiplicity']
    assert mult['arms'] == sorted(DECL['arms'])
    assert mult['search_agreement_alpha'] == .05 / 2 and mult['value_retention_pct'] == .01 / 2


def test_cluster_boot_uses_the_corrected_interval():
    np = pytest.importorskip('numpy')
    import tiles_policy_eval as ev
    rng = np.random.default_rng(0)
    per_game = (rng.normal(.02, .3, 500), np.ones(500))
    wide = ev.cluster_boot(per_game, 4000, 17207, DECL['bar']['multiplicity']['search_agreement_alpha'])
    plain = ev.cluster_boot(per_game, 4000, 17207)
    assert wide['lo'] < plain['lo'] and wide['hi'] > plain['hi'] and wide['point'] == plain['point']
    assert wide['alpha'] == .025


def test_screens_rule_is_declared_before_training():
    rule = DECL['screens']
    assert set(rule['configs']) == set(DECL['arms'])
    for arm, path in rule['configs'].items():
        screen = json.loads((ROOT / path).read_text())
        assert screen['status'] == 'predeclared' and screen['family']['siblings'] == sorted(
            Path(p).stem for p in rule['configs'].values())
        assert screen['multiplicity'] == 2 and screen['analysis']['alpha'] == .025
        gate, = screen['gates']
        assert (gate['field'], gate['min_point'], gate['min_lcb']) == ('F-crl', .015, 0.)
        assert [r['field'] for r in screen['reported']] == ['F-prod']
        assert screen['offline_gate'] == {'declaration': 'experiments/tiles-policy-head.json', 'arm': arm}
        assert screen['power']['pass_probability_at_alternative'] >= screen['power']['power']
        assert screen['tiles_dtype'] == 'float32' and screen['tiles_qualification']['games'] == 8


# ------------------------------------------------------------------------------------------ official gates (numpy, no torch)
def test_official_gates_refuse_smoke_checkpoints():
    pytest.importorskip('numpy')
    import tiles_policy_eval as ev
    good = {'config': DECL, 'rank_state': {}, 'smoke': False, 'value_arm': 't12s',
            'init_from_sha256': DECL['reference']['pt_sha256']}
    assert ev.check_checkpoint(good, DECL, official=True) is good
    t15c = {**good, 'value_arm': 't15c', 'init_from_sha256': DECL['reference_t15c']['pt_sha256']}
    assert ev.check_checkpoint(t15c, DECL, official=True) is t15c
    for bad in ({**good, 'value_arm': 'tph'}, {**good, 'value_arm': 't15c'}, {**t15c, 'value_arm': 't12s'}):
        with pytest.raises(ValueError, match='init_from_sha256'):  # an arm label must match the trunk it started from
            ev.check_checkpoint(bad, DECL, official=True)
    for bad in ({**good, 'smoke': True}, {k: v for k, v in good.items() if k != 'smoke'}):
        with pytest.raises(ValueError, match='smoke'):
            ev.check_checkpoint(bad, DECL, official=True)
        assert ev.check_checkpoint(bad, DECL, official=False) is bad  # a smoke evaluation reports pass None
    with pytest.raises(ValueError, match='declaration'):
        ev.check_checkpoint({**good, 'config': {}}, DECL, official=True)


def test_official_modes_pass_official_to_load_model():
    """s0dev, value and production load the checkpoint as official unless the evaluation itself is a smoke."""
    import inspect
    pytest.importorskip('numpy')
    import tiles_policy_eval as ev
    src = inspect.getsource(ev)
    assert 'load_model(args.model, cfg, official=not smoke)' in inspect.getsource(ev.s0dev)
    assert 'official=not args.max_rows' in inspect.getsource(ev.value)
    assert 'official=not args.games' in inspect.getsource(ev.production)
    assert src.count('load_model(args.model') == 3


def test_production_report_dependency_is_present():
    """tiles_policy_eval.production needs scripts/prior_swap_filter.py (PR #443) and every name it uses."""
    import re
    import prior_swap_filter as psf
    used = set(re.findall(r'psf\.(\w+)', (ROOT / 'scripts' / 'tiles_policy_eval.py').read_text()))
    assert used and all(hasattr(psf, name) for name in used)


# ------------------------------------------------------------------------------------------ Release 13 (exports needed)
def _release13():
    pytest.importorskip('torch')
    from catan_ai import hybrid_serving as hs
    try:
        hs.resolve(hs.PRIMARY)
    except ValueError:
        pytest.skip('Release 13 exports not installed')
    return hs


def _actions_views(seed, limit):
    """(view, seat) at the first ``limit`` actions-phase decisions of a seeded Release 13 self-play game."""
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    from scripts import s0_recorder as s0
    bots = s0.make_bots(seed, record=False)
    game = Game.new([f'{s0.POLICY}-{i}' for i in range(4)], seed)
    out = []
    while game.winner is None and len(out) < limit:
        seat = game.current
        view = Observation.for_policy(game, seat, bots[seat])
        if view.phase == 'actions' and len(view.actions) > 1:
            out.append((view, seat))
        game.apply(seat, bots[seat].choose(view, seat))
    return out


class _ConstHead:
    def scores(self, rows):
        return [0.0] * len(rows)


def test_seat_with_the_158k_prior_picks_exactly_as_release13():
    hs = _release13()
    import tiles_prior_seat as seat
    for view, s in _actions_views(31200102, 25):
        served = hs.make_hybrid(hs.PRIMARY, random.Random(7))
        ours = seat.make_planner(None, random.Random(7))
        assert type(ours) is type(served) and ours._pick(view, s) == served._pick(view, s)


def test_head_hook_feeds_adjust_like_an_equal_prior():
    """A constant head = no penalty anywhere; equals ServingPlanner with a constant 158k prior (same menu)."""
    hs = _release13()
    import tiles_prior_seat as seat
    planner, model, _ = hs.resolve(hs.PRIMARY)

    class Flat(planner):
        def _prior_scores(self, context, moves):
            return [0.0] * len(moves)
    hooked = seat.planner_class(_ConstHead())
    for view, s in _actions_views(31200103, 25):
        a = hooked(random.Random(3), model, hs.PICKER.copy(), None)._pick(view, s)
        b = Flat(random.Random(3), model, hs.PICKER.copy(), None)._pick(view, s)
        assert a == b


def test_plan_rows_are_the_rows_t12s_scored():
    hs = _release13()
    import tiles_prior_seat as seat
    planner, model, _ = hs.resolve(hs.PRIMARY)
    bot = planner(random.Random(0), model, hs.PICKER.copy(), None)
    checked = 0
    for view, s in _actions_views(31200101, 15):
        scored = bot._score_sequences(view, s, bot._openhex_sequences(view, s))
        for (_seq, value, _), (rows, weights) in zip(scored, seat.plan_rows(view, s, scored), strict=True):
            if weights == [1.0]:
                assert bot._logits(rows)[0] == pytest.approx(value, abs=1e-9)
                checked += 1
    assert checked


# ------------------------------------------------------------------------------------------ compact rank rows (storage)
def _mixed_rows(rng, n):
    """Encoder-like float16 rows: whole-number columns in [0, 11] and 106 fractional columns (#455's split)."""
    np = pytest.importorskip('numpy')
    x = np.empty((n, 1324), np.float16)
    x[:, :1218] = rng.integers(0, 12, (n, 1218))
    x[:, 1218:] = rng.random((n, 106), dtype=np.float32)
    return x


def _mixed_shard(root, k, seeds, rng, per_game=12):
    """A sealed-format S0 TRAIN shard dir ``root/train/k`` with contested and uncontested decisions and mixed rows."""
    pytest.importorskip('numpy')
    from scripts import s0_recorder as s0
    side, items = [], []
    for seed in seeds:
        for di in range(per_game):
            n_pl = int(rng.integers(1, 7))
            fm = rng.integers(0, int(rng.integers(1, 4)), n_pl).tolist()
            side.append({'seed': seed, 'decision_index': di, 'kind': 'searched', 'chosen': int(rng.integers(0, n_pl)),
                         'first_moves': sorted(set(fm)),
                         'plans': [{'first_move': f, 'raw': -float(rng.random()), 'log_prior': -float(rng.random())}
                                   for f in fm]})
            for p in range(n_pl):
                r = 1 if rng.random() < .8 else 3
                items.extend((seed, di, p, 1.0 / r, row) for row in _mixed_rows(rng, r))
    d = root / 'train' / f'{k:03d}'
    d.mkdir(parents=True)
    (d / 'sidecar.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in side))
    meta = s0.write_afterstates(d / 'afterstates.npz', items)
    (d / 'manifest.json').write_text(json.dumps({'afterstates': meta, 'games': [{'seed': s} for s in seeds],
                                                 'sidecar': {'path': 'sidecar.jsonl', 'sha256': _sha(d / 'sidecar.jsonl')}}))
    return d


def _mixed_bulk(tmp_path):
    np = pytest.importorskip('numpy')
    rng = np.random.default_rng(11)
    start, count = DECL['data']['s0_split']['train']
    hold = start + count - DECL['rank']['validation_games']
    return [_mixed_shard(tmp_path, 0, range(start, start + 6), rng), _mixed_shard(tmp_path, 1, range(hold, hold + 3), rng)]


def test_compact_rank_rows_decode_bit_for_bit(tmp_path):
    np = pytest.importorskip('numpy')
    import train_tiles_policy as tp
    import value_arms as va
    dirs = _mixed_bulk(tmp_path)
    for seeds in (None, set(range(31210000, 31210003))):
        plain, compact = tp.load_rank(dirs, seeds), tp.load_rank(dirs, seeds, storage='compact-u8f16')
        assert isinstance(compact['x'], va.CompactRows) and list(plain) == list(compact)
        for k in plain:
            if k != 'x':
                assert compact[k].dtype == plain[k].dtype and np.array_equal(compact[k], plain[k])
        assert np.array_equal(compact['x'][:].view(np.uint16), plain['x'].view(np.uint16))
        assert len(compact['x'].int_cols) == 1218 and compact['x'].nbytes < plain['x'].nbytes * .55
        assert compact['x'].split['integer_columns_sha256'] == va.columns_sha256(range(1218))
        n = len(plain['game'])
        for decisions in (np.arange(n), np.random.default_rng(1).permutation(n)[:n // 2 + 1]):
            rows = tp.rank_batch(plain, decisions)[0]
            assert np.array_equal(compact['x'][rows].view(np.uint16), plain['x'][rows].view(np.uint16))
    with pytest.raises(ValueError, match='storage'):
        tp.load_rank(dirs, storage='u8')


def test_compact_storage_trains_the_identical_checkpoint(tmp_path, monkeypatch):
    """CPU, fixed seed, the declared (compact) layout vs the float16 path through train(): same loss history and the
    same t12s.pt bytes; only the receipt records the column split."""
    np = pytest.importorskip('numpy')
    torch = pytest.importorskip('torch')
    import argparse
    import train_tiles_policy as tp
    import value_arms as va
    assert DECL['storage'] == 'compact-u8f16'
    dirs = _mixed_bulk(tmp_path)
    cfg = json.loads(json.dumps(DECL))
    cfg['common']['batch'] = 96
    torch.manual_seed(5)
    ref = tmp_path / 'ref.pt'
    torch.save({'state': tp.make_policy_net(torch).value.state_dict(), 'mean': torch.full((1324,), .2),
                'sd': torch.full((1324,), 2.), 'size': None}, ref)
    cfg['reference'] = dict(cfg['reference'], pt='ref.pt', pt_sha256=va.sha256(ref))
    rng = np.random.default_rng(3)
    x = _mixed_rows(rng, 400)
    y, w = (rng.random(400) < .5).astype(np.float32), np.ones(400, np.float32)
    val = np.arange(400) >= 340

    def load(cfg_, *_a, **_k):
        rows = va.CompactRows.from_array(x, va.integer_columns(x)) if va.storage_of(cfg_) == 'compact-u8f16' else x
        if isinstance(rows, va.CompactRows):
            rows.split = va.storage_record(rows, {'synthetic': va.integer_columns(x)})
        return (rows, y, None, w, val, np.ones(400, bool)), {'synthetic': True}

    monkeypatch.setattr(va, 'check_roots', lambda *a, **k: None)
    monkeypatch.setattr(va, 'load', load)
    monkeypatch.setattr(va, 'peak_rss', lambda: 0)
    monkeypatch.setattr(tp, 'provenance', lambda: {'fixed': True})
    monkeypatch.setattr(tp, 'load_index', lambda *a, **k: ({}, 'sealed'))
    monkeypatch.setattr(tp, 'sealed_dirs', lambda *a, **k: dirs)
    runs = {}
    for name in ('compact', 'float16'):
        if name == 'float16':
            monkeypatch.setattr(va, 'storage_of', lambda _cfg: 'float16')
        args = argparse.Namespace(arm='t12s', epochs=2, device='cpu', runs=tmp_path, s0=tmp_path, index=None,
                                  out=tmp_path / 'out', max_rows=None, max_shards=None)
        out = tp.train(args, cfg)
        runs[name] = (out, _sha(tmp_path / 'out' / 't12s.pt'))
        (tmp_path / 'out' / 't12s.pt').unlink()
    (a, sa), (b, sb) = runs['compact'], runs['float16']
    strip = [{k: v for k, v in h.items() if k != 'seconds'} for h in a['history']]
    assert strip == [{k: v for k, v in h.items() if k != 'seconds'} for h in b['history']]
    assert sa == sb == a['model_sha256'] == b['model_sha256']
    assert 'storage' not in b and a['storage']['rank']['integer_columns_sha256'] == va.columns_sha256(range(1218))
    # The receipt main() writes: strict json (no default), so a numpy scalar at the source fails here. The 2026-12-14
    # Ultra t12s run crashed on the rank record's np.int64 float16_bytes after saving t12s.pt; this test used to stop
    # at train()'s return value and never serialized it.
    for out in (a, b):
        text = json.dumps(out, indent=1)
        assert json.loads(text) == json.loads(json.dumps(json.loads(text), indent=1))
    back = json.loads(json.dumps(a))['storage']
    assert back == a['storage']
    for part in ('value', 'rank'):
        rec = a['storage'][part]
        for k in ('rows', 'x_bytes', 'float16_bytes', 'fractional_columns'):
            assert type(rec[k]) is int and back[part][k] == rec[k]
        assert type(rec['bytes_per_row']) is float
        assert all(type(c) is int for c in rec['integer_columns'])
        assert all(type(v['integer_columns']) is int for v in rec['per_root'].values())
    assert a['storage']['rank']['float16_bytes'] == a['storage']['rank']['rows'] * 1324 * 2


def test_main_writes_the_compact_receipt(tmp_path, monkeypatch):
    """main()'s receipt write survives numpy scalars anywhere in train()'s output, unchanged in value and type."""
    np = pytest.importorskip('numpy')
    import train_tiles_policy as tp
    out = {'chosen_epoch': np.int64(2), 'model_sha256': 'x', 'seconds': np.float32(1.5), 'pass': np.bool_(True),
           'storage': {'rank': {'float16_bytes': np.int64(2648), 'bytes_per_row': np.float64(.5), 'rows': 7}}}
    monkeypatch.setattr(tp, 'train', lambda args, cfg: out)
    tp.main(['--s0', str(tmp_path), '--runs', str(tmp_path), '--out', str(tmp_path), '--arm', 't12s'])
    got = json.loads((tmp_path / 't12s-train.json').read_text())
    assert got == {'chosen_epoch': 2, 'model_sha256': 'x', 'seconds': 1.5, 'pass': True,
                   'storage': {'rank': {'float16_bytes': 2648, 'bytes_per_row': .5, 'rows': 7}}}
    assert type(got['chosen_epoch']) is int and type(got['seconds']) is float and type(got['pass']) is bool
    assert type(got['storage']['rank']['float16_bytes']) is int
    import value_arms as va
    with pytest.raises(TypeError, match='not JSON serializable'):
        json.dumps({'a': np.zeros(2)}, default=va.json_default)
