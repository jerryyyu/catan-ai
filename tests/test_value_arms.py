import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
DECL = json.loads((ROOT / 'experiments' / 'value-arms.json').read_text())


def test_declaration_is_consistent():
    served = json.loads((ROOT / 'checkpoints' / 'value_tiles_v1.meta.json').read_text())['pt_sha256']
    assert DECL['reference']['pt_sha256'] == served
    gate = DECL['gate']
    classes = gate['capacity_arms']['arms'] + gate['support_arms']['arms']
    assert sorted(classes) == sorted(DECL['arms'])
    for spec in DECL['arms'].values():
        assert all(r in DECL['roots'] for r in spec['data'])
    for root in DECL['roots'].values():
        assert (ROOT / 'experiments' / root['declaration']).exists()
    base = json.loads((ROOT / 'experiments' / 'value-v2-100k.json').read_text())
    for name in ('value-v2-100k-roll.json', 'endnow-v1.json'):
        d = json.loads((ROOT / 'experiments' / name).read_text())
        assert d['roots'] == base['roots'] and d['split'] == base['split']


def test_verdict_classes():
    import value_arms_gate as g
    gate = DECL['gate']
    good = {'original': {'lcb_1pct': -.001}, 'onpolicy': {'lcb_1pct': .001}}
    xe = {'eligible_for_next_gate': True, 'pick_minus_served': .008, 'city_ranked_above_end_by_model': .75}
    xr = {'pick_minus_served': .0085}
    assert g.verdict('t9', gate, good, xe, xr, []) == (
        {'original_auc': True, 'onpolicy_auc': True, 'xeval': True, 'onpolicy_gain': True}, True)
    assert g.verdict('s2', gate, good, xe, xr, [])[1] is True
    assert g.verdict('s2', gate, good, dict(xe, city_ranked_above_end_by_model=.9), xr, [])[1] is False
    flat = {'original': {'lcb_1pct': -.001}, 'onpolicy': {'lcb_1pct': -.001}}
    assert g.verdict('t7', gate, flat, xe, xr, [])[1] is False   # capacity arms must gain on-policy
    assert g.verdict('s1', gate, flat, xe, xr, [])[1] is True    # support arms need only non-inferiority
    assert g.verdict('t9', gate, good, xe, xr, ['new: script differs'])[1] is None
    assert g.verdict('t9', gate, {'original': {'lcb_1pct': -.006}, 'onpolicy': {'lcb_1pct': .01}}, xe, xr, [])[1] is False


def test_endnow_fork_is_deterministic_and_labelled():
    import endnow_data as e
    a, b = e.play(2650000, 'planner_offer_accept', 1000), e.play(2650000, 'planner_offer_accept', 1000)
    assert a[0] is not None and a[2] > 0
    assert a[0][1] in (0, 1) and a[0][1:] == b[0][1:] and list(a[0][0]) == list(b[0][0])


torch = pytest.importorskip('torch')
np = pytest.importorskip('numpy')
import arch_bakeoff as ab  # noqa: E402


def test_make_net_defaults_build_the_served_net():
    net = ab.make_net(torch, 'tiles')
    assert sum(p.numel() for p in net.parameters()) == 555009
    assert not any('phase' in k for k in net.state_dict())
    assert sorted(net.state_dict()) == sorted(ab.make_net(torch, 'tiles', size={}).state_dict())
    big = ab.make_net(torch, 'tiles', size=DECL['arms']['t7']['size'])
    assert 2_500_000 < sum(p.numel() for p in big.parameters()) < 4_000_000
    with pytest.raises(ValueError):
        ab.make_net(torch, 'base', size={'d': 64})


def test_phase_zero_matches_the_unflagged_forward():
    torch.manual_seed(0)
    net = ab.make_net(torch, 'tiles', phase=True).eval()
    with torch.no_grad():
        net.phase_vec.normal_()
        x = torch.randn(5, ab.WIDTH)
        assert torch.equal(net(x), net(x, torch.zeros(5)))
        assert not torch.allclose(net(x), net(x, torch.ones(5)))
    with pytest.raises(ValueError):
        ab.make_net(torch, 'tiles')(x, torch.zeros(5))


def _root(tmp, name, lo, n, phase_rows=3):
    import reencode_v2
    out = tmp / f'{name}-shards'
    out.mkdir()
    decl = {'name': name, 'roots': [{'root': name}], 'point': name, 'stride': 1, 'max_turns': 1000,
            'shard_games': n, 'split': {'train': [lo, n], 'test': [lo + n, 4]}}
    rng = np.random.default_rng(lo)
    for split, (a, k) in decl['split'].items():
        res = [(s, [rng.normal(size=ab.WIDTH).astype(np.float32) for _ in range(phase_rows)],
                [int(rng.random() < .3) for _ in range(phase_rows)], [(1, 0, 0., 0.)] * phase_rows, 'h', False)
               for s in range(a, a + k)]
        reencode_v2.write_shard(out, split, 0, list(range(a, a + k)), res)
    (out / 'DONE.json').write_text(json.dumps({'config': decl}))
    path = tmp / f'{name}.json'
    path.write_text(json.dumps(decl))
    return {'shards': str(out), 'declaration': str(path)}


def test_train_smoke_mixes_roots_with_phase_and_weight(tmp_path):
    import value_arms as va
    cfg = json.loads(json.dumps(DECL))
    cfg['roots'] = {'original': _root(tmp_path, 'a', 100, 12), 'roll': _root(tmp_path, 'b', 300, 12)}
    cfg['selection'] = ['original']
    cfg['common'].update(validation_games=3, batch=8)
    cfg['arms'] = {'s1': {'data': ['original', 'roll'], 'phase': {'roll': 1}, 'weight': {'roll': 2.0}}}
    conf = tmp_path / 'arms.json'
    conf.write_text(json.dumps(cfg))
    out = va.main(['--config', str(conf), '--arm', 's1', '--runs', '/', '--out', str(tmp_path / 'o'),
                   '--device', 'cpu', '--epochs', '1'])
    assert out['fit_rows'] == 2 * 9 * 3 and out['selection_val_rows'] == 3 * 3 and out['smoke']
    saved = torch.load(tmp_path / 'o' / 's1.pt', weights_only=False)
    assert 'phase_vec' in saved['state'] and saved['value_arm'] == 's1'
    bad = dict(cfg, roots={**cfg['roots'], 'roll': dict(cfg['roots']['roll'], declaration=cfg['roots']['original']['declaration'])})
    conf.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match='not made under'):
        va.main(['--config', str(conf), '--arm', 's1', '--runs', '/', '--out', str(tmp_path / 'p'), '--device', 'cpu', '--epochs', '1'])


def test_gate_binds_every_training_root(tmp_path):
    """Codex HOLD @e19e5a1 (1): the recorded root set and each root's identity, digest and seal must match."""
    import value_arms as va
    cfg = json.loads(json.dumps(DECL))
    cfg['roots'] = {'original': _root(tmp_path, 'a', 100, 12), 'roll': _root(tmp_path, 'b', 300, 12)}
    cfg['arms'] = {'s1': {'data': ['original', 'roll'], 'phase': {'roll': 1}}}
    rec = {n: va.root_identity(r['shards']) for n, r in cfg['roots'].items()}
    va.check_training(cfg, 's1', {'train': rec}, '/')
    with pytest.raises(ValueError, match='records roots'):
        va.check_training(cfg, 's1', {'train': {'original': rec['original']}}, '/')  # auxiliary root missing
    for name in ('original', 'roll'):
        for key in ('identity', 'arrays_sha256', 'done_sha256'):
            bad = {n: dict(v) for n, v in rec.items()}
            bad[name][key] = 'stale'
            with pytest.raises(ValueError, match=f'{name} {key}'):
                va.check_training(cfg, 's1', {'train': bad}, '/')


def test_train_receipt_and_checkpoint_carry_producer_provenance(tmp_path):
    """Codex HOLD @e19e5a1 (2)."""
    import value_arms as va
    cfg = json.loads(json.dumps(DECL))
    cfg['roots'] = {'original': _root(tmp_path, 'a', 100, 12), 'roll': _root(tmp_path, 'b', 300, 12)}
    cfg['selection'] = ['original']
    cfg['common'].update(validation_games=3, batch=8)
    cfg['arms'] = {'t9': {'data': ['original', 'roll']}}
    conf = tmp_path / 'arms.json'
    conf.write_text(json.dumps(cfg))
    out = va.main(['--config', str(conf), '--arm', 't9', '--runs', '/', '--out', str(tmp_path / 'o'), '--device', 'cpu', '--epochs', '1'])
    saved = torch.load(tmp_path / 'o' / 't9.pt', weights_only=False)
    for prov in (out['provenance'], saved['provenance']):
        assert prov['source_revision'] and prov['engine_backend'] in ('python', 'cython')
        assert 'engine_backend' in prov['source_files'] and 'encoding.py' in prov['source_files']
        assert {'value_arms.py', 'arch_bakeoff.py', 'train_value_v2.py'} <= set(prov['scripts_sha256'])
        assert 'torch' in prov['versions']
    assert all('done_sha256' in v for v in out['train'].values())


def test_endnow_done_seals_producer_provenance(tmp_path):
    import endnow_data as e
    seed = 2650000
    row, _, _ = e.play(seed, 'planner_offer_accept', 1000)
    from catan_ai.bots import make_policy
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    game = Game.new([f'p{i}' for i in range(4)], seed)
    bots = [make_policy('planner_offer_accept', seed * 17 + i + 1) for i in range(4)]
    while game.winner is None:
        s = game.current
        game.apply(s, bots[s].choose(Observation.for_policy(game, s, bots[s]), s))
    src = tmp_path / 'runs' / 'src'
    (src / 'games').mkdir(parents=True)
    (src / 'manifest.json').write_text(json.dumps({'identity_sha256': 'idx', 'config': {'policy': 'planner_offer_accept'}}))
    (src / 'games' / f'{seed}.json').write_text(json.dumps({'seed': seed, 'identity': 'idx', 'winner': game.winner}))
    decl = {'roots': [{'root': 'src', 'identity_sha256': 'idx'}], 'point': 'endnow', 'stride': 1, 'max_turns': 1000,
            'shard_games': 1, 'split': {'train': [seed, 1]}}
    conf = tmp_path / 'endnow.json'
    conf.write_text(json.dumps(decl))
    e.main(['--config', str(conf), '--runs', str(tmp_path / 'runs'), '--output', str(tmp_path / 'out')])
    done = json.loads((tmp_path / 'out' / 'DONE.json').read_text())
    prov = done['provenance']
    assert prov['source_revision'] and 'endnow_data.py' in prov['scripts_sha256'] and 'encoding.py' in prov['source_files']
    from train_value_v2 import shards
    data = shards(tmp_path / 'out', 'train')
    assert len(data['y']) == (row is not None)


# ---- value-t12 (issue #92): warm start, zero-init growth, generalized gate ------------------------------------
def test_t12_declaration_binds_its_roots_and_arms():
    import value_arms as va
    cfg = json.loads((ROOT / 'experiments' / 'value-t12.json').read_text())
    for arm in cfg['arms']:
        va.arm_spec(cfg, arm)
    assert 't10' not in cfg['roots'] and 't10' not in cfg['gate']['tests']  # amended 2026-12-10
    for name in ('t13',):
        shard = json.loads((ROOT / 'experiments' / cfg['roots'][name]['declaration']).read_text())
        data = json.loads((ROOT / 'experiments' / f'value-data-{name}.json').read_text())
        assert shard['split'] == data['split'] and shard['point'] == 'end_turn' and shard['stride'] == 3
    # T11 was deleted and regenerated as T13 (Jerry 2026-12-10): T13 is its own shard declaration (direct_shards)
    assert 't11' not in cfg['roots'] and cfg['roots']['t13'] == {'shards': 'value-data-t13-shards',
                                                                 'declaration': 'value-data-t13.json'}
    assert cfg['selection'] == ['original', 'onpolicy', 't13']
    assert all(spec['data'] == cfg['selection'] for spec in cfg['arms'].values())
    assert cfg['gate']['tests']['t13'] == 0.0 and cfg['step0_parity']['root'] == 't13'
    serving = json.loads((ROOT / 'checkpoints' / 'value_tiles_va_t9.meta.json').read_text())
    assert cfg['reference']['pt_sha256'] == serving['pt_sha256']
    assert cfg['arms']['t12b']['grow'] == 2 and cfg['gate']['capacity_arms']['gain_root'] == 't13'


def test_grow_requires_a_warm_start():
    import value_arms as va
    cfg = json.loads((ROOT / 'experiments' / 'value-t12.json').read_text())
    bad = {**cfg, 'arms': {'x': {'purpose': '', 'data': ['t13'], 'grow': 1}}}
    with pytest.raises(ValueError, match='grow needs init_from'):
        va.arm_spec(bad, 'x')


def test_grown_net_computes_exactly_the_reference_at_step_zero():
    torch = pytest.importorskip('torch')
    import arch_bakeoff as ab
    import value_arms as va
    torch.manual_seed(0)
    base = ab.make_net(torch, 'tiles', ab.layout()).eval()
    grown = ab.make_net(torch, 'tiles', ab.layout(), size={'layers': ab.TILES_LAYERS + 2}).eval()
    new = va.grow_from(torch, grown, base.state_dict(), ab.TILES_LAYERS)
    assert new == [ab.TILES_LAYERS, ab.TILES_LAYERS + 1]
    x = torch.randn(64, ab.WIDTH)
    with torch.no_grad():
        assert torch.equal(base(x), grown(x))
    assert any(p.requires_grad for p in grown.encoder.layers[ab.TILES_LAYERS].parameters())
    with pytest.raises(ValueError, match='does not match'):
        va.grow_from(torch, ab.make_net(torch, 'tiles', ab.layout()), grown.state_dict(), ab.TILES_LAYERS)


def test_gate_reads_its_tests_and_gain_root_from_the_declaration():
    import value_arms_gate as g
    cfg = json.loads((ROOT / 'experiments' / 'value-t12.json').read_text())
    parts = {k: {'lcb_1pct': 0.001} for k in ('original', 'onpolicy', 't13')}
    xe = {'eligible_for_next_gate': True, 'pick_minus_served': 0.0}
    checks, passed = g.verdict('t12a', cfg['gate'], parts, xe, {'pick_minus_served': 0.0}, [])
    assert set(checks) == {'original_auc', 'onpolicy_auc', 't13_auc', 'xeval', 't13_gain'} and passed
    checks, passed = g.verdict('t12a', cfg['gate'], {**parts, 't13': {'lcb_1pct': -0.0001}}, xe,
                               {'pick_minus_served': 0.0}, [])
    assert checks['t13_auc'] is False and checks['t13_gain'] is False and passed is False
    # value-arms.json keeps its original check names and bars
    old = json.loads((ROOT / 'experiments' / 'value-arms.json').read_text())
    checks, _ = g.verdict('t9', old['gate'], parts, xe, {'pick_minus_served': 0.0}, [])
    assert set(checks) == {'original_auc', 'onpolicy_auc', 'xeval', 'onpolicy_gain'}


def test_root_validation_games_and_sample(tmp_path):
    """OH1: a root's own validation_games and an arm's per-root row sample; roots without them are unchanged."""
    import value_arms as va
    cfg = json.loads(json.dumps(DECL))
    cfg['roots'] = {'original': _root(tmp_path, 'a', 100, 12), 'roll': _root(tmp_path, 'b', 300, 12)}
    cfg['roots']['roll']['validation_games'] = 2
    cfg['selection'] = ['original']
    cfg['common'].update(validation_games=3, batch=8)
    cfg['arms'] = {'m': {'data': ['original', 'roll'], 'sample': {'original': 10}}}
    common, spec = va.arm_spec(cfg, 'm')
    roots = va.check_roots(cfg, '/', spec['data'])
    (x, y, phase, weight, val, select), _ = va.load(cfg, spec, roots, None, common['seed'])
    assert len(y) == 10 + 12 * 3
    assert int(val[10:].sum()) == 2 * 3                        # roll: its own 2 validation games
    picked = val[:10] & select[:10]
    assert 0 < len(np.flatnonzero(~val[:10])) and picked.sum() == val[:10].sum()
    again, _ = va.load(cfg, spec, roots, None, common['seed'])
    assert all(np.array_equal(a, b) for a, b in zip(again, (x, y, phase, weight, val, select)))
    for bad in ({'t12': 5}, {'original': 0}):
        with pytest.raises(ValueError, match='sample'):
            va.arm_spec({**cfg, 'arms': {'m': {'data': ['original', 'roll'], 'sample': bad}}}, 'm')


def test_oh1_declaration_binds_openhex_and_its_gate():
    import value_arms as va
    import value_arms_gate as g
    cfg = json.loads((ROOT / 'experiments' / 'value-oh1.json').read_text())
    data = json.loads((ROOT / 'experiments' / 'openhex-rows-v1.json').read_text())
    serving = json.loads((ROOT / 'checkpoints' / 'value_tiles_va_t9.meta.json').read_text())
    assert cfg['reference']['pt_sha256'] == serving['pt_sha256']
    for arm in cfg['arms']:
        common, spec = va.arm_spec(cfg, arm)
        assert spec['init_from'] == 'reference' and common['learning_rate'] == 1e-4 and common['epochs'] == 6
    assert cfg['arms']['oh1a']['data'] == ['openhex', 'onpolicy'] and cfg['arms']['oh1b']['data'] == ['openhex']
    assert cfg['roots']['openhex']['declaration'] == 'openhex-rows-v1.json' and data['split']['train'][0] == 9_000_000
    t12 = json.loads((ROOT / 'experiments' / 'value-t12.json').read_text())
    assert all(cfg['roots'][r] == t12['roots'][r] for r in ('original', 'onpolicy'))  # T12 now reads T13, not T11
    assert g.test_bars(cfg['gate']) == {'openhex': 0.0, 'original': -0.01, 'onpolicy': -0.01}
    parts = {k: {'lcb_1pct': 0.001} for k in ('openhex', 'original', 'onpolicy')}
    xe = {'eligible_for_next_gate': True, 'pick_minus_served': 0.0}
    checks, passed = g.verdict('oh1b', cfg['gate'], parts, xe, {'pick_minus_served': 0.0}, [])
    assert set(checks) == {'openhex_auc', 'original_auc', 'onpolicy_auc', 'xeval', 'openhex_gain'} and passed
    checks, passed = g.verdict('oh1a', cfg['gate'], {**parts, 'original': {'lcb_1pct': -0.009}}, xe,
                               {'pick_minus_served': 0.0}, [])
    assert passed  # -0.009 is inside the declared -0.01 non-inferiority margin
    p = cfg['power']
    assert p['alternative_effect'] > cfg['gate']['capacity_arms']['gain_lcb_gt'] and p['power'] >= 0.8


def test_bounded_loader_matches_the_concatenating_path(tmp_path):
    """Codex HOLD @ba6db8b (memory): the shard-by-shard fill gives exactly the rows, order and identities of the old path."""
    import value_arms as va
    cfg = json.loads(json.dumps(DECL))
    cfg['roots'] = {'original': _root(tmp_path, 'a', 100, 12), 'roll': _root(tmp_path, 'b', 300, 12)}
    cfg['selection'] = ['original']
    cfg['common'].update(validation_games=3)
    spec = {'data': ['original', 'roll'], 'phase': {'roll': 1}, 'weight': {'roll': 2.0}}
    roots = va.check_roots(cfg, '/', spec['data'])
    bounded, ib = va.load(cfg, spec, roots, None, 0)
    concat, ic = va.load(cfg, spec, roots, 10 ** 9, 0)  # max_rows above the row count: the old path, no subsampling
    assert ib == ic and all(np.array_equal(a, b) for a, b in zip(bounded, concat))
    assert bounded[0].dtype == concat[0].dtype and len(bounded[1]) == 2 * 12 * 3


def _grow_cfg(tmp_path):
    import value_arms as va
    torch.manual_seed(1)
    base = ab.make_net(torch, 'tiles', ab.layout())
    ref = tmp_path / 'ref.pt'
    torch.save({'state': base.state_dict(), 'mean': torch.zeros(ab.WIDTH), 'sd': torch.ones(ab.WIDTH), 'size': None}, ref)
    cfg = json.loads((ROOT / 'experiments' / 'value-t12.json').read_text())
    cfg['reference'] = {'pt': str(ref), 'pt_sha256': va.sha256(ref)}
    cfg['roots'] = {'original': _root(tmp_path, 'a', 100, 12), 't13': _root(tmp_path, 'c', 500, 12)}
    cfg['selection'] = ['original']
    cfg['common'].update(validation_games=3, batch=8)
    cfg['step0_parity'] = dict(cfg['step0_parity'], rows=8)
    cfg['arms'] = {'t12b': {'purpose': '', 'data': ['original'], 'init_from': 'reference', 'grow': 2,
                            'common': {'learning_rate': 2e-4, 'epochs': 1}}}
    conf = tmp_path / 't12.json'
    conf.write_text(json.dumps(cfg))
    return cfg, conf


def test_grow_arm_records_step_zero_parity_and_the_gate_requires_it(tmp_path):
    """Codex HOLD @ba6db8b (P1): t12b scores the declared real rows against the pinned reference before training."""
    import value_arms as va
    import value_arms_gate as g
    cfg, conf = _grow_cfg(tmp_path)
    out = va.main(['--config', str(conf), '--arm', 't12b', '--runs', '/', '--out', str(tmp_path / 'o'),
                   '--device', 'cpu', '--epochs', '1'])
    ev = out['step0_parity']
    assert ev['pass'] and ev['max_abs_logit_error'] == 0.0 and ev['rows'] == 8 and ev['root'] == 't13'
    assert out['peak_rss_bytes'] > 0
    saved = torch.load(tmp_path / 'o' / 't12b.pt', weights_only=False)
    assert saved['step0_parity'] == ev and len(saved['size']) and saved['size']['layers'] == ab.TILES_LAYERS + 2
    assert g.parity_check(cfg, 't12b', saved) is True
    assert g.parity_check(cfg, 't12b', {**saved, 'step0_parity': None}) is False  # missing evidence fails closed
    assert g.parity_check(cfg, 't12b', {**saved, 'step0_parity': dict(ev, rows=4)}) is False
    assert g.parity_check(cfg, 't12a', saved) is None


def test_step_zero_parity_refuses_a_net_that_differs(tmp_path):
    import value_arms as va
    cfg, _ = _grow_cfg(tmp_path)
    reference = torch.load(cfg['reference']['pt'], weights_only=False)
    grown = ab.make_net(torch, 'tiles', ab.layout(), size={'layers': ab.TILES_LAYERS + 2})
    va.grow_from(torch, grown, reference['state'], ab.TILES_LAYERS)
    with torch.no_grad():
        grown.encoder.layers[ab.TILES_LAYERS].linear2.weight.normal_(std=1e-2)  # a uniform shift would vanish in LayerNorm
    with pytest.raises(ValueError, match='exceeds'):
        va.step0_parity(torch, cfg, reference, grown, '/', torch.device('cpu'))
    with pytest.raises(ValueError, match='declared step0_parity'):
        va.step0_parity(torch, {k: v for k, v in cfg.items() if k != 'step0_parity'}, reference, grown, '/', torch.device('cpu'))


def test_step_zero_parity_refuses_non_finite_logits(tmp_path):
    """Codex HOLD @14a5a6e: a NaN in the grown net must fail the check, not vanish inside max()."""
    import value_arms as va
    import value_arms_gate as g
    cfg, _ = _grow_cfg(tmp_path)
    reference = torch.load(cfg['reference']['pt'], weights_only=False)
    grown = ab.make_net(torch, 'tiles', ab.layout(), size={'layers': ab.TILES_LAYERS + 2})
    va.grow_from(torch, grown, reference['state'], ab.TILES_LAYERS)
    with torch.no_grad():
        grown.head.bias.fill_(float('nan'))
    with pytest.raises(ValueError, match='non-finite'):
        va.step0_parity(torch, cfg, reference, grown, '/', torch.device('cpu'))
    ev = {'root': 't13', 'split': 'test', 'rows': 8, 'tolerance': cfg['step0_parity']['tolerance'], 'pass': True,
          'reference_pt_sha256': cfg['reference']['pt_sha256'], 'max_abs_logit_error': float('nan')}
    assert g.parity_check(cfg, 't12b', {'step0_parity': ev}) is False


def test_bounded_loader_matches_the_old_path_with_sample_and_root_validation(tmp_path):
    """Full runs (bounded loader) apply an arm's per-root sample and a root's validation_games exactly as the
    concatenating path does; merging OH1 onto T12 must not silently drop them."""
    import value_arms as va
    cfg = json.loads(json.dumps(DECL))
    cfg['roots'] = {'original': _root(tmp_path, 'a', 100, 12), 'roll': _root(tmp_path, 'b', 300, 12)}
    cfg['roots']['roll']['validation_games'] = 2
    cfg['selection'] = ['original']
    cfg['common'].update(validation_games=3)
    spec = {'data': ['original', 'roll'], 'sample': {'original': 10}}
    roots = va.check_roots(cfg, '/', spec['data'])
    bounded, ib = va.load(cfg, spec, roots, None, cfg['common']['seed'])
    concat, ic = va.load(cfg, spec, roots, 10 ** 9, cfg['common']['seed'])
    assert ib == ic and len(bounded[1]) == 10 + 12 * 3
    assert all(np.array_equal(a, b) for a, b in zip(bounded, concat))


def test_cluster_auc_matches_expanded_resamples_with_ties_and_unequal_sizes(monkeypatch):
    import random

    import numpy as np
    import value_arms_gate as gate

    monkeypatch.setattr(gate, 'RESAMPLES', 100)
    rng = np.random.default_rng(6)
    counts = [3, 7, 4, 1, 11, 5]
    ids = [-2, 10, 15, 31, 42, 7]
    games = np.repeat(ids, np.asarray(counts) * 4)
    y = np.tile([0, 1, 0, 0], sum(counts))
    permutation = rng.permutation(len(y))
    games, y = games[permutation], y[permutation]
    new = rng.integers(0, 7, len(y)) / 7
    ref = rng.integers(0, 7, len(y)) / 7

    by_game = {game: np.flatnonzero(games == game) for game in sorted(ids)}
    bootstrap_rng = random.Random(19)
    differences = []
    for _ in range(100):
        pick = np.concatenate([by_game[bootstrap_rng.choice(sorted(ids))] for _ in ids])
        differences.append(gate.ab.fast_auc(new[pick], y[pick]) - gate.ab.fast_auc(ref[pick], y[pick]))
    differences.sort()

    result = gate.paired_auc(new, ref, y, games, pct=.13, seed=19)
    assert result['lcb_1pct'] == differences[1]
    assert result['lcb'] == differences[13]
    assert result['auc_new'] == gate.ab.fast_auc(new, y)
    assert result['auc_ref'] == gate.ab.fast_auc(ref, y)
    assert result['games'] == 6
