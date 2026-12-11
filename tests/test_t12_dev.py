"""T12 DEV screen (experiments/t12-dev.json): pinned DEV arms, never served, T9 parity, power and multiplicity."""
import copy
import hashlib
import json
from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')

ROOT = Path(__file__).resolve().parents[1]
ARMS = ('t12a', 't12b', 't12s')
T9_META = ROOT / 'checkpoints' / 'value_tiles_va_t9.meta.json'


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def synthetic_export(stem, seed, *, layers=4, arm='t12a', dev_screen=None, zero_from=None, base=None):
    """A self-consistent tiles npz + meta (no torch): random weights at T9's shapes, parity from the NumPy forward.

    ``base`` copies another export's weights; ``zero_from`` zeroes the residual outputs of layers >= it (t12b's
    step-zero form, identical to the base net)."""
    from catan_ai.dev_value_arms import DevTilesValueNet
    from catan_ai.tiles_value import N_PLAYERS, N_TILES, tile_index
    shapes = json.loads(T9_META.read_text())['arrays']
    rng = np.random.default_rng(seed)
    arrays = {}
    for name, shape in shapes.items():
        if not name.startswith('w:'):
            continue
        if base is not None and name in base:
            arrays[name] = base[name]
            continue
        arrays[name] = (rng.standard_normal(shape) * (.05 if len(shape) > 1 else .01)).astype(np.float32)
        if name.endswith('norm1.weight') or name.endswith('norm2.weight') or name == 'w:norm.weight':
            arrays[name] = np.ones(shape, np.float32)
    for extra in range(4, layers):
        for name, shape in shapes.items():
            if name.startswith('w:encoder.layers.0.'):
                new = name.replace('layers.0.', f'layers.{extra}.')
                arrays[new] = (rng.standard_normal(shape) * .05).astype(np.float32)
                if 'norm' in name and name.endswith('weight'):
                    arrays[new] = np.ones(shape, np.float32)
                if zero_from is not None and extra >= zero_from and ('out_proj' in name or 'linear2' in name):
                    arrays[new] = np.zeros(shape, np.float32)
    arrays['mean'] = rng.standard_normal(shapes['mean']).astype(np.float32) * .1
    arrays['sd'] = (1 + rng.random(shapes['sd'])).astype(np.float32)
    if base is not None and 'mean' in base:
        arrays['mean'], arrays['sd'] = base['mean'], base['sd']
    arrays['tidx'] = np.asarray(tile_index(), dtype=np.int64)
    arrays['types'] = np.asarray([0] * N_TILES + [1] * N_PLAYERS + [2], dtype=np.int64)
    x = (arrays['mean'] + arrays['sd'] * rng.standard_normal((8, len(arrays['mean'])))).astype(np.float32)
    net = DevTilesValueNet.__new__(DevTilesValueNet)
    net._init_runtime(np, 'float64')
    net.w = {k[2:]: v.astype(np.float64) for k, v in arrays.items() if k.startswith('w:')}
    net.wt = {k: np.ascontiguousarray(v.T) for k, v in net.w.items() if v.ndim == 2}
    net.mean, net.sd, net.tidx = arrays['mean'].astype(np.float64), arrays['sd'].astype(np.float64), arrays['tidx']
    net.embed = net.w['pos'] + net.w['kind'][arrays['types']]
    net._build_native_engine()
    arrays['parity_x'], arrays['parity_logit'] = x, net.logits(x)
    sys.path.insert(0, str(ROOT / 'scripts'))
    import export_tiles_npz as ex
    ex.write_npz(Path(f'{stem}.npz'), arrays)
    meta = {'schema': 'catan-value-tiles-v1', 'arm': 'tiles', 'pt_sha256': hashlib.sha256(f'pt{seed}'.encode()).hexdigest(),
            'npz_sha256': _sha(f'{stem}.npz'), 'value_arm': arm, 'dev_screen': dev_screen or f't12-self-screen-{arm}'}
    Path(f'{stem}.meta.json').write_text(json.dumps(meta))
    return meta, arrays


def bound_declaration(tmp_path, arm, meta):
    config = json.loads((ROOT / 'experiments' / f't12-self-screen-{arm}.json').read_text())
    config['artifact'].update(pt_sha256=meta['pt_sha256'], npz_sha256=meta['npz_sha256'])
    path = tmp_path / f't12-self-screen-{arm}.json'
    path.write_text(json.dumps(config))
    return path


@pytest.fixture
def active_binding(tmp_path, monkeypatch):
    """A backend-appropriate served economic binding (Codex HOLD on #117 @6c9f85a): under Python the committed
    checkpoint; under Cython a temporary parity-bound copy (committed weights, active source) with its bind
    receipt, selected explicitly, so the bare native pytest job needs no launcher-written local bind."""
    from catan_ai.engine import BACKEND
    monkeypatch.delenv('CATAN_PARAMETER_MODEL', raising=False)
    if BACKEND != 'cython':
        return None
    from catan_ai import local_checkpoint
    from catan_ai.experiments import source_files
    from catan_ai.parameter_planner import SERVED_CHECKPOINT
    raw = Path(SERVED_CHECKPOINT).read_bytes()
    data = dict(json.loads(raw), source=source_files())
    path = tmp_path / 'planner_parameter.cython.json'
    path.write_text(json.dumps(data))
    path.with_suffix('.receipt.json').write_text(json.dumps({
        'python_checkpoint_sha256': hashlib.sha256(raw).hexdigest(), 'checkpoint_sha256': _sha(path),
        'weights_identical': True, 'checkpoint': str(path)}))
    monkeypatch.setattr(local_checkpoint, 'CYTHON_PARAMETER_CHECKPOINT', path)
    monkeypatch.setenv('CATAN_PARAMETER_MODEL', str(path))
    return path


def test_dev_arm_loads_only_its_declared_digest(tmp_path):
    from catan_ai.dev_value_arms import load_dev_net
    meta, _ = synthetic_export(tmp_path / 'a', 1)
    decl = bound_declaration(tmp_path, 't12a', meta)
    net = load_dev_net('t12a', declaration=decl, stem=tmp_path / 'a')
    assert net.meta['npz_sha256'] == meta['npz_sha256'] and net.layers == 4
    # a different, internally consistent export is refused by the pin
    synthetic_export(tmp_path / 'b', 2)
    with pytest.raises(ValueError, match='is not the npz pinned'):
        load_dev_net('t12a', declaration=decl, stem=tmp_path / 'b')
    # the right bytes with metadata naming another arm, .pt or declaration are refused
    for field, value in (('value_arm', 't12s'), ('pt_sha256', '0' * 64), ('dev_screen', 'value-arms-dev')):
        bad = dict(meta, **{field: value})
        (tmp_path / 'c.npz').write_bytes((tmp_path / 'a.npz').read_bytes())
        (tmp_path / 'c.meta.json').write_text(json.dumps(bad))
        with pytest.raises(ValueError, match='disagrees with'):
            load_dev_net('t12a', declaration=decl, stem=tmp_path / 'c')
    # another arm's declaration cannot vouch for these bytes
    with pytest.raises(ValueError, match='does not declare'):
        load_dev_net('t12b', declaration=decl, stem=tmp_path / 'a')


BOUND_PINS = {  # bound 2026-12-11 before any game (PR #122): pt_sha256 = each arm's value-t12-v1 train receipt
    't12a': ('9f05ae03da7e70cc2f079c343008c35c960df9759837a3c76b510ab5a235d362',
             '2b3ea011844e6c386f295a58a4f9fdfafe80e9af6988a801a83c5f6201a78937'),
    't12b': ('9c46eb63de88426617148f2636a4a9d51a010f092b9d042c72d74217d65289f2',
             '3c80bca27d2985f9841ffa62b27184fcc0f12e391660895a7e6a54d94e81b7d4'),
    't12s': ('570f2b3db7d51c02ab67ecb16c890b06bd8507a0e1f186b05d332f42d89bbb6e',
             'ce4d40a8f3fced3ef6fee01082f67c4a50dfc12e1e3374818588cbcad26a7b3e')}


@pytest.mark.parametrize('arm', ARMS)
def test_committed_declarations_carry_their_bound_pins(arm):
    config = json.loads((ROOT / 'experiments' / f't12-self-screen-{arm}.json').read_text())
    pt, npz = BOUND_PINS[arm]
    assert config['status'] == 'predeclared' and config['artifact'] == {**config['artifact'], 'arm': arm,
                                                                         'pt_sha256': pt, 'npz_sha256': npz}


@pytest.mark.parametrize('arm', ARMS)
def test_an_unbound_declaration_fails_closed(arm, tmp_path):
    from catan_ai.dev_value_arms import load_dev_net
    config = json.loads((ROOT / 'experiments' / f't12-self-screen-{arm}.json').read_text())
    config['artifact'].update(pt_sha256=None, npz_sha256=None)
    decl = tmp_path / f't12-self-screen-{arm}.json'
    decl.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='not bound'):
        load_dev_net(arm, declaration=decl, stem=tmp_path / f'value_tiles_dev_{arm}')


def test_a_release_npz_is_never_a_dev_arm(tmp_path):
    from catan_ai.dev_value_arms import pinned_artifact
    from catan_ai.value_arms_serving import RELEASE_NPZ
    decl = bound_declaration(tmp_path, 't12a', {'pt_sha256': 'a' * 64, 'npz_sha256': RELEASE_NPZ['t9']})
    with pytest.raises(ValueError, match='release export'):
        pinned_artifact('t12a', decl)


def test_served_api_never_offers_a_dev_arm():
    pytest.importorskip('fastapi')
    from typing import get_args
    import pydantic
    from catan_ai import api
    from catan_ai.bots import make_policy
    from catan_ai.value_arms_serving import ARMS as SERVED_ARMS, make as make_served
    offered = set(get_args(get_args(api.NewGame.model_fields['opponent'].annotation)[0]))
    assert 'planner_pv2_tiles_va_t9' in offered
    listed = offered | set(api.CHECKPOINT_POLICIES) | set(api.VALUE_WEIGHT_POLICIES) | set(api._VALUE_WEIGHTS)
    # The only T12 name the API knows is the release-pinned P1+E+T+t12s (release row 12), never a DEV candidate.
    assert {name for name in listed if 't12' in name} == {'planner_pv2_tiles_va_p1_oh_et_t12s'}
    assert not any('t12dev' in name for name in listed) and 't12dev' not in api.SERVED_POLICY
    for arm in ARMS:
        assert arm not in SERVED_ARMS
        with pytest.raises(pydantic.ValidationError):
            api.NewGame(opponent=f'planner_pv2_tiles_t12dev_{arm}')
        with pytest.raises(ValueError, match='unknown value arm'):
            make_served(arm)
        with pytest.raises(ValueError, match='unknown value arm'):
            make_policy(f'planner_pv2_tiles_va_{arm}', 1)


def test_dev_net_is_the_tiles_net_on_the_same_bytes(tmp_path):
    from catan_ai.dev_value_arms import DevTilesValueNet
    from catan_ai.tiles_value import TilesValueNet
    _, arrays = synthetic_export(tmp_path / 'a', 3)
    rows = arrays['parity_x'].astype(np.float64) + .3
    assert np.array_equal(DevTilesValueNet(tmp_path / 'a').logits(rows), TilesValueNet(tmp_path / 'a').logits(rows))


def test_grown_net_with_zero_residuals_equals_its_base(tmp_path):
    """t12b at step zero: two extra layers whose residual outputs are zero leave T9's logits unchanged."""
    from catan_ai.dev_value_arms import DevTilesValueNet
    _, base = synthetic_export(tmp_path / 'base', 4)
    synthetic_export(tmp_path / 'grown', 4, layers=6, zero_from=4, arm='t12b',
                     base={k: v for k, v in base.items() if k.startswith('w:') or k in ('mean', 'sd')})
    grown, plain = DevTilesValueNet(tmp_path / 'grown'), DevTilesValueNet(tmp_path / 'base')
    assert grown.layers == 6 and plain.layers == 4
    rows = base['parity_x'].astype(np.float64)
    assert np.allclose(grown.logits(rows), plain.logits(rows), atol=1e-12)
    synthetic_export(tmp_path / 'live', 5, layers=6, arm='t12b')
    assert DevTilesValueNet(tmp_path / 'live').layers == 6  # its own parity probe passed at depth 6


def test_dev_planner_switches_equal_t9_on_the_same_weights(tmp_path, active_binding):
    """Bound to the bytes the control serves, the DEV candidate makes every decision the T9 planner makes."""
    import random
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    from catan_ai.tiles_value import TilesValueNet
    from catan_ai.unified_planner import AcceptanceOfferPlanner
    from catan_ai.value_arms_serving import ValueArmPlanner
    from catan_ai.dev_value_arms import make
    meta, _ = synthetic_export(tmp_path / 'w', 6)
    dev = make('t12a', random.Random(7), declaration=bound_declaration(tmp_path, 't12a', meta), stem=tmp_path / 'w')
    t9 = ValueArmPlanner.__new__(ValueArmPlanner)
    AcceptanceOfferPlanner.__init__(t9, random.Random(7))
    t9.net = TilesValueNet(tmp_path / 'w')
    game = Game.new(list('abcd'), 3400123)
    compared = 0
    while game.winner is None and compared < 40:
        seat = game.current
        a = dev.choose(Observation.for_policy(game, seat, dev), seat)
        b = t9.choose(Observation.for_policy(game, seat, t9), seat)
        assert a == b
        compared += 1
        game.apply(seat, a)
    assert compared == 40


@pytest.mark.parametrize('arm', ARMS)
def test_declaration_power_refuses_fewer_seeds(arm):
    from catan_ai.power import check_design
    config = json.loads((ROOT / 'experiments' / f't12-self-screen-{arm}.json').read_text())
    record = check_design(config)
    assert record['multiplicity'] == 3 and record['required_clusters'] == 747 and record['family_pass_probability'] >= .8
    for seeds in (746, 512):
        with pytest.raises(ValueError, match='underpowered'):
            check_design(dict(config, seeds_per_panel=seeds))
    siblings = [json.loads((ROOT / 'experiments' / f't12-self-screen-{a}.json').read_text()) for a in ARMS]
    strip = lambda c: {k: v for k, v in c.items() if k not in ('name', 'candidate', 'artifact', 'note')}
    assert all(strip(c) == strip(config) for c in siblings)  # same seeds, gates, power and alpha for every arm


def test_multiplicity_sets_the_evaluator_alpha():
    from catan_ai.inference import paired_normal_lcb
    from catan_ai.power import family_multiplicity
    from catan_ai.search_eval import summarize
    config = {'panels': [{'name': 'h', 'seed': 10, 'opponents': ['heuristic'] * 3}], 'seeds_per_panel': 128,
              'inference': 'paired_normal',
              'requires_search': False,
              'gates': {'maximum_match_truncations': 0, 'minimum_paired_win_lift': 0, 'minimum_paired_lcb': 0,
                        'maximum_p95_decision_seconds': 2}}
    rows = []
    for seed in range(10, 138):
        for seat in range(4):
            win = seat == 0 or (seat == 1 and seed % 3 == 0) or (seat == 2 and seed % 5 == 0)
            rows.append({'panel': 'h', 'seed': seed, 'seat': seat,
                         'candidate': {'winner': seat if win else (seat + 1) % 4, 'truncated': False, 'search': {},
                                       'decision_seconds': [[.1]] * 4},
                         'baseline': {'winner': seat if seed % 2 == 0 and seat == 3 else (seat + 1) % 4,
                                      'truncated': False}})
    for m in (1, 3):
        panel = summarize(dict(config, multiplicity=m), rows)['panels']['h']
        assert panel['paired_seed_lcb'] == paired_normal_lcb(panel['seed_cluster_differences'], .05 / m)
    with pytest.raises(ValueError, match='multiplicity'):
        family_multiplicity({'multiplicity': 0})


def test_evaluator_identity_pins_the_dev_artifact(tmp_path, monkeypatch, active_binding):
    from catan_ai import dev_value_arms
    from catan_ai.search_eval import model_identity
    config = json.loads((ROOT / 'experiments' / 't12-self-screen-t12s.json').read_text())
    unbound = copy.deepcopy(config)
    unbound['artifact'].update(pt_sha256=None, npz_sha256=None)
    (tmp_path / 'unbound.json').write_text(json.dumps(unbound))
    monkeypatch.setattr(dev_value_arms, 'declaration_path', lambda arm: tmp_path / 'unbound.json')
    with pytest.raises(ValueError, match='not bound'):
        model_identity(config)
    meta, _ = synthetic_export(tmp_path / 'value_tiles_dev_t12s', 8, arm='t12s')
    decl = bound_declaration(tmp_path, 't12s', meta)
    monkeypatch.setattr(dev_value_arms, 'declaration_path', lambda arm: decl)
    monkeypatch.setattr(dev_value_arms, 'checkpoint_stem', lambda arm: tmp_path / f'value_tiles_dev_{arm}')
    ident = model_identity(config)
    assert ident['sha256'] == meta['npz_sha256'] and ident['declaration'] == 't12-self-screen-t12s'
    (tmp_path / 'value_tiles_dev_t12s.npz').write_bytes(b'swapped')
    with pytest.raises(ValueError, match='is not the npz pinned'):
        model_identity(config)
    mixed = copy.deepcopy(config)
    mixed['panels'][0]['opponents'][0] = 'planner_parameter'
    with pytest.raises(ValueError, match='evaluated alone'):
        model_identity(mixed)


@pytest.mark.parametrize('arm', ['t12a', 't12b'])
def test_export_round_trips_a_value_arms_checkpoint(tmp_path, arm):
    """scripts/export_t12_dev.py: a value_arms.py-style .pt -> npz + meta that the pinned DEV loader serves."""
    torch = pytest.importorskip('torch')
    sys.path.insert(0, str(ROOT / 'scripts'))
    import arch_bakeoff as ab
    import export_t12_dev as ex
    from catan_ai.dev_value_arms import load_dev_net
    t12 = json.loads((ROOT / 'experiments' / 'value-t12.json').read_text())
    size = {'layers': 6} if arm == 't12b' else None
    torch.manual_seed(0)
    net = ab.make_net(torch, 'tiles', ab.layout(), size=size).eval()
    width = ab.WIDTH
    pt = tmp_path / f'{arm}.pt'
    torch.save({'arm': 'tiles', 'value_arm': arm, 'state': net.state_dict(), 'mean': torch.zeros(width),
                'sd': torch.ones(width), 'size': size, 'epoch': 1, 'val_bce': .5, 'config': {}, 'train': {},
                'params': 1, 'smoke': False, 'init_from_sha256': t12['reference']['pt_sha256'],
                'step0_parity': {'max_abs_logit_diff': 0.0} if arm == 't12b' else None}, pt)
    decl_src = json.loads((ROOT / 'experiments' / f't12-self-screen-{arm}.json').read_text())
    decl = tmp_path / f't12-self-screen-{arm}.json'
    decl.write_text(json.dumps(decl_src))
    stem = tmp_path / f'value_tiles_dev_{arm}'
    binding = ex.main(['--arm', arm, '--pt', str(pt), '--stem', str(stem), '--declaration', str(decl)])
    meta = json.loads(Path(f'{stem}.meta.json').read_text())
    assert binding['pt_sha256'] == _sha(pt) == meta['pt_sha256'] and meta['layers'] == (6 if size else 4)
    assert meta['dev_screen'] == decl_src['name'] and meta['parity_max_abs_diff'] < 1e-4
    decl_src['artifact'].update(pt_sha256=binding['pt_sha256'], npz_sha256=binding['npz_sha256'])
    decl.write_text(json.dumps(decl_src))
    served = load_dev_net(arm, declaration=decl, stem=stem)
    probe = np.load(f'{stem}.npz')['parity_x'][:16].astype(np.float64)
    with torch.no_grad():
        want = net(torch.from_numpy(probe).float()).double().numpy()
    assert np.allclose(served.logits(probe), want, atol=1e-4)
    with pytest.raises(FileExistsError):  # never clobbers
        ex.main(['--arm', arm, '--pt', str(pt), '--stem', str(stem), '--declaration', str(decl)])
    with pytest.raises(SystemExit):  # never a served stem
        ex.main(['--arm', arm, '--pt', str(pt), '--stem', str(tmp_path / 'value_tiles_va_t9'), '--declaration', str(decl)])
    wrong = tmp_path / 'wrong.pt'
    torch.save({**torch.load(pt, weights_only=False), 'value_arm': 't12s'}, wrong)
    with pytest.raises(ValueError, match='tiles checkpoint of'):
        ex.main(['--arm', arm, '--pt', str(wrong), '--stem', str(tmp_path / 'x'), '--declaration', str(decl)])


python_engine = pytest.mark.skipif(__import__('catan_ai.engine', fromlist=['BACKEND']).BACKEND != 'python',
                                   reason='the committed economic checkpoint is bound to the Python engine')


def _bound_dev_arm(tmp_path, monkeypatch, arm='t12a'):
    from catan_ai import dev_value_arms
    meta, _ = synthetic_export(tmp_path / f'value_tiles_dev_{arm}', 9, arm=arm)
    decl = bound_declaration(tmp_path, arm, meta)
    monkeypatch.setattr(dev_value_arms, 'declaration_path', lambda a: decl)
    monkeypatch.setattr(dev_value_arms, 'checkpoint_stem', lambda a: tmp_path / f'value_tiles_dev_{a}')
    return json.loads((ROOT / 'experiments' / f't12-self-screen-{arm}.json').read_text())


def _other_economic_checkpoint(tmp_path):
    """A valid, source-matched economic checkpoint differing from the served one in one weight."""
    from catan_ai.parameter_planner import SERVED_CHECKPOINT, load_parameters
    data = json.loads(Path(SERVED_CHECKPOINT).read_text())
    data['weights'][0] = data['weights'][0] + 1
    path = tmp_path / 'planner_parameter.other.json'
    path.write_text(json.dumps(data))
    load_parameters(path)  # loads: same source, in-bounds weights
    return path


@python_engine
def test_dev_identity_binds_the_economic_checkpoint_every_seat_loads(tmp_path, monkeypatch):
    """Codex HOLD on #117 @7a8f15c: other economic weights at the same source change the identity; an
    explicit non-served override is refused."""
    from catan_ai import parameter_planner
    from catan_ai.bots import make_policy
    from catan_ai.search_eval import model_identity
    monkeypatch.delenv('CATAN_PARAMETER_MODEL', raising=False)
    config = _bound_dev_arm(tmp_path, monkeypatch)
    served = model_identity(config)
    other = _other_economic_checkpoint(tmp_path)
    # another snapshot whose served checkpoint carries other weights: a different identity
    monkeypatch.setattr(parameter_planner, 'SERVED_CHECKPOINT', other)
    assert model_identity(config) != served
    monkeypatch.undo()
    t9_hash = make_policy('planner_offer_accept', 1).model_hash  # T9's base class (AcceptanceOfferPlanner) loader
    assert served['economic']['model_hash'] == served['economic']['loaded_sha256'] == t9_hash
    # this snapshot with an explicit override to those weights: refused
    config = _bound_dev_arm(tmp_path, monkeypatch)
    monkeypatch.setenv('CATAN_PARAMETER_MODEL', str(other))
    with pytest.raises(ValueError, match='not the served binding'):
        model_identity(config)
