"""OH1 OpenHex arena DEV screens of oh1a (experiments/openhex-p1et-oh1a-dev.json, openhex-t9-oh1a-dev.json).

Screen A: ``planner_pv2_tiles_p1et_oh1dev`` (P1+E+T on oh1a) vs 3x P1+E+T; screen B: ``planner_pv2_tiles_t9_oh1dev``
(T9 on oh1a) vs 3x T9. Pure tests: the predeclared declarations, power at multiplicity 2, the pin checks, the seal
and the served API. Game tests need NumPy and the local T9 + P1 weights; the real admission test also needs the
local oh1a export (``checkpoints/value_tiles_dev_oh1a.{npz,meta.json}``). Weights are never committed."""
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tests'))

from catan_ai import openhex_p1et_t12 as pt  # noqa: E402
from catan_ai.value_arms_serving import RELEASE_NPZ  # noqa: E402

try:
    import numpy  # noqa: F401
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False
CHECKPOINTS = ROOT / 'checkpoints'
HAVE_WEIGHTS = all((CHECKPOINTS / f'value_tiles_va_{a}.npz').exists() for a in ('t9', 'p1'))
HAVE_OH1A = all((CHECKPOINTS / f'value_tiles_dev_oh1a{ext}').exists() for ext in ('.npz', '.meta.json'))
needs_model = pytest.mark.skipif(not (HAVE_NUMPY and HAVE_WEIGHTS), reason='needs numpy and the local T9 + P1 weights')
needs_oh1a = pytest.mark.skipif(not (HAVE_NUMPY and HAVE_WEIGHTS and HAVE_OH1A),
                                reason='needs numpy, the local T9 + P1 weights and the local oh1a export')
P1ET, T9 = 'ours:planner_pv2_tiles_va_p1_oh_et', 'ours:planner_pv2_tiles_va_t9'
SCREENS = {   # declaration, candidate policy, class, base seat, gated pair, seeds
    'A': (pt.OH1_P1ET_DECLARATION, pt.OH1_P1ET_POLICY, pt.P1ETOH1DevPlanner, P1ET, ('f1-p1et-oh1a', 'f1-p1et'),
          [9760000, 300]),
    'B': (pt.OH1_T9_DECLARATION, pt.OH1_T9_POLICY, pt.T9OH1DevPlanner, T9, ('f1-t9-oh1a', 'f1-t9'), [9760300, 300]),
}
OH1A_PT = '0cfc70b415f47d82f8cff524b06bdac208fe764326dfd66079bedd4fec866fac'   # ultra oh1a.pt = oh1a-train.json


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _copy(tmp_path, decl, mutate=None, **changes):
    data = json.loads(Path(decl).read_text())
    data.update(changes)
    if mutate:
        mutate(data)
    path = tmp_path / f'{len(list(tmp_path.glob("*.json")))}-{Path(decl).name}'   # never overwrites its source
    path.write_text(json.dumps(data))
    return path


@pytest.fixture
def no_arm_env(monkeypatch):
    """Teardown removes what admit() exports."""
    from tools.openhex import arena
    for name in (arena.STRICT_ENV, arena.SELECTED_ARM_ENV):
        monkeypatch.setenv(name, '')
        monkeypatch.delenv(name)


@pytest.fixture
def active_binding(tmp_path, monkeypatch):
    """As tests/test_t12_dev.py: the committed economic checkpoint under Python; under Cython a temporary
    parity-bound copy with its bind receipt, so the bare native job needs no launcher-written local bind."""
    from catan_ai.engine import BACKEND
    monkeypatch.delenv('CATAN_PARAMETER_MODEL', raising=False)
    if BACKEND != 'cython':
        return None
    from catan_ai import local_checkpoint
    from catan_ai.experiments import source_files
    from catan_ai.parameter_planner import SERVED_CHECKPOINT
    raw = Path(SERVED_CHECKPOINT).read_bytes()
    path = tmp_path / 'planner_parameter.cython.json'
    path.write_text(json.dumps(dict(json.loads(raw), source=source_files())))
    path.with_suffix('.receipt.json').write_text(json.dumps({
        'python_checkpoint_sha256': hashlib.sha256(raw).hexdigest(), 'checkpoint_sha256': _sha(path),
        'weights_identical': True, 'checkpoint': str(path)}))
    monkeypatch.setattr(local_checkpoint, 'CYTHON_PARAMETER_CHECKPOINT', path)
    monkeypatch.setenv('CATAN_PARAMETER_MODEL', str(path))
    return path


# ------------------------------------------------------------------------------------------------ declarations
@pytest.mark.parametrize('screen', sorted(SCREENS))
def test_declaration_is_predeclared_powered_and_pairs_only_the_gate(screen):
    from tools.openhex import arena
    decl, policy, _, base, (cand, ctrl), seeds = SCREENS[screen]
    config, _ = arena.load_config(decl)
    assert config['role'] == arena.DEV_ROLE and config['status'] in ('predeclared', 'ready')   # launch flips status
    assert config['selected_arm'] == 'oh1a' and set(config['arm_pins']) == {'oh1a'}
    pin = config['arm_pins']['oh1a']
    assert (pin['arm'], pin['dev_screen'], pin['stem'], pin['pt_sha256']) == (
        'oh1a', 'value-oh1', 'checkpoints/value_tiles_dev_oh1a', OH1A_PT)
    assert pin['npz_sha256'] not in RELEASE_NPZ.values()
    assert config['seeds'] == seeds and config['artifacts'] == {} and config['reported'] == []
    assert config['multiplicity'] == 2 and config['analysis']['alpha'] == .05 / 2
    gate, = config['gates']
    assert (gate['candidate'], gate['control']) == (cand, ctrl)
    assert (gate['min_point'], gate['min_lcb'], gate['max_rejected'], gate['max_p95_ms']) == (.03, 0.0, 0, 2000)
    assert (gate['alternative'], gate['planning_sigma']) == (.05, .3)
    assert [(m['name'], m['candidate']) for m in config['matchups']] == [(cand, f'ours:{policy}'), (ctrl, base)]
    assert all(m['opponents'] == [base] * 3 for m in config['matchups'])
    assert 'ladder' in config['strength']['caveat'] and 'copies of our own bot' in config['strength']['caveat']


def test_the_two_screens_share_one_pin_and_use_disjoint_seeds():
    a, b = (json.loads(SCREENS[s][0].read_text()) for s in 'AB')
    assert a['arm_pins'] == b['arm_pins']
    (fa, na), (fb, _) = a['seeds'], b['seeds']
    assert fa >= 9760000 and fb >= fa + na


@pytest.mark.parametrize('screen', sorted(SCREENS))
def test_power_at_multiplicity_two_refuses_fewer_seeds_and_another_alpha(screen):
    from tools.openhex import arena
    config = json.loads(SCREENS[screen][0].read_text())
    power = arena.check_power(config)
    block = config['power']['gates']['F1']
    assert power['joint'] >= config['power']['power'] == .8
    assert power['gates']['F1']['pass_probability'] == block['pass_probability_at_300']
    assert power['gates']['F1']['point_threshold'] == block['point_threshold_at_300']
    first = config['seeds'][0]
    arena.check_power(dict(config, seeds=[first, block['required_seeds_for_0.8']]))
    with pytest.raises(arena.AdmissionRefused, match='underpowered'):
        arena.check_power(dict(config, seeds=[first, block['required_seeds_for_0.8'] - 1]))
    with pytest.raises(arena.AdmissionRefused, match='alpha'):   # Bonferroni declared, alpha not adjusted
        arena.check_power(dict(config, analysis=dict(config['analysis'], alpha=.05)))
    with pytest.raises(arena.AdmissionRefused, match='alpha'):   # alpha adjusted, multiplicity dropped
        arena.check_power({k: v for k, v in config.items() if k != 'multiplicity'})
    single = dict(config, multiplicity=1, analysis=dict(config['analysis'], alpha=.05))
    assert arena.check_power(single)['joint'] > power['joint']   # .05 alone is easier: the .025 plan is binding


@pytest.mark.parametrize('screen', sorted(SCREENS))
def test_launch_refuses_a_predeclared_copy_before_any_game(tmp_path, screen, no_arm_env):
    from scripts import openhex_arena as cli
    copy = _copy(tmp_path, SCREENS[screen][0], status='predeclared')
    assert cli.run(copy, tmp_path / 'out', 1, (0, 1), None, True) == 2
    assert not (tmp_path / 'out').exists()


# ------------------------------------------------------------------------------------------------ pins
@pytest.mark.parametrize('screen', sorted(SCREENS))
def test_selected_pin_is_the_declared_oh1a_pin(screen):
    decl = SCREENS[screen][0]
    pin = json.loads(decl.read_text())['arm_pins']['oh1a']
    got = pt.selected_pin('oh1a', decl)
    assert (got['npz_sha256'], got['pt_sha256'], got['declaration']) == (pin['npz_sha256'], pin['pt_sha256'],
                                                                          'value-oh1')


def test_pin_mismatches_and_foreign_families_are_refused(tmp_path):
    decl = pt.OH1_T9_DECLARATION
    for field, value, match in (('npz_sha256', RELEASE_NPZ['t9'], 'release export'),
                                ('npz_sha256', RELEASE_NPZ['p1'], 'release export'),
                                ('npz_sha256', None, 'not bound'), ('pt_sha256', 'x' * 64, 'not bound'),
                                ('dev_screen', 't12-self-screen-t12a', 'dev_screen'), ('arm', 't12a', 'does not declare')):
        path = _copy(tmp_path, decl, lambda d, f=field, v=value: d['arm_pins']['oh1a'].__setitem__(f, v))
        with pytest.raises(ValueError, match=match):
            pt.selected_pin('oh1a', path)
    extra = _copy(tmp_path, decl, lambda d: d['arm_pins'].__setitem__('t12a', dict(d['arm_pins']['oh1a'], arm='t12a')))
    with pytest.raises(ValueError, match='arm_pins must name exactly'):
        pt.selected_pin('oh1a', extra)
    for arm in ('oh1b', 't9', 'OH1A'):
        with pytest.raises(ValueError, match='is not one of'):
            pt.selected_pin(arm, decl)
    with pytest.raises(ValueError, match='arm_pins must name exactly'):   # #120's T12 declaration has no oh1a
        pt.selected_pin('oh1a', pt.DECLARATION)
    with pytest.raises(ValueError, match='arm_pins must name exactly'):   # and ours has no T12 arm
        pt.selected_pin('t12s', decl)


@pytest.mark.parametrize('screen', sorted(SCREENS))
def test_policy_refuses_without_an_admitted_arm(screen, monkeypatch):
    from catan_ai.bots import make_policy
    monkeypatch.delenv(pt.ARM_ENV, raising=False)
    with pytest.raises(ValueError, match='no selected OH1 arm'):
        make_policy(SCREENS[screen][1], 1)


def test_the_oh1a_net_loads_only_its_pinned_digests(tmp_path):
    """Synthetic oh1a export: loads under its own pin; any other npz, .pt, arm or dev_screen is refused."""
    pytest.importorskip('numpy')
    from catan_ai.dev_value_arms import load_dev_net
    from test_t12_dev import synthetic_export
    meta, _ = synthetic_export(tmp_path / 'w', 3, arm='oh1a', dev_screen='value-oh1')
    decl = _copy(tmp_path, pt.OH1_P1ET_DECLARATION,
                 lambda d: d['arm_pins']['oh1a'].update(npz_sha256=meta['npz_sha256'], pt_sha256=meta['pt_sha256']))
    net = load_dev_net('oh1a', pin=pt.selected_pin('oh1a', decl), stem=tmp_path / 'w')
    assert net.meta['npz_sha256'] == meta['npz_sha256'] and net.layers == 4
    for field, value, match in (('npz_sha256', '1' * 64, 'is not the npz pinned'),
                                ('pt_sha256', '2' * 64, 'disagrees with the value-oh1 pin')):
        bad = _copy(tmp_path, decl, lambda d, f=field, v=value: d['arm_pins']['oh1a'].__setitem__(f, v))
        with pytest.raises(ValueError, match=match):
            load_dev_net('oh1a', pin=pt.selected_pin('oh1a', bad), stem=tmp_path / 'w')
    other, _ = synthetic_export(tmp_path / 'x', 4, arm='t12a')   # a T12 export under the oh1a pin of its bytes
    wrong = _copy(tmp_path, decl,
                  lambda d: d['arm_pins']['oh1a'].update(npz_sha256=other['npz_sha256'], pt_sha256=other['pt_sha256']))
    with pytest.raises(ValueError, match='disagrees with the value-oh1 pin'):
        load_dev_net('oh1a', pin=pt.selected_pin('oh1a', wrong), stem=tmp_path / 'x')


@needs_oh1a
def test_the_local_export_is_the_pinned_oh1a():
    from catan_ai.dev_value_arms import load_dev_net
    pin = pt.selected_pin('oh1a', pt.OH1_T9_DECLARATION)
    net = load_dev_net('oh1a', pin=pin)
    assert net.meta['npz_sha256'] == pin['npz_sha256'] == _sha(CHECKPOINTS / 'value_tiles_dev_oh1a.npz')
    assert (net.meta['pt_sha256'], net.meta['value_arm'], net.meta['dev_screen']) == (OH1A_PT, 'oh1a', 'value-oh1')


def test_exporter_accepts_only_the_declared_oh1_checkpoint():
    pytest.importorskip('numpy')
    sys.path.insert(0, str(ROOT / 'scripts'))
    import export_t12_dev as ex
    ok = {'arm': 'tiles', 'value_arm': 'oh1a', 'smoke': False, 'size': None,
          'init_from_sha256': json.loads((ROOT / 'experiments' / 'value-oh1.json').read_text())['reference']['pt_sha256']}
    assert ex.check_checkpoint(ok, 'oh1a', None) == 'value-oh1'
    for bad, match in ((dict(ok, init_from_sha256='0' * 64), 'init_from_sha256'), (dict(ok, smoke=True), 'non-smoke'),
                       (dict(ok, value_arm='oh1b'), 'non-smoke'), (dict(ok, size={'layers': 6}), 'layers')):
        with pytest.raises(ValueError, match=match):
            ex.check_checkpoint(bad, 'oh1a', None)
    with pytest.raises(ValueError, match='no self-screen'):
        ex.check_checkpoint(ok, 'oh1a', ROOT / 'experiments' / 't12-self-screen-t12a.json')


def test_served_api_never_offers_the_dev_candidates():
    pytest.importorskip('fastapi')
    from typing import get_args
    import pydantic
    from catan_ai import api
    offered = set(get_args(get_args(api.NewGame.model_fields['opponent'].annotation)[0]))
    listed = offered | set(api.CHECKPOINT_POLICIES) | set(api.VALUE_WEIGHT_POLICIES) | set(api._VALUE_WEIGHTS)
    for screen in SCREENS:
        policy = SCREENS[screen][1]
        assert policy not in listed
        with pytest.raises(pydantic.ValidationError):
            api.NewGame(opponent=policy)
    assert not any('oh1' in name for name in listed) and 'oh1' not in api.SERVED_POLICY


# ------------------------------------------------------------------------------------------------ seal
def _seal(config, policy, base, npz=None, pt_sha=None, arm='oh1a'):
    pin = config['arm_pins']['oh1a']
    npz, pt_sha = npz or pin['npz_sha256'], pt_sha or pin['pt_sha256']
    return {'artifacts': {}, 'economic': {'model_hash': 'm'}, 'power': {}, 'selected_arm': 'oh1a',
            'policies': {f'ours:{policy}': {'policy': policy, 'dev_arm': arm, 'dev_npz_sha256': npz,
                                            'dev_pt_sha256': pt_sha, 'value_npz_sha256': npz},
                         base: {'policy': base[5:], 'value_npz_sha256': RELEASE_NPZ['t9']}}}


@pytest.mark.parametrize('screen', sorted(SCREENS))
def test_seal_check_accepts_only_the_declared_oh1a_identity(screen):
    from tools.openhex import arena
    decl, policy, _, base, _, _ = SCREENS[screen]
    config = json.loads(decl.read_text())
    arena.check_selected_arm_seal(config, _seal(config, policy, base))
    for bad in (_seal(config, policy, base, npz=RELEASE_NPZ['t9']), _seal(config, policy, base, pt_sha='1' * 64),
                _seal(config, policy, base, arm='t12s')):
        with pytest.raises(arena.AdmissionRefused, match="not the config's arm_pins"):
            arena.check_selected_arm_seal(config, bad)
    with pytest.raises(arena.AdmissionRefused, match='no seat loaded'):
        arena.check_selected_arm_seal(config, dict(_seal(config, policy, base), policies={}))


def _admission_runs_here():
    from catan_ai.engine import BACKEND
    if BACKEND == 'python':
        return True
    from catan_ai.local_checkpoint import CYTHON_PARAMETER_CHECKPOINT
    from catan_ai.parameter_planner import SERVED_CHECKPOINT
    receipt = Path(CYTHON_PARAMETER_CHECKPOINT).with_suffix('.receipt.json')
    return receipt.exists() and json.loads(receipt.read_text()).get('python_checkpoint_sha256') == _sha(SERVED_CHECKPOINT)


@needs_oh1a
@pytest.mark.skipif(not _admission_runs_here(), reason='Cython without a fresh local bind: the real admission is run '
                    'through scripts/cython_run.py -- ... --admit-only')
@pytest.mark.parametrize('screen', sorted(SCREENS))
def test_arena_admission_seals_oh1a_for_the_candidate_and_release_nets_for_the_opponents(screen, no_arm_env):
    from tools.openhex import arena
    decl, policy, _, base, _, _ = SCREENS[screen]
    config = dict(json.loads(decl.read_text()), status='ready')
    record = arena.admit(config)
    assert record['selected_arm'] == 'oh1a' == os.environ[arena.SELECTED_ARM_ENV]
    cand, opp = record['policies'][f'ours:{policy}'], record['policies'][base]
    pin = config['arm_pins']['oh1a']
    assert cand['value_npz_sha256'] == cand['dev_npz_sha256'] == pin['npz_sha256'] == _sha(
        CHECKPOINTS / 'value_tiles_dev_oh1a.npz')
    assert (cand['dev_arm'], cand['dev_pt_sha256'], cand['dev_screen']) == ('oh1a', OH1A_PT, 'value-oh1')
    assert opp['value_npz_sha256'] == RELEASE_NPZ['t9'] and 'dev_arm' not in opp
    for seat in (cand, opp):
        assert seat['model_hash'] == record['economic']['model_hash']
        assert seat.get('setup_npz_sha256') == (RELEASE_NPZ['p1'] if screen == 'A' else None)
    if screen == 'A':
        assert cand['switches'] == opp['switches'] == 'ET'
    bad = json.loads(json.dumps(config))
    bad['arm_pins']['oh1a']['npz_sha256'] = '1' * 64   # a submitted pin the candidate did not load
    with pytest.raises(arena.AdmissionRefused, match="not the config's arm_pins"):
        arena.admit(bad)


# ------------------------------------------------------------------------------------------------ games
def _t9_repacked(tmp_path, seed):
    """T9's release arrays re-packed as a synthetic oh1a export (new probe, so new bytes: release bytes are refused)."""
    import numpy as np
    from test_t12_dev import synthetic_export
    with np.load(CHECKPOINTS / 'value_tiles_va_t9.npz') as z:
        base = {k: z[k] for k in z.files if k.startswith('w:') or k in ('mean', 'sd')}
    meta, _ = synthetic_export(tmp_path / 'w', seed, arm='oh1a', dev_screen='value-oh1', base=base)
    assert meta['npz_sha256'] not in RELEASE_NPZ.values()
    return meta


@needs_model
@pytest.mark.parametrize('screen,seed', [('A', 61), ('A', 62), ('B', 61), ('B', 62)])
def test_on_t9_weights_the_candidate_is_its_unmodified_base_action_for_action(tmp_path, screen, seed, active_binding):
    """Pinned to T9's weights, each candidate decides exactly as the served base policy (its own T9 net)."""
    from catan_ai.bots import make_policy
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    decl, policy, cls, base, _, _ = SCREENS[screen]
    meta = _t9_repacked(tmp_path, seed)
    path = _copy(tmp_path, decl,
                 lambda d: d['arm_pins']['oh1a'].update(npz_sha256=meta['npz_sha256'], pt_sha256=meta['pt_sha256']))
    dev = cls(random.Random(seed), arm='oh1a', declaration=path, stem=tmp_path / 'w')
    ref = make_policy(base[5:], seed)   # the served base, same rng seed
    assert isinstance(dev, type(ref).__mro__[1])   # ValueArmPlanner (B) or OpenHexTunedP1Planner (A)
    assert dev.net.meta['npz_sha256'] == meta['npz_sha256'] and ref.net.meta['npz_sha256'] == RELEASE_NPZ['t9']
    others = [make_policy(base[5:], seed * 7 + s) for s in range(1, 4)]
    game = Game.new([f'p{s}' for s in range(4)], seed)
    compared, phases = 0, set()
    while game.winner is None and compared < 4000:
        seat = game.current
        if seat == 0:
            view = Observation.for_policy(game, 0, dev)
            a = dev.choose(view, 0)
            assert a == ref.choose(Observation.for_policy(game, 0, ref), 0)
            compared += 1
            phases.add(view.phase)
        else:
            a = others[seat - 1].choose(Observation.for_policy(game, seat, others[seat - 1]), seat)
        game.apply(seat, a)
    assert 'actions' in phases and compared > 50
    assert getattr(dev, 'stats', None) == getattr(ref, 'stats', None)
