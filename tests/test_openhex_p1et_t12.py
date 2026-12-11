"""P1+E+T on the selected T12 DEV net (``planner_pv2_tiles_p1et_t12dev``, experiments/openhex-p1et-t12-dev.json).

Pure tests: the predeclared declaration, the fail-closed ``selected_arm`` admission, the pin checks and the served
API. Game tests need NumPy and the local T9 + P1 weights; the real admission test also needs the local T12 DEV
exports (``checkpoints/value_tiles_dev_<arm>.{npz,meta.json}``). Weights are never committed."""
import hashlib
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tests'))

from catan_ai import openhex_p1et_t12 as pt  # noqa: E402
from catan_ai.dev_value_arms import DEV_ARMS  # noqa: E402
from catan_ai.value_arms_serving import RELEASE_NPZ  # noqa: E402

try:
    import numpy  # noqa: F401
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False
CHECKPOINTS = ROOT / 'checkpoints'
HAVE_WEIGHTS = all((CHECKPOINTS / f'value_tiles_va_{a}.npz').exists() for a in ('t9', 'p1'))
HAVE_DEV = all((CHECKPOINTS / f'value_tiles_dev_{a}{ext}').exists() for a in DEV_ARMS for ext in ('.npz', '.meta.json'))
needs_model = pytest.mark.skipif(not (HAVE_NUMPY and HAVE_WEIGHTS), reason='needs numpy and the local T9 + P1 weights')
needs_dev = pytest.mark.skipif(not (HAVE_NUMPY and HAVE_WEIGHTS and HAVE_DEV),
                               reason='needs numpy, the local T9 + P1 weights and the local T12 DEV exports')
DEV = ROOT / 'experiments' / 'openhex-p1et-t12-dev.json'
CAND = f'ours:{pt.POLICY}'
P1ET = 'ours:planner_pv2_tiles_va_p1_oh_et'


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _copy(tmp_path, **changes):
    data = json.loads(DEV.read_text())
    data.update(changes)
    path = tmp_path / 'dev.json'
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


# ------------------------------------------------------------------------------------------------ declaration
def test_declaration_is_predeclared_powered_and_pairs_only_the_gate():
    from tools.openhex import arena
    config, _ = arena.load_config(DEV)
    assert config['role'] == arena.DEV_ROLE and config['status'] in ('predeclared', 'ready')  # launch flips status
    assert config['selected_arm'] is None or config['selected_arm'] in DEV_ARMS   # set only by the launch commit
    if config['status'] == 'ready':
        assert config['selected_arm'] in DEV_ARMS
    assert config['seeds'] == [9730000, 240] and config['artifacts'] == {} and config['reported'] == []
    gate, = config['gates']
    assert (gate['candidate'], gate['control']) == ('f1-p1et-t12', 'f1-p1et')
    assert (gate['min_point'], gate['min_lcb'], gate['max_rejected'], gate['max_p95_ms']) == (.03, 0.0, 0, 2000)
    assert (gate['alternative'], gate['planning_sigma']) == (.05, .3)
    assert [(m['name'], m['candidate']) for m in config['matchups']] == [('f1-p1et-t12', CAND), ('f1-p1et', P1ET)]
    assert all(m['opponents'] == [P1ET] * 3 for m in config['matchups'])
    power = arena.check_power(config)
    assert power['joint'] >= config['power']['power'] == .8
    assert power['gates']['F1']['pass_probability'] == config['power']['gates']['F1']['pass_probability_at_240']
    with pytest.raises(arena.AdmissionRefused, match='underpowered'):
        arena.check_power(dict(config, seeds=[9730000, config['power']['gates']['F1']['required_seeds_for_0.8'] - 1]))


def test_arm_pins_name_every_arm_and_agree_with_bound_self_screens():
    config = json.loads(DEV.read_text())
    assert set(config['arm_pins']) == set(DEV_ARMS)
    for arm, pin in config['arm_pins'].items():
        assert pin['arm'] == arm and pin['dev_screen'] == f't12-self-screen-{arm}'
        assert pin['stem'] == f'checkpoints/value_tiles_dev_{arm}' and pin['npz_sha256'] not in {
            v for k, v in RELEASE_NPZ.items() if k != arm}   # t12s's own release (row 12) is its DEV export
        got = pt.selected_pin(arm)   # also checks the self-screen pin whenever it is bound on this tree
        assert (got['npz_sha256'], got['pt_sha256']) == (pin['npz_sha256'], pin['pt_sha256'])


def test_launch_refuses_a_predeclared_copy_before_any_game(tmp_path):
    from scripts import openhex_arena as cli
    copy = _copy(tmp_path, status='predeclared', selected_arm='t12s')
    assert cli.run(copy, tmp_path / 'out', 1, (0, 1), None, True) == 2
    assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('arm', [None, 't9', 'T12S', 7, 't12x'])
def test_admission_refuses_a_null_or_unknown_selected_arm(tmp_path, arm, no_arm_env):
    from scripts import openhex_arena as cli
    from tools.openhex import arena
    config = dict(json.loads(DEV.read_text()), status='ready', selected_arm=arm)
    match = 'selected_arm is null' if arm is None else 'not one of the declared arm_pins'
    with pytest.raises(arena.AdmissionRefused, match=match):
        arena.bind_selected_arm(config)
    import os
    assert arena.SELECTED_ARM_ENV not in os.environ
    path = _copy(tmp_path, status='ready', selected_arm=arm)
    assert cli.admit_only(path) == 2
    assert cli.run(path, tmp_path / 'out', 1, (0, 1), None, True) == 2 and not (tmp_path / 'out').exists()


def test_committed_null_declaration_is_refused_by_admission(no_arm_env):
    from scripts import openhex_arena as cli
    if json.loads(DEV.read_text())['selected_arm'] is not None:
        pytest.skip('the launch commit has set selected_arm')
    assert cli.admit_only(DEV) == 2


def test_an_arm_pin_outside_the_dev_arms_is_refused_by_the_policy(tmp_path, monkeypatch):
    from tools.openhex import arena
    data = json.loads(DEV.read_text())
    data['arm_pins']['t9'] = dict(data['arm_pins']['t12a'], arm='t9')
    config = dict(data, selected_arm='t9')
    path = tmp_path / 'dev.json'
    path.write_text(json.dumps(data))
    monkeypatch.setenv(arena.SELECTED_ARM_ENV, '')
    assert arena.bind_selected_arm(config) == 't9'   # the arena checks only the declared keys ...
    with pytest.raises(ValueError, match='is not one of'):  # ... the policy only knows the three T12 arms
        pt.P1ETT12DevPlanner(random.Random(1), declaration=path)
    with pytest.raises(ValueError, match='arm_pins must name exactly'):
        pt.selected_pin('t12a', path)


def test_policy_refuses_without_an_admitted_arm(monkeypatch):
    from catan_ai.bots import make_policy
    monkeypatch.delenv(pt.ARM_ENV, raising=False)
    with pytest.raises(ValueError, match='no selected T12 arm'):
        make_policy(pt.POLICY, 1)


def test_pin_mismatches_are_refused(tmp_path):
    data = json.loads(DEV.read_text())
    screen = json.loads((ROOT / 'experiments' / 't12-self-screen-t12s.json').read_text())
    other = tmp_path / 'screen.json'
    other.write_text(json.dumps(dict(screen, artifact=dict(screen['artifact'], npz_sha256='1' * 64, pt_sha256='2' * 64))))
    with pytest.raises(ValueError, match='disagrees with the pin bound'):
        pt.selected_pin('t12s', screen=other)
    for field, value, match in (('npz_sha256', RELEASE_NPZ['t9'], 'release export'), ('npz_sha256', None, 'not bound'),
                                ('dev_screen', 't12-self-screen-t12a', 'dev_screen'), ('arm', 't12a', 'does not declare')):
        bad = json.loads(json.dumps(data))
        bad['arm_pins']['t12s'][field] = value
        path = tmp_path / 'bad.json'
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match=match):
            pt.selected_pin('t12s', path)


def test_served_api_never_offers_the_dev_candidate():
    pytest.importorskip('fastapi')
    from typing import get_args
    import pydantic
    from catan_ai import api
    offered = set(get_args(get_args(api.NewGame.model_fields['opponent'].annotation)[0]))
    listed = offered | set(api.CHECKPOINT_POLICIES) | set(api.VALUE_WEIGHT_POLICIES) | set(api._VALUE_WEIGHTS)
    # The served P1+E+T+t12s (release row 12) is a release name with release pins, never this DEV candidate.
    assert pt.POLICY not in listed and {name for name in listed if 't12' in name} == {'planner_pv2_tiles_va_p1_oh_et_t12s'}
    assert 't12dev' not in api.SERVED_POLICY and api.SERVED_POLICY != pt.POLICY
    with pytest.raises(pydantic.ValidationError):
        api.NewGame(opponent=pt.POLICY)


# ------------------------------------------------------------------------------------------------ games
@needs_model
@pytest.mark.parametrize('seed', [51, 52])
def test_on_the_same_net_bytes_it_is_p1_et_action_for_action(tmp_path, seed, active_binding):
    """Pinned to a synthetic export, and P1+E+T given the same bytes: every decision is P1+E+T's."""
    from catan_ai import openhex_tuned as ot
    from catan_ai.bots import make_policy
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    from catan_ai.tiles_value import TilesValueNet
    from test_t12_dev import synthetic_export
    meta, _ = synthetic_export(tmp_path / 'w', seed, arm='t12a')
    data = json.loads(DEV.read_text())
    data['arm_pins']['t12a'].update(npz_sha256=meta['npz_sha256'], pt_sha256=meta['pt_sha256'])
    decl, screen = tmp_path / 'dev.json', tmp_path / 'screen.json'
    decl.write_text(json.dumps(data))
    s = json.loads((ROOT / 'experiments' / 't12-self-screen-t12a.json').read_text())
    screen.write_text(json.dumps(dict(s, artifact=dict(s['artifact'], npz_sha256=None, pt_sha256=None))))
    dev = pt.P1ETT12DevPlanner(random.Random(seed), arm='t12a', declaration=decl, screen=screen, stem=tmp_path / 'w')
    ref = ot.make('ET', random.Random(seed), base='p1')
    ref.net = TilesValueNet(tmp_path / 'w')
    assert dev.net.meta['npz_sha256'] == ref.net.meta['npz_sha256'] == meta['npz_sha256']
    assert dev.setup_net.meta['npz_sha256'] == RELEASE_NPZ['p1']
    others = [make_policy('planner_pv2_tiles_va_p1', seed * 7 + s) for s in range(1, 4)]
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
    assert dev.stats == ref.stats and 'actions' in phases and compared > 50
    assert dev.stats['settle_forced'] + dev.stats['road_bias_changed'] + dev.stats['oh_offers'] > 0  # E and T acted


def _admission_runs_here():
    """In-process admission pins the served economic binding: the committed checkpoint under Python, a fresh
    launcher-written local bind under Cython (as tests/test_openhex_arena.py needs_cython_bind)."""
    from catan_ai.engine import BACKEND
    if BACKEND == 'python':
        return True
    from catan_ai.local_checkpoint import CYTHON_PARAMETER_CHECKPOINT
    from catan_ai.parameter_planner import SERVED_CHECKPOINT
    receipt = Path(CYTHON_PARAMETER_CHECKPOINT).with_suffix('.receipt.json')
    return receipt.exists() and json.loads(receipt.read_text()).get('python_checkpoint_sha256') == _sha(SERVED_CHECKPOINT)


@needs_dev
@pytest.mark.skipif(not _admission_runs_here(), reason='Cython without a fresh local bind: the real admission is run '
                    'through scripts/cython_run.py -- ... --admit-only')
def test_arena_admission_seals_the_dev_npz_and_the_release_opponents(no_arm_env):
    from tools.openhex import arena
    import os
    config = dict(json.loads(DEV.read_text()), status='ready', selected_arm='t12s')
    record = arena.admit(config)
    assert record['selected_arm'] == 't12s' == os.environ[arena.SELECTED_ARM_ENV]
    cand, opp = record['policies'][CAND], record['policies'][P1ET]
    pin = config['arm_pins']['t12s']
    assert cand['value_npz_sha256'] == cand['dev_npz_sha256'] == pin['npz_sha256'] == _sha(CHECKPOINTS / 'value_tiles_dev_t12s.npz')
    assert (cand['dev_arm'], cand['dev_pt_sha256'], cand['switches']) == ('t12s', pin['pt_sha256'], 'ET')
    assert opp['value_npz_sha256'] == RELEASE_NPZ['t9'] and 'dev_arm' not in opp
    for seat in (cand, opp):
        assert seat['setup_npz_sha256'] == RELEASE_NPZ['p1'] and seat['model_hash'] == record['economic']['model_hash']


# ------------------------------------------------------------------------------------------------ Codex HOLD #120
def _mismatched(config, field='npz_sha256'):
    """The submitted config, ready, selecting t12s, with ``arm_pins.t12s[field]`` replaced by all 1s."""
    data = json.loads(json.dumps(config))
    data.update(status='ready', selected_arm='t12s')
    data['arm_pins']['t12s'][field] = '1' * 64
    return data


@needs_dev
@pytest.mark.skipif(not _admission_runs_here(), reason='Cython without a fresh local bind: the real admission is run '
                    'through scripts/cython_run.py -- ... --admit-only')
@pytest.mark.parametrize('field', ['npz_sha256', 'pt_sha256'])
def test_admission_refuses_a_submitted_pin_the_candidate_did_not_load(field, no_arm_env):
    """Regression (Codex HOLD on #120 @6514a66): the policy loads the committed pin; a submitted config with another
    pin for the selected arm must not be admitted with the committed bytes sealed under it."""
    from tools.openhex import arena
    with pytest.raises(arena.AdmissionRefused, match="not the config's arm_pins"):
        arena.admit(_mismatched(json.loads(DEV.read_text()), field))


def _seal(config, arm='t12s'):
    pin = config['arm_pins'][arm]
    return {'artifacts': {}, 'economic': {'model_hash': 'm'}, 'power': {}, 'selected_arm': arm,
            'policies': {CAND: {'policy': pt.POLICY, 'dev_arm': arm, 'dev_npz_sha256': pin['npz_sha256'],
                                'dev_pt_sha256': pin['pt_sha256'], 'value_npz_sha256': pin['npz_sha256']},
                         P1ET: {'policy': 'planner_pv2_tiles_va_p1_oh_et', 'value_npz_sha256': RELEASE_NPZ['t9']}}}


def _receipts(config, seal):
    from test_openhex_arena import _dev_receipt
    first, n = config['seeds']
    shares = {s: .25 for s in range(first, first + n)}
    return {name: _dev_receipt(config, name, shares, seal=seal) for name in ('f1-p1et-t12', 'f1-p1et')}


@pytest.mark.parametrize('field', ['npz_sha256', 'pt_sha256'])
def test_receipts_whose_seal_disagrees_with_their_config_pins_are_refused(field):
    """Regression (Codex HOLD on #120 @6514a66): pair and verdict refuse a receipt whose sealed candidate identity is
    not its own config's arm_pins[selected_arm]."""
    from tools.openhex import arena
    good = dict(json.loads(DEV.read_text()), status='ready', selected_arm='t12s')
    ok = _receipts(good, _seal(good))
    assert arena.pair(ok['f1-p1et-t12'], ok['f1-p1et'])['paired']['point'] == 0
    bad = _mismatched(good, field)
    receipts = _receipts(bad, _seal(good))   # the committed bytes sealed under the submitted, other pin
    with pytest.raises(arena.PairingRefused, match="not the config's arm_pins"):
        arena.pair(receipts['f1-p1et-t12'], receipts['f1-p1et'])
    with pytest.raises(arena.PairingRefused, match="not the config's arm_pins"):
        arena.verdict(bad, receipts)
    other_arm = _receipts(good, dict(_seal(good, 't12a'), selected_arm='t12s'))
    with pytest.raises(arena.PairingRefused, match="not the config's arm_pins"):
        arena.pair(other_arm['f1-p1et-t12'], other_arm['f1-p1et'])
    no_seat = _receipts(good, dict(_seal(good), policies={}))
    with pytest.raises(arena.PairingRefused, match='no seat loaded'):
        arena.pair(no_seat['f1-p1et-t12'], no_seat['f1-p1et'])
