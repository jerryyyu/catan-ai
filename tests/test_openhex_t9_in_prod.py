"""The predeclared confirmation screen of the production policy against 3x T9 (experiments/openhex-t9-in-prod-dev.json):
declaration fields, gate and power, the launch refusal while predeclared, and admission sealing each seat's nets.

The admission test needs NumPy and the local T9 and P1 weights (``checkpoints/value_tiles_va_{t9,p1}.npz``, never
committed)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

try:
    import numpy  # noqa: F401
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False
HAVE_WEIGHTS = all((ROOT / 'checkpoints' / f'value_tiles_va_{a}.npz').exists() for a in ('t9', 'p1'))
needs_model = pytest.mark.skipif(not (HAVE_NUMPY and HAVE_WEIGHTS), reason='needs numpy and the local T9 + P1 weights')
DECL = ROOT / 'experiments' / 'openhex-t9-in-prod-dev.json'
T9 = 'ours:planner_pv2_tiles_va_t9'
P1 = 'ours:planner_pv2_tiles_va_p1'
PROD = 'ours:planner_pv2_tiles_va_p1_oh_et'


def test_declaration_fields_gate_and_power():
    from catan_ai.bots import OPENHEX_TUNED_P1
    from tools.openhex import arena
    config, _ = arena.load_config(DECL)
    assert config['role'] == arena.DEV_ROLE and config['artifacts'] == {}
    assert config['seeds'] == [9770000, 200]
    assert OPENHEX_TUNED_P1[PROD.split(':')[1]] == 'ET'   # the candidate is the P1+E+T arm
    assert {m['name']: m['candidate'] for m in config['matchups']} == {'f2-prod': PROD, 'f2-p1': P1, 'f2-t9': T9}
    assert all(m['opponents'] == [PROD] * 3 for m in config['matchups'])
    gate, = config['gates']
    assert (gate['field'], gate['candidate'], gate['control']) == ('F2', 'f2-prod', 'f2-t9')
    assert (gate['min_point'], gate['min_lcb'], gate['max_rejected'], gate['max_p95_ms']) == (.03, 0.0, 0, 2000)
    assert (gate['alternative'], gate['planning_sigma']) == (.06, .3)
    assert config['analysis'] == {'alpha': .05, 'variance_floor': .25}
    assert {(r['candidate'], r['control']) for r in config['reported']} == {('f2-p1', 'f2-t9'), ('f2-prod', 'f2-p1')}
    assert 'nothing served' in config['consequence'].lower()
    power = arena.check_power(config)
    declared = config['power']['gates']['F2']
    assert power['joint'] >= config['power']['power'] == .8
    assert power['gates']['F2'] == {'pass_probability': declared['pass_probability_at_200'],
                                    'point_threshold': declared['point_threshold_at_200']}


def test_power_refuses_fewer_seeds():
    from tools.openhex import arena
    config, _ = arena.load_config(DECL)
    need = config['power']['gates']['F2']['required_seeds_for_0.8']
    assert arena.check_power(dict(config, seeds=[9770000, need]))['joint'] >= .8
    with pytest.raises(arena.AdmissionRefused, match='underpowered'):
        arena.check_power(dict(config, seeds=[9770000, need - 1]))


def test_status_is_predeclared_or_ready():
    data = json.loads(DECL.read_text())
    assert data['status'] in ('predeclared', 'ready')   # launch flips only status


def test_a_predeclared_copy_is_refused_before_any_game(tmp_path):
    from scripts import openhex_arena as cli
    data = json.loads(DECL.read_text())
    data['status'] = 'predeclared'
    copy = tmp_path / 'decl.json'
    copy.write_text(json.dumps(data))
    assert cli.run(copy, tmp_path / 'out', 1, (0, 1), None, True) == 2
    assert not (tmp_path / 'out').exists()


@needs_model
def test_admission_seals_every_seats_nets(monkeypatch):
    from catan_ai.value_arms_serving import RELEASE_NPZ
    from tools.openhex import arena
    monkeypatch.setenv(arena.STRICT_ENV, '0')   # teardown removes what admit() sets
    monkeypatch.setenv(arena.ECONOMIC_ENV, '')
    monkeypatch.delenv(arena.ECONOMIC_ENV)
    config, _ = arena.load_config(DECL)
    record = arena.admit(dict(config, status='ready'))
    assert record['artifacts'] == {} and set(record['policies']) == {PROD, P1, T9}
    for seat in record['policies'].values():
        assert seat['value_npz_sha256'] == RELEASE_NPZ['t9']
        assert seat['model_hash'] == record['economic']['model_hash']
    for spec in (PROD, P1):
        assert record['policies'][spec]['setup_npz_sha256'] == RELEASE_NPZ['p1']
    assert 'setup_npz_sha256' not in record['policies'][T9]
    assert record['policies'][PROD]['switches'] == 'ET'


def test_admission_commands_target_this_declaration():
    import json
    text = json.dumps(json.loads(DECL.read_text())['admission'])
    assert 'openhex-prod-t9-dev' not in text
    assert 'experiments/openhex-t9-in-prod-dev.json' in text and 'runs/openhex-t9-in-prod-dev-v1' in text
