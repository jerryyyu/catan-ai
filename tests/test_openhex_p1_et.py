"""The OpenHex switches composed onto the served P1 (``planner_pv2_tiles_va_p1_oh*``, experiments/openhex-p1-et-dev.json):
pure composition (switches off = P1 action for action; P1's setup settlements kept with E and T on), the same
constants as on T9, the predeclared DEV and its admission sealing the P1 placement net.

Game tests need NumPy and the local T9 and P1 weights (``checkpoints/value_tiles_va_{t9,p1}.npz``, never committed)."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from catan_ai.value_arms_serving import RELEASE_NPZ

try:
    import numpy  # noqa: F401
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False
HAVE_WEIGHTS = all((ROOT / 'checkpoints' / f'value_tiles_va_{a}.npz').exists() for a in ('t9', 'p1'))
needs_model = pytest.mark.skipif(not (HAVE_NUMPY and HAVE_WEIGHTS), reason='needs numpy and the local T9 + P1 weights')
P1 = 'planner_pv2_tiles_va_p1'
DEV = ROOT / 'experiments' / 'openhex-p1-et-dev.json'


def p1(seed):
    from catan_ai.bots import make_policy
    return make_policy(P1, seed)


# ------------------------------------------------------------------------------------------------ pure


def test_declaration_is_predeclared_powered_and_has_no_a_arm():
    from tools.openhex import arena
    config, _ = arena.load_config(DEV)
    assert config['role'] == arena.DEV_ROLE and config['status'] in ('predeclared', 'ready')  # launch flips only status
    assert config['seeds'] == [9720000, 240] and config['artifacts'] == {}
    gate, = config['gates']
    assert (gate['candidate'], gate['control']) == ('f1-p1-et', 'f1-p1')
    assert (gate['min_point'], gate['min_lcb'], gate['max_rejected'], gate['max_p95_ms']) == (.03, 0.0, 0, 2000)
    assert (gate['alternative'], gate['planning_sigma']) == (.05, .3)
    assert all(m['opponents'] == [f'ours:{P1}'] * 3 for m in config['matchups'])
    assert {m['candidate'] for m in config['matchups']} == {
        'ours:planner_pv2_tiles_va_p1_oh_et', 'ours:planner_pv2_tiles_va_p1_oh_e', 'ours:planner_pv2_tiles_va_p1_oh_t',
        f'ours:{P1}'}
    power = arena.check_power(config)
    assert power['joint'] >= config['power']['power'] == .8
    assert power['gates']['F1']['pass_probability'] == config['power']['gates']['F1']['pass_probability_at_240']
    smaller = dict(config, seeds=[9720000, config['power']['gates']['F1']['required_seeds_for_0.8'] - 1])
    with pytest.raises(arena.AdmissionRefused, match='underpowered'):
        arena.check_power(smaller)


def test_a_predeclared_copy_is_refused_before_any_game(tmp_path):
    from scripts import openhex_arena as cli
    data = json.loads(DEV.read_text())
    data['status'] = 'predeclared'
    copy = tmp_path / 'dev.json'
    copy.write_text(json.dumps(data))
    assert cli.run(copy, tmp_path / 'out', 1, (0, 1), None, True) == 2
    assert not (tmp_path / 'out').exists()


# ------------------------------------------------------------------------------------------------ games


@needs_model
def test_arena_admission_seals_each_p1_seats_placement_net(monkeypatch):
    from tools.openhex import arena
    monkeypatch.setenv(arena.STRICT_ENV, '0')   # teardown removes what admit() sets
    monkeypatch.setenv(arena.ECONOMIC_ENV, '')
    monkeypatch.delenv(arena.ECONOMIC_ENV)
    config, _ = arena.load_config(DEV)
    record = arena.admit(dict(config, status='ready'))
    assert record['artifacts'] == {}
    for spec in ('ours:planner_pv2_tiles_va_p1_oh_et', f'ours:{P1}'):
        seat = record['policies'][spec]
        assert seat['value_npz_sha256'] == RELEASE_NPZ['t9'] and seat['setup_npz_sha256'] == RELEASE_NPZ['p1']
        assert seat['model_hash'] == record['economic']['model_hash']
    assert record['policies']['ours:planner_pv2_tiles_va_p1_oh_et']['switches'] == 'ET'
