"""The OpenHex switches composed onto the served P1 (``planner_pv2_tiles_va_p1_oh*``, experiments/openhex-p1-et-dev.json):
pure composition (switches off = P1 action for action; P1's setup settlements kept with E and T on), the same
constants as on T9, the predeclared DEV and its admission sealing the P1 placement net.

Game tests need NumPy and the local T9 and P1 weights (``checkpoints/value_tiles_va_{t9,p1}.npz``, never committed)."""
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from catan_ai import openhex_tuned as ot  # noqa: E402
from catan_ai.engine import Game  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from catan_ai.value_arms_serving import RELEASE_NPZ, PlacementValuePlanner  # noqa: E402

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


def variant(switches, seed):
    return ot.make(switches, random.Random(seed), base='p1')


def play(policies, seed, max_decisions=6000, twin=None):
    """Seeded game; returns (game, [(seat, phase, action)]). ``twin`` gets (phase, seat 0's action, twin's action)."""
    game = Game.new([f'p{s}' for s in range(4)], seed)
    trace = []
    while game.winner is None and len(trace) < max_decisions:
        seat = game.current
        view = Observation.for_policy(game, seat, policies[seat])
        action = policies[seat].choose(view, seat)
        if twin is not None and seat == 0:
            twin[1].append((view.phase, action, twin[0].choose(view, seat)))
        trace.append((seat, view.phase, json.dumps(action, sort_keys=True)))
        game.apply(seat, action)
    return game, trace


# ------------------------------------------------------------------------------------------------ pure
def test_registry_names_switches_and_base():
    from catan_ai.bots import OPENHEX_TUNED, OPENHEX_TUNED_P1
    assert OPENHEX_TUNED_P1 == {'planner_pv2_tiles_va_p1_oh_et': 'ET', 'planner_pv2_tiles_va_p1_oh_e': 'E',
                                'planner_pv2_tiles_va_p1_oh_t': 'T'}
    assert not set(OPENHEX_TUNED) & set(OPENHEX_TUNED_P1)
    assert ot.BASES == {'t9': ot.OpenHexTunedPlanner, 'p1': ot.OpenHexTunedP1Planner,
                        'p1_t12s': ot.OpenHexTunedP1T12sPlanner}   # the served P1+E+T+t12s (release row 12)
    with pytest.raises(ValueError, match='unknown base'):
        ot.make('ET', base='t8')


def test_p1_composition_is_pure_and_shares_the_t9_constants():
    mro = ot.OpenHexTunedP1Planner.__mro__
    assert mro[1:3] == (ot.OpenHexTunedPlanner, PlacementValuePlanner)
    assert ot.OpenHexTunedP1Planner.ARM == 't9'   # actions-phase value net stays T9, as in served P1
    for name in ('choose', '_pick', '_end_of_turn_offer', 'admission_identity', 'ranked_offers', '_expansion'):
        assert name not in vars(ot.OpenHexTunedP1Planner)
    # E and T act only through these; the setup chooser comes from PlacementValuePlanner
    assert ot.OpenHexTunedP1Planner.choose.__qualname__ == 'OpenHexTunedPlanner.choose'
    assert 'choose' in vars(PlacementValuePlanner)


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
@pytest.mark.parametrize('seed', [31, 32])
def test_all_switches_off_is_p1_action_for_action(seed):
    a = [p1(seed * 17 + s + 1) for s in range(4)]
    b = [variant('', seed * 17 + 1)] + [p1(seed * 17 + s + 1) for s in range(1, 4)]
    g1, t1 = play(a, seed)
    g2, t2 = play(b, seed)
    assert t1 == t2 and g1.winner == g2.winner
    assert b[0].stats == {k: 0 for k in b[0].stats} and b[0].clone_status == 'off'


@needs_model
@pytest.mark.parametrize('seed', [41, 42])
def test_e_and_t_keep_p1_setup_placements_and_act_only_in_actions(seed):
    pairs = (p1(seed * 17 + 1), [])
    pol = [variant('ET', seed * 17 + 1)] + [p1(seed * 17 + s + 1) for s in range(1, 4)]
    play(pol, seed, twin=pairs)
    setup = [(m, t) for phase, m, t in pairs[1] if phase.startswith('setup')]
    assert len(setup) == 4 and all(m == t for m, t in setup)
    changed = [(phase, m, t) for phase, m, t in pairs[1] if m != t]
    assert changed and all(phase == 'actions' for phase, _, _ in changed)


@needs_model
def test_p1_variant_loads_both_released_nets_and_names_its_switches():
    v = variant('ET', 1)
    assert v.net.meta['npz_sha256'] == RELEASE_NPZ['t9'] and v.setup_net.meta['npz_sha256'] == RELEASE_NPZ['p1']
    ident = v.admission_identity()
    assert ident['switches'] == 'ET' and ident['clone_status'] == 'off' and 'clone_npz_sha256' not in ident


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
