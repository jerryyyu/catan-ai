"""Opt-in Release 13 variant without proactive player-trade offers (src/catan_ai/no_offer.py) and its predeclared
screen (experiments/no-offer-dev.json): registry, production unchanged, no offers over fixture games, responses
still produced, and the declaration.

Game tests need NumPy and the local P1 and t12s weights (``checkpoints/value_tiles_va_{p1,t12s}.npz``, never
committed); they compose the mixin onto the T12s planner with E and T on (Release 13's base without the hybrid
policy prior). The Release 13 tests also need torch and ``checkpoints/u158.npz``."""
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from catan_ai import no_offer as no  # noqa: E402
from catan_ai.engine import Game  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402

try:
    import numpy  # noqa: F401
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False
try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False
HAVE_WEIGHTS = all((ROOT / 'checkpoints' / f'value_tiles_va_{a}.npz').exists() for a in ('p1', 't12s'))
needs_model = pytest.mark.skipif(not (HAVE_NUMPY and HAVE_WEIGHTS), reason='needs numpy and the local P1 + t12s weights')
needs_r13 = pytest.mark.skipif(not (HAVE_NUMPY and HAVE_TORCH and HAVE_WEIGHTS and (ROOT / 'checkpoints' / 'u158.npz').exists()),
                               reason='needs numpy, torch and the local Release 13 + P1 + t12s weights')
DECL = ROOT / 'experiments' / 'no-offer-dev.json'
R13 = 'planner_hybrid_158k'
VARIANT = 'planner_hybrid_158k_no_offer'
GREEDY = 'plugin:tools.openhex.catanrl:make:openhex-v2-tight-batch'


def t12s_et():
    from catan_ai.openhex_tuned import OpenHexTunedP1T12sPlanner
    return type('T12sET', (OpenHexTunedP1T12sPlanner,), {'E': True, 'T': True})


def play(policies, seed, max_decisions=3000):
    """Seeded native game; [(seat, phase, action)] per decision."""
    game = Game.new([f'p{s}' for s in range(4)], seed)
    trace = []
    while game.winner is None and len(trace) < max_decisions:
        seat = game.current
        view = Observation.for_policy(game, seat, policies[seat])
        action = policies[seat].choose(view, seat)
        trace.append((seat, view, action))
        game.apply(seat, action)
    return game, trace


def check_variant_game(variant, production, reference, seed):
    """Variant at seat 0 among production seats: it never offers, answers offers as a fresh production bot does."""
    game, trace = play([variant, *production], seed)
    mine = [(view, a) for seat, view, a in trace if seat == 0]
    assert not [a for _, a in mine if a['type'] == 'offer_trade']
    responses = [(view, a) for view, a in mine if view.phase == 'trade_response']
    assert responses, 'fixture must contain offers made to the variant'
    assert all(a['type'] in ('accept_trade', 'reject_trade') for _, a in responses)
    assert [reference.choose(view, 0) for view, _ in responses] == [a for _, a in responses]
    assert any(seat != 0 and a['type'] == 'offer_trade' for seat, _, a in trace), 'production seats still offer'
    assert variant.no_offer_stats['end_of_turn_steps'] > 0
    return game


# ------------------------------------------------------------------------------------------------ pure
def test_registry_names_and_never_served():
    from catan_ai import api, hybrid_serving
    from catan_ai.bots import NO_OFFER
    assert set(NO_OFFER) == set(no.NAMES) == {VARIANT}
    for name in NO_OFFER:
        assert name not in hybrid_serving.RELEASES and name not in api.CHECKPOINT_POLICIES
    assert hybrid_serving.PRIMARY == R13


def test_mixin_makes_the_offer_step_the_identity_and_refuses_a_stray_offer():
    offer = {'type': 'offer_trade', 'recipient': 1, 'give': {'brick': 1}, 'receive': {'ore': 1}}

    class Base:
        def __init__(self, rng=None):
            self.rng = rng
            self.reply = {'type': 'end_turn'}

        def admission_identity(self):
            return {'switches': 'ET'}

        def _end_of_turn_offer(self, view, seat, action):
            return offer if action == {'type': 'end_turn'} else action

        def choose(self, view, seat):
            return self._end_of_turn_offer(view, seat, self.reply)

    assert Base().choose(None, 0) == offer
    bot = no.compose(Base)()
    assert bot.choose(None, 0) == {'type': 'end_turn'}
    assert bot._end_of_turn_offer(None, 0, {'type': 'build_road', 'edge': [1, 2]}) == {'type': 'build_road', 'edge': [1, 2]}
    assert bot.admission_identity() == {'switches': 'ET', 'proactive_offers': no.IDENTITY}
    bot.reply = offer   # an offer from any other path is refused, never emitted
    with pytest.raises(ValueError):
        bot.choose(None, 0)


def test_production_classes_carry_no_mixin():
    """Production names never build the mixin; the hybrid pins (hybrid_serving.DEPENDENCIES) still verify."""
    from catan_ai import hybrid_serving
    from catan_ai.openhex_tuned import OpenHexTunedPlanner
    hybrid_serving._verify_dependencies()
    assert not issubclass(OpenHexTunedPlanner, no.NoOfferMixin)
    assert '_end_of_turn_offer' in OpenHexTunedPlanner.__dict__


# ------------------------------------------------------------------------------------------------ games
@needs_model
@pytest.mark.parametrize('seed', [7, 11])
def test_t12s_variant_never_offers_and_still_answers(seed):
    base = t12s_et()
    variant = no.compose(base)(random.Random(seed))
    production = [base(random.Random(seed + s)) for s in (1, 2, 3)]
    check_variant_game(variant, production, base(random.Random(99)), seed)


@needs_model
def test_t12s_production_trace_unchanged_by_the_module():
    """Importing and building the variant leaves a production game identical, decision for decision."""
    base = t12s_et()
    _, first = play([base(random.Random(s)) for s in range(4)], 5)
    no.compose(base)(random.Random(0))
    _, second = play([base(random.Random(s)) for s in range(4)], 5)
    assert [(s, a) for s, _, a in first] == [(s, a) for s, _, a in second]


@needs_r13
@pytest.mark.parametrize('seed', [7, 11])
def test_release13_variant_never_offers_and_still_answers(seed):
    from catan_ai.bots import make_policy
    from scripts.joint_rank import ServingPlanner
    variant = make_policy(VARIANT, seed)
    production = [make_policy(R13, seed + s) for s in (1, 2, 3)]
    assert isinstance(variant, ServingPlanner) and isinstance(variant, no.NoOfferMixin)
    assert type(production[0]) is ServingPlanner
    assert variant.joint_sha256 == production[0].joint_sha256
    check_variant_game(variant, production, make_policy(R13, 99), seed)


# ------------------------------------------------------------------------------------------------ declaration
def test_declaration_fields_gate_and_power():
    from tools.openhex.arena import check_power
    cfg = json.loads(DECL.read_bytes())
    assert cfg['kind'] == 'openhex-arena' and cfg['role'] == 'dev' and cfg['status'] in ('predeclared', 'ready')
    seats = {m['name']: (m['candidate'], m['opponents']) for m in cfg['matchups']}
    assert seats == {'crl-arm': (f'ours:{VARIANT}', [GREEDY] * 3), 'crl-ctl': (f'ours:{R13}', [GREEDY] * 3),
                     'prod-arm': (f'ours:{VARIANT}', [f'ours:{R13}'] * 3), 'prod-ctl': (f'ours:{R13}', [f'ours:{R13}'] * 3)}
    assert cfg['multiplicity'] == 1 and cfg['analysis']['alpha'] == 0.05
    assert [(g['field'], g['candidate'], g['control']) for g in cfg['gates']] == [('F-crl', 'crl-arm', 'crl-ctl')]
    assert cfg['reported'] == [{'field': 'F-prod', 'candidate': 'prod-arm', 'control': 'prod-ctl'}]
    gate = cfg['gates'][0]
    assert (gate['min_point'], gate['min_lcb'], gate['max_p95_ms'], gate['max_rejected']) == (0.015, 0.0, 2000, 0)
    assert gate['alternative'] == cfg['power']['alternative_effect'] > gate['min_point']
    assert gate['planning_sigma'] == cfg['power']['planning_sigma']
    power = check_power(cfg)   # refuses an underpowered design
    assert power['joint'] >= cfg['power']['power'] >= 0.8
    assert power['joint'] == cfg['power']['joint_pass_probability_at_alternative']
    assert 'native' in cfg['transfer_check']
    assert (cfg['tiles_dtype'], cfg['tiles_accel']) == ('float32', True)   # #323 default for new runs
    assert cfg['tiles_qualification']['games'] >= 1
    for key in ('launch', 'admit_only'):
        assert 'CATAN_TILES_ACCEL=1' in cfg['admission'][key] and 'scripts/cython_run.py' in cfg['admission'][key]


def test_declaration_seed_block_is_free_in_this_tree():
    lo, n = json.loads(DECL.read_bytes())['seeds']
    run = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'check_seed_blocks.py'), str(lo), str(lo + n - 1),
                          '--tree', str(ROOT), '--self', DECL.name], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
