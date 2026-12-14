"""Opt-in two-turn lookahead over Release 14 (src/catan_ai/multiturn_planner.py), its arena seat and its predeclared
DEV screen (experiments/multiturn-v1-dev.json).

Pure tests (chance outcomes, production, registry, declaration) need nothing local. Game tests need NumPy, torch and
the local Release 13 weights (``checkpoints/u158.npz``, the P1 and t12s exports; never committed). Seat tests also
need the local OpenHex reference; run them under ``scripts/cython_run.py`` like the other seat tests:

    uv run --group native --with numpy --with torch==2.15.0 python scripts/cython_run.py -- uv run --group native \\
        --with numpy --with torch==2.15.0 --with pytest pytest -q tests/test_multiturn_planner.py
"""
import functools
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from catan_ai import multiturn_planner as mt  # noqa: E402
from catan_ai.engine import RESOURCES, Game, Resource  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402

DECL = ROOT / 'experiments' / 'multiturn-v1-dev.json'
R14 = 'planner_hybrid_158k_d12'
MT_SEAT = 'plugin:tools.openhex.decide_counted:make_mt_seat:checkpoints/u158'
R14_SEAT = 'plugin:tools.openhex.decide_counted:make_r14_seat:checkpoints/u158'
GREEDY = 'plugin:tools.openhex.catanrl:make:openhex-v2-tight-batch'


def _release_ready():
    try:
        import numpy  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return False
    ck = ROOT / 'checkpoints'
    return all((ck / f).exists() for f in ('u158.npz', 'value_tiles_va_p1.npz', 'value_tiles_va_t12s.npz'))


needs_release = pytest.mark.skipif(not _release_ready(), reason='needs numpy, torch and the local Release 13 weights')


def play(policies, seed, max_decisions=3000, on_decision=None):
    game = Game.new([f'p{s}' for s in range(4)], seed)
    trace = []
    while game.winner is None and len(trace) < max_decisions:
        seat = game.current
        view = Observation.for_policy(game, seat, policies[seat])
        action = policies[seat].choose(view, seat)
        if on_decision is not None:
            on_decision(game, seat, view, action)
        trace.append((seat, view.phase, json.dumps(action, sort_keys=True)))
        game.apply(seat, action)
    return game, trace


def _played(seed=5):
    """A post-setup position (setup by the engine's own legal moves, deterministic)."""
    game = Game.new([f'p{s}' for s in range(4)], seed)
    rng = random.Random(seed)
    while game.phase.startswith('setup'):
        game.apply(game.current, rng.choice(game.legal_actions(game.current)))
    return game


# ------------------------------------------------------------------------------------------------ pure
def test_registry_and_never_served():
    from catan_ai import api, hybrid_serving
    from catan_ai.bots import MULTITURN
    from tools.openhex import decide_counted as dc
    assert MULTITURN == tuple(mt.NAMES) == (dc.MT_POLICY,)
    assert dc.MT_POLICY not in hybrid_serving.RELEASES and dc.MT_POLICY not in api.CHECKPOINT_POLICIES
    assert dc.seat_policy('make_mt_seat', dc.R14_STEM) == dc.MT_POLICY
    assert dc.seat_policy('make_mt_seat', 'checkpoints/value_tiles_va_t9') is None
    with pytest.raises(ValueError):
        dc.make_mt_seat(client=None, color='red', seed=0, arg='checkpoints/value_tiles_va_t9')


def test_declared_budget():
    assert (mt.TOP_PLANS, mt.SAMPLES, mt.NEXT_PLANS, mt.NEXT_ROADS, mt.MARGIN) == (4, 24, 12, 2, 0.05)


def test_chance_outcomes_are_shared_seeded_by_the_public_key_and_leave_rng_alone():
    game = _played()
    view = Observation.from_game(game, game.current)
    prior = (('knight', 14), ('victory_point', 5), ('road_building', 2), ('year_of_plenty', 2), ('monopoly', 2))
    state = random.getstate()
    a = mt.chance_outcomes(view, game.current, prior)
    b = mt.chance_outcomes(view, game.current, prior)
    assert random.getstate() == state
    assert a == b and len(a) == mt.SAMPLES
    assert all(len(rolls) == 4 and all(2 <= r <= 12 for r in rolls) for rolls, _ in a)
    assert {card for _, card in a} <= {c for c, _ in prior}
    assert mt.chance_outcomes(view, (game.current + 1) % 4, prior) != a


def test_production_follows_the_engine_roll():
    """``produce`` gives every seat exactly what the engine's own roll gives on the same number."""
    for seed in range(20):
        game = _played(seed)
        game.phase = 'roll'
        before = [dict(p.resources) for p in game.players]
        engine = game.clone()
        engine.rng = random.Random(seed)
        engine.apply_trusted(engine.current, {'type': 'roll'})
        if engine.rolled == 7:
            continue
        ours = game.clone()
        mt.produce(ours, engine.rolled)
        for s in range(4):
            assert ours.players[s].resources == engine.players[s].resources, (seed, s, before[s])


def test_seven_halves_hands_over_seven_most_plentiful_first():
    game = _played()
    p = game.players[0]
    p.resources = {r: 0 for r in RESOURCES} | {Resource.ORE: 6, Resource.GRAIN: 3}
    game.players[1].resources = {r: 0 for r in RESOURCES} | {Resource.WOOL: 7}
    mt.produce(game, 7)
    assert sum(p.resources.values()) == 5 and p.resources[Resource.ORE] <= 3 and p.resources[Resource.GRAIN] >= 2
    assert game.players[1].resources[Resource.WOOL] == 7   # seven cards: no discard


def test_next_turn_world_is_our_actions_phase_and_leaves_the_afterstate_untouched():
    game = _played()
    seat = game.current
    snapshot = [dict(p.resources) for p in game.players]
    w = mt.next_turn_world(game, seat, (2, 3, 4, 5), 'knight')
    assert (w.current, w.phase, w.turn) == (seat, 'actions', game.turn + 4)
    assert w.players[seat].development[-1] == ('knight', game.turn)
    assert [dict(p.resources) for p in game.players] == snapshot
    assert len(game.players[seat].development) + 1 == len(w.players[seat].development)


# ------------------------------------------------------------------------------------------------ games
@needs_release
@pytest.mark.parametrize('seed', [16719990, 16719991])
def test_lookahead_off_is_release14_move_for_move(seed):
    from catan_ai.bots import make_policy
    off = [mt.make(random.Random(seed * 17 + s), lookahead=False) for s in range(4)]
    r14 = [make_policy(R14, seed * 17 + s) for s in range(4)]
    _, got = play(off, seed)
    _, want = play(r14, seed)
    assert got == want
    assert all(b.lookahead_stats['decisions'] == 0 for b in off)


@needs_release
def test_lookahead_on_is_legal_deterministic_and_acts():
    from catan_ai.bots import make_policy
    seed = 16719992

    def lineup():
        return [make_policy('planner_hybrid_158k_d12_l2', seed * 17)] + \
            [make_policy(R14, seed * 17 + s) for s in (1, 2, 3)]

    def legal(game, seat, view, action):
        if seat == 0 and action['type'] != 'offer_trade':
            assert action in view.legal_actions(seat), action

    first = lineup()
    first[0].lookahead_probe = probe = []
    game, trace = play(first, seed, on_decision=legal)
    _, again = play(lineup(), seed)
    assert trace == again
    stats = first[0].lookahead_stats
    assert game.winner is not None and stats['decisions'] > 0
    assert stats['worlds'] <= stats['decisions'] * mt.TOP_PLANS * mt.SAMPLES
    for row in probe:
        assert 2 <= len(row['plans']) <= mt.TOP_PLANS
        keys = [json.dumps(p['seq'], sort_keys=True) for p in row['plans']]
        assert json.dumps(row['pick'], sort_keys=True) in keys and json.dumps([]) in keys
        assert not any(a['type'] in mt.EXCLUDED for p in row['plans'] for a in p['seq'])
    assert stats['changed'] == sum(r['pick'] != r['release'] for r in probe)


@needs_release
def test_lookahead_reads_public_information_and_our_hand_only():
    """Every world the lookahead scores is built from the card-counted world of the chooser's view: changing a
    hidden opponent hand or the deck order never changes the lookahead's records."""
    from catan_ai.bots import make_policy
    seed = 16719993
    game, _ = play([make_policy(R14, seed * 17 + s) for s in range(4)], seed, max_decisions=120)
    seat = game.current
    records = []
    for variant in range(2):
        g = game.clone(copy_events=True)
        other = (seat + 1) % 4
        if variant:
            total = sum(g.players[other].resources.values())
            g.players[other].resources = {r: 0 for r in RESOURCES} | {Resource.ORE: total}
            g.deck = list(reversed(g.deck))
        bot = make_policy('planner_hybrid_158k_d12_l2', 7)
        bot.lookahead_probe = probe = []
        if g.phase == 'actions':
            bot.choose(Observation.for_policy(g, seat, bot), seat)
        records.append(probe)
    assert records[0] == records[1]


# ------------------------------------------------------------------------------------------------ seat
def _openhex():
    from tools.openhex.client import REFERENCE
    if not (REFERENCE / 'openhex/engine.py').exists():
        pytest.skip('needs local OpenHex')
    if not _release_ready():
        pytest.skip('needs numpy, torch and the local Release 13 weights')


def _arena(monkeypatch, spec, games=((172, 0), (306, 2))):
    from tools.openhex import arena
    from tools.openhex.client import LocalTable
    log = []
    submit = LocalTable.submit

    def recording(self, color, action):
        log.append((color, action))
        return submit(self, color, action)
    with monkeypatch.context() as m:
        m.setattr(LocalTable, 'submit', recording)
        rows = [arena.play_game(seed, rotation, [spec, *['native:random'] * 3], max_actions=1500)[0]
                for seed, rotation in games]
    for row in rows:
        assert row['healthy'] and row['crash'] is None, row
    return log, [(r['vp'], r['turns'], r['actions'], r['winner_position']) for r in rows], rows


def test_admission_resolves_the_multiturn_seat(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts'))
    import openhex_arena
    config = {'matchups': [{'candidate': MT_SEAT, 'opponents': [R14_SEAT, GREEDY, R14_SEAT]}]}
    assert openhex_arena._ours_policies(config) == ['planner_hybrid_158k_d12', 'planner_hybrid_158k_d12_l2']


def test_seat_counting_off_equals_the_ours_seat(monkeypatch):
    _openhex()
    from tools.openhex import decide_counted as dc
    want, want_rows, _ = _arena(monkeypatch, f'ours:{dc.MT_POLICY}')
    monkeypatch.setattr(dc, 'policy_seat', functools.partial(dc.policy_seat, counting=False))
    got, got_rows, _ = _arena(monkeypatch, MT_SEAT)
    assert got_rows == want_rows and got == want


def test_seat_with_lookahead_off_equals_the_release14_seat(monkeypatch):
    _openhex()
    from tools.openhex import decide_counted as dc
    want, want_rows, _ = _arena(monkeypatch, R14_SEAT)
    monkeypatch.setattr(dc, 'MT_POLICY', 'planner_hybrid_158k_d12')
    got, got_rows, _ = _arena(monkeypatch, MT_SEAT)
    assert got_rows == want_rows and got == want


def test_seat_counts_strictly(monkeypatch):
    _openhex()
    _, _, rows = _arena(monkeypatch, MT_SEAT, games=((172, 0),))
    for row in rows:
        counted = row['diagnostics'][row['candidate_position']]
        assert counted and all('events' in d['card_counting'] for d in counted)
        assert row['reply_fallbacks'][row['candidate_position']] == 0


# ------------------------------------------------------------------------------------------------ declaration
def test_declaration_fields_gate_and_power():
    from tools.openhex.arena import check_power
    cfg = json.loads(DECL.read_bytes())
    assert cfg['kind'] == 'openhex-arena' and cfg['role'] == 'dev' and cfg['status'] in ('predeclared', 'ready')
    seats = {m['name']: (m['candidate'], m['opponents']) for m in cfg['matchups']}
    assert seats == {'crl-arm': (MT_SEAT, [GREEDY] * 3), 'crl-ctl': (R14_SEAT, [GREEDY] * 3),
                     'prod-arm': (MT_SEAT, [R14_SEAT] * 3), 'prod-ctl': (R14_SEAT, [R14_SEAT] * 3)}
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
    assert (cfg['tiles_dtype'], cfg['tiles_accel']) == ('float32', True)
    assert cfg['tiles_qualification']['games'] >= 1
    for key in ('launch', 'admit_only'):
        assert 'CATAN_TILES_ACCEL=1' in cfg['admission'][key] and 'scripts/cython_run.py' in cfg['admission'][key]


def test_declaration_seed_block_is_free_in_this_tree():
    cfg = json.loads(DECL.read_bytes())
    lo, n = cfg['seeds']
    hi = cfg['tiles_qualification']['seed'] + cfg['tiles_qualification']['games'] - 1
    assert hi >= lo + 4 * n - 1   # the arena block x 4 rotations, then the qualification seeds
    run = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'check_seed_blocks.py'), str(lo), str(hi),
                          '--tree', str(ROOT), '--self', DECL.name], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    assert not (16500000 <= lo <= 16540000 or 16500000 <= hi <= 16540000)
