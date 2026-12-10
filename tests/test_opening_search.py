"""planner_pv2_tiles_va_t9_os (src/catan_ai/opening_search.py; experiments/opening-search-oh.json)."""
import json
import random
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from catan_ai import opening_search as o
from catan_ai.bots import HeuristicBot
from catan_ai.engine import Game
from catan_ai.observation import Observation

ROOT = Path(__file__).resolve().parents[1]


def _weights():
    pytest.importorskip('numpy')
    for arm in ('t9', 'p1'):
        if not (ROOT / 'checkpoints' / f'value_tiles_va_{arm}.npz').exists():
            pytest.skip(f'{arm} weights absent (local artifacts)')


def _setup_views(seed):
    """Every setup_settlement observation of a game whose setup is played by the heuristic bot."""
    game = Game.new(list('abcd'), seed)
    bot = HeuristicBot(random.Random(seed))
    out = []
    while game.phase.startswith('setup'):
        seat = game.current
        if game.phase == 'setup_settlement':
            out.append((Observation.from_game(game, seat), game.clone(copy_events=True)))
        game.apply(seat, bot.choose(Observation.for_policy(game, seat, bot), seat))
    return out


def _small(bot, **kw):
    bot.candidates, bot.playouts, bot.horizon_rounds, bot.workers = 3, 2, 1, 1
    bot.pair_first, bot.pair_second = 2, 2
    for k, v in kw.items():
        setattr(bot, k, v)
    return bot


def _capture(monkeypatch):
    """Replace the playouts with a recorder; the fake score is a fixed function of (plan, stream)."""
    jobs = []

    def fake(batch, workers):
        jobs.extend(batch)
        return [((hash(json.dumps(job[2], sort_keys=True)) ^ job[3]) % 997 / 997, 0, 0) for job in batch]
    monkeypatch.setattr(o, 'run_playouts', fake)
    return jobs


# ------------------------------------------------------------------ public world / hidden-info boundary
@pytest.mark.parametrize('seed', [11, 12, 13])
def test_setup_world_rebuilds_the_true_setup_state_from_public_fields(seed):
    for view, truth in _setup_views(seed):
        for events in (view.events, ()):  # simulator history, and a bridge observation without setup events
            world, ambiguous = o.setup_world(replace(view, events=events))
            assert (world.phase, world.current, world.setup_index) == (truth.phase, truth.current, truth.setup_index)
            assert world.robber_tile == truth.robber_tile and world.deck == []  # the hidden deck never enters
            for p, q in zip(world.players, truth.players):
                assert (p.settlements, p.roads) == (q.settlements, q.roads)
                assert sum(p.resources.values()) == sum(q.resources.values())
                if not ambiguous:
                    assert p.resources == q.resources
            if events:
                assert all(p.resources == q.resources for p, q in zip(world.players, truth.players))


def test_search_inputs_are_observation_fields_only():
    """The search sees only an Observation: opponents' hands are hidden there and never read."""
    view, truth = _setup_views(14)[6]
    assert all(view.players[s].resources is None for s in range(4) if s != view.seat)
    poisoned = truth.clone(copy_events=True)
    for s, p in enumerate(poisoned.players):
        if s != view.seat:
            p.development = [('victory_point', -1)]  # hidden fields of the true game, never public
    a = o.setup_world(view)[0]
    b = o.setup_world(Observation.from_game(poisoned, view.seat))[0]
    assert [p.development for p in a.players] == [[]] * 4
    assert o.stream_seed(view, view.seat) == o.stream_seed(Observation.from_game(poisoned, view.seat), view.seat)
    assert [p.resources for p in a.players] == [p.resources for p in b.players]


# ------------------------------------------------------------------ common random numbers
def test_streams_are_identical_for_every_candidate():
    view, _ = _setup_views(15)[1]
    world, _ = o.setup_world(view)
    legal = view.legal_actions(view.seat)
    for stream in (5, 6):
        a, b = o.stream_world(world, stream), o.stream_world(world, stream)
        a.apply(view.seat, legal[0])
        b.apply(view.seat, legal[1])
        assert a.deck == b.deck and a.rng.getstate() == b.rng.getstate()
        assert o.stream_names(stream, view.seat, o.P1, (o.T9, 'tactical')) == \
            o.stream_names(stream, view.seat, o.P1, (o.T9, 'tactical'))
    assert o.stream_world(world, 5).deck != o.stream_world(world, 6).deck


def test_search_jobs_share_streams_across_candidates(monkeypatch):
    _weights()
    from catan_ai.bots import make_policy
    jobs = _capture(monkeypatch)
    bot = _small(make_policy('planner_pv2_tiles_va_t9_os', 1), playouts=4)
    view, _ = _setup_views(16)[1]
    bot.choose(view, view.seat)
    plans = sorted({json.dumps(j[2]) for j in jobs})
    assert len(plans) == bot.candidates and len(jobs) == bot.candidates * bot.playouts
    for plan in plans:
        assert [j[3] for j in jobs if json.dumps(j[2]) == plan] == [jobs[0][3] + r for r in range(4)]
    assert {(j[5], j[6]) for j in jobs} == {(o.P1, (o.T9,))}
    assert bot.diagnostics['setup'][-1]['mode'] == 'single'


# ------------------------------------------------------------------ pair search
def test_back_to_back_seat_searches_pairs_on_shared_streams(monkeypatch):
    _weights()
    from catan_ai.bots import make_policy
    jobs = _capture(monkeypatch)
    bot = _small(make_policy('planner_pv2_tiles_va_t9_os', 1))
    game = Game.new(list('abcd'), 17)
    t9 = make_policy('planner_pv2_tiles_va_t9', 3)
    while game.setup_index < 3 or game.phase != 'setup_settlement':
        s = game.current
        game.apply(s, t9.choose(Observation.for_policy(game, s, t9), s))
    assert game.current == 3
    first = bot.choose(Observation.for_policy(game, 3, bot), 3)
    record = bot.diagnostics['setup'][-1]
    assert record['mode'] == 'pair' and len(record['plans']) == bot.pair_first * bot.pair_second
    plans = {json.dumps(j[2]) for j in jobs}
    assert len(plans) == bot.pair_first * bot.pair_second
    for job in jobs:
        settle, road, second = job[2]
        assert settle['type'] == second['type'] == 'build_settlement' and settle['vertex'] in road['edge']
    streams = {plan: [j[3] for j in jobs if json.dumps(j[2]) == plan] for plan in plans}
    assert len({tuple(v) for v in streams.values()}) == 1  # every pair meets the same streams
    game.apply(3, first)
    game.apply(3, bot.choose(Observation.for_policy(game, 3, bot), 3))  # served road
    n = len(jobs)
    second = bot.choose(Observation.for_policy(game, 3, bot), 3)
    assert len(jobs) == n and second['vertex'] == record['chosen_pair'][1]  # the searched pair, no new search
    assert bot.diagnostics['setup'][-1]['mode'] == 'pair_second'
    assert [r['setup_index'] for r in bot.diagnostics['setup_roads']] == [3]


# ------------------------------------------------------------------ rollout own-seat placement is P1's
def test_rollout_own_seat_places_its_later_settlement_by_p1():
    _weights()
    from catan_ai.bots import make_policy
    from catan_ai.value_arms_serving import PlacementValuePlanner
    own = o.rollout_policy(o.P1, 1)
    assert isinstance(own.inner, PlacementValuePlanner)
    served = make_policy('planner_pv2_tiles_va_t9_os', 1)
    differs = 0
    for seed in (11, 12, 13):
        for view, _ in _setup_views(seed)[4:]:
            p1_top = served.p1_ranking(view, view.seat)[0]
            assert own.choose(view, view.seat) == p1_top
            differs += p1_top != served.economic_ranking(view, view.seat)[0]
    assert differs  # the check separates P1 from the economic rule
    assert o.stream_names(9, 2, o.P1, (o.T9,))[2] == o.P1


def test_economic_ranking_top_is_the_served_choice():
    _weights()
    from catan_ai.bots import make_policy
    bot = make_policy('planner_pv2_tiles_va_t9_os', 1)
    t9 = make_policy('planner_pv2_tiles_va_t9', 1)
    for view, _ in _setup_views(18):
        assert bot.economic_ranking(view, view.seat)[0] == t9.choose(view, view.seat)


# ------------------------------------------------------------------ OpenHex trade model
class _Offerer(HeuristicBot):
    """Offers a trade whenever it may and accepts every offer."""

    def choose(self, game, seat):
        legal = game.legal_actions(seat)
        accept = next((a for a in legal if a['type'] == 'accept_trade'), None)
        if accept is not None:
            return accept
        action = super().choose(game, seat)
        if action['type'] == 'end_turn' and game.phase == 'actions':
            return {'type': 'offer_trade', 'recipient': (seat + 1) % 4, 'give': {}, 'receive': {}}
        return action


def test_rollout_flag_blocks_domestic_trades_and_keeps_bank_trades():
    game = Game.new(list('abcd'), 19)
    bots = [o.NoDomesticTrade(_Offerer(random.Random(s))) for s in range(4)]
    kinds = []
    while game.winner is None and game.turn < 200:
        s = game.current
        action = bots[s].choose(Observation.for_policy(game, s, bots[s]), s)
        kinds.append(action['type'])
        game.apply(s, action)
    assert not {'offer_trade', 'accept_trade', 'reject_trade'} & set(kinds)
    assert sum(b.blocked for b in bots) > 0 and 'bank_trade' in kinds
    assert bots[0].domestic_trades is False


def test_rollout_flag_rejects_offers_and_leaves_the_served_policy_unchanged():
    _weights()
    from catan_ai.bots import make_policy
    served = make_policy('planner_pv2_tiles_va_t9', 1)
    wrapped = o.rollout_policy('planner_pv2_tiles_va_t9', 1)
    assert served.offers is True and wrapped.inner.offers is False
    assert make_policy('planner_pv2_tiles_va_t9_os', 1).offers is True
    assert make_policy('planner_pv2_tiles_va_t9', 2).offers is True
    # a trade_response is always rejected, even for an offer the served bot would take
    game = Game.new(list('abcd'), 21)
    rng_bot = HeuristicBot(random.Random(1))
    while game.phase != 'actions':
        s = game.current
        game.apply(s, rng_bot.choose(Observation.for_policy(game, s, rng_bot), s))
    owner = game.current
    me = (owner + 1) % 4
    for p in game.players:
        for r in p.resources:
            p.resources[r] = 3
    accepted = 0
    for give in ('brick', 'lumber', 'wool', 'grain', 'ore'):
        for receive in ('brick', 'lumber', 'wool', 'grain', 'ore'):
            if give == receive:
                continue
            offered = game.clone(copy_events=True)
            offered.apply(owner, {'type': 'offer_trade', 'recipient': me, 'give': {give: 3}, 'receive': {receive: 1}})
            view = Observation.for_policy(offered, me, wrapped)
            accepted += served.choose(view, me)['type'] == 'accept_trade'
            assert wrapped.choose(view, me)['type'] == 'reject_trade'
    assert accepted  # some of these offers the served bot takes; the rollout policy takes none


def test_playout_has_no_domestic_trades():
    _weights()
    view, _ = _setup_views(22)[0]
    world, _ = o.setup_world(view)
    action = view.legal_actions(view.seat)[0]
    score, domestic, _ = o.playout((world, view.seat, [action], 7, 4, o.P1, (o.T9, 'tactical')))
    assert domestic == 0 and 0.0 <= score <= 1.0


# ------------------------------------------------------------------ determinism
def test_scores_do_not_depend_on_worker_count():
    _weights()
    from catan_ai.bots import make_policy
    view, _ = _setup_views(23)[2]
    scores = []
    for workers in (1, 2):
        bot = _small(make_policy('planner_pv2_tiles_va_t9_os', 1), workers=workers, candidates=2)
        scored, record = bot.placement_scores(view, view.seat)
        scores.append([(a, s) for a, s in scored])
    assert scores[0] == scores[1]


def test_non_setup_decisions_are_the_served_t9s():
    """Seat 0 = the search bot; a replay with T9 in seat 0 forced to the same setup settlements plays the
    identical game: the search leaves the served rng and offer state untouched."""
    _weights()
    from catan_ai.bots import make_policy

    def play(first):
        game = Game.new(list('abcd'), 24)
        bots = [make_policy('planner_pv2_tiles_va_t9', 24 * 17 + s + 1) for s in range(4)]
        if first is None:
            bots[0] = _small(make_policy('planner_pv2_tiles_va_t9_os', 24 * 17 + 1))
        log, setups = [], list(first or [])
        while game.winner is None and game.turn < 60:
            s = game.current
            view = Observation.for_policy(game, s, bots[s])
            if s == 0 and game.phase == 'setup_settlement' and first is not None:
                action = setups.pop(0)
            else:
                action = bots[s].choose(view, s)
            log.append((s, action))
            game.apply(s, action)
        return log

    searched = play(None)
    chosen = [a for s, a in searched if s == 0 and a['type'] == 'build_settlement'][:2]
    assert play(chosen) == searched


# ------------------------------------------------------------------ declaration
def test_declaration_matches_the_code_and_the_paired_configs():
    decl = json.loads((ROOT / 'experiments' / 'opening-search-oh.json').read_text())
    s, c = decl['search'], o.OpeningSearchPlanner
    assert (s['K'], s['R'], s['pair_K1'], s['pair_K2'], s['horizon_rounds']) == \
        (c.candidates, c.playouts, c.pair_first, c.pair_second, c.horizon_rounds)
    assert tuple(s['rollout_pool']) == c.pool and s['playouts_per_setup_decision'] == c.candidates * c.playouts
    assert c.pair_first * c.pair_second <= c.candidates  # the pair search keeps the per-decision budget
    # JSettlers withdrawn before any game (Jerry 2026-12-10); the arena screen is declared only after calibration.
    assert 'jsettlers' in decl['withdrawn'] and decl['gate'].startswith('PENDING') and 'power' not in decl
    adm = decl['admission']
    assert 'require_p1' in adm['policy'] and c.require_p1 and "'p1'" in adm['receipt'] and '45 s' in adm['latency']


def test_admitted_variant_fails_closed_without_p1(monkeypatch, tmp_path):
    """Codex HOLD @e651c6b: planner_pv2_tiles_va_t9_os ranks by P1 or refuses to start; it never silently falls back."""
    from catan_ai import opening_search as os_mod

    def missing(*args, **kwargs):
        raise OSError('no P1 weights')
    monkeypatch.setattr(os_mod, '_load_pinned', missing)
    monkeypatch.setattr(os_mod, 'CHECKPOINTS', tmp_path)
    # Isolate the P1 rule from the served base planner's own checkpoints: under a forced Cython engine without the
    # local bind, the base constructor fails first on the economic parameters (native CI on c91e5b2).
    monkeypatch.setattr(os_mod.ValueArmPlanner, '__init__', lambda self, rng=None: None)
    with pytest.raises(OSError):
        os_mod.OpeningSearchPlanner()

    class Economic(os_mod.OpeningSearchPlanner):
        require_p1 = False
    planner = Economic()
    assert planner.ranking == 't9_economic' and planner.diagnostics['identity']['p1_pin'] is None


def test_bridge_reply_carries_the_opening_record():
    """Codex HOLD @e651c6b: each setup decision's record (mode, ranking, fallback, seconds) reaches the receipt."""
    sys.path.insert(0, str(ROOT))
    from tools.openhex.client import REFERENCE, LocalTable
    from tools.openhex.decide import Bridge
    if not REFERENCE.exists():
        pytest.skip('pinned OpenHex reference checkout absent')

    class Recording:
        diagnostics = {'setup': [], 'identity': {'ranking': 'p1'}}

        def choose(self, view, seat):
            action = view.actions[0]
            if view.phase == 'setup_settlement':
                self.diagnostics['setup'].append({'mode': 'single', 'ranking': 'p1', 'seconds': 0.1,
                                                  'chosen': action.get('vertex')})
            return action
    table = LocalTable(5)
    color = table.colors[0]
    bridge = Bridge(factory=lambda seed: Recording(), seed=1)
    reply = bridge.decide(table.view(color)['state'], color, table.static_board()['board'], game_id='g')
    assert reply['opening']['mode'] == 'single' and reply['opening']['identity'] == {'ranking': 'p1'}
