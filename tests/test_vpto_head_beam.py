"""The head-beam seats (scripts/vpto_head_beam.py): beam arithmetic, wiring, flags-off identity, the u158-free build,
served-vs-offline head scores, legality, hidden information and float32/float64 admission."""
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'tests', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts import vpto_head_beam as hb  # noqa: E402

STEM = hb.R20_STEM


# ------------------------------------------------------------------------------------------------ pure
def test_node_scores_log_softmax_win_and_unscorable():
    out = hb.node_scores([1.0, None, 3.0, math.inf, -math.inf], 2.0)
    norm = math.log(math.exp(2.0) + math.exp(6.0))
    assert out[0] == pytest.approx(2.0 - norm) and out[2] == pytest.approx(6.0 - norm)
    assert out[1] == hb.UNSCORABLE and out[4] == hb.UNSCORABLE and out[3] == hb.WIN
    assert max(out[0], out[2]) < hb.WIN
    assert hb.node_scores([None, None], 1.0) == [hb.UNSCORABLE, hb.UNSCORABLE]


def test_plan_score_weighted_mean_and_wins():
    s = [1.0, 2.0, 4.0]
    assert hb.plan_score([(1.0, False, 0)], s) == 1.0
    assert hb.plan_score([(0.25, False, 1), (0.5, False, 2), (0.25, True, None)], s) == pytest.approx(10 / 3)
    assert hb.plan_score(None, s) == math.inf
    assert hb.plan_score([(1.0, True, None)], s) == math.inf


def test_path_of_reads_only_the_beam_events():
    from types import SimpleNamespace
    a, b = {'type': 'build_road', 'edge': 3}, {'type': 'build_settlement', 'vertex': 7}
    obs = SimpleNamespace(events=({'x': 1}, {'x': 2}, {'seat': 2, 'action': a}, {'seat': 2, 'action': b}))
    assert hb.HeadBeamMixin._path_of(obs, 2, 2) == [a, b]
    with pytest.raises(ValueError):
        hb.HeadBeamMixin._path_of(obs, 1, 2)
    with pytest.raises(ValueError):
        hb.HeadBeamMixin._path_of(obs, 2, 1)


def test_absent_u158_refuses_any_use():
    m = hb.AbsentU158()
    with pytest.raises(RuntimeError):
        m.parameters()
    with pytest.raises(RuntimeError):
        m.training   # noqa: B018
    with pytest.raises(RuntimeError):
        m(1)


def test_unknown_arm_refuses():
    with pytest.raises(ValueError, match='unknown head-beam arm'):
        hb.make_head_beam_planner(STEM, random.Random(0), 'float64', beam='x', prior='none')


def test_arena_routes_the_head_beam_seats():
    from scripts import openhex_arena as oa
    for factory, arm in hb.ARMS.items():
        spec = f'plugin:scripts.vpto_head_beam:{factory}:{STEM}'
        assert oa._fast_v3(spec) and oa._head_beam(spec) == arm and not oa._head_v3(spec)
        assert oa._swap_seat(spec)[0] == STEM
    with pytest.raises(oa.AdmissionRefused):
        oa._swap_seat('plugin:scripts.vpto_head_beam:make_r20_head_full_cal_seat:checkpoints/value-t15c')
    with pytest.raises(oa.AdmissionRefused):
        oa._swap_seat(f'plugin:scripts.vpto_head_beam:make_other:{STEM}')


# ------------------------------------------------------------------------------------------------ native
def _native_ready():
    import importlib.util
    from scripts import vpto_head_prior as hp
    return (os.environ.get('CATAN_ENGINE') == 'cython' and importlib.util.find_spec('torch') is not None
            and all((hp.ROOT / rel).exists() for rel in hp.PINS)
            and (ROOT / f'{STEM}.npz').exists() and (ROOT / 'checkpoints' / 'u158.npz').exists()
            and hb.PRIOR_SCALE is not None)


native = pytest.mark.skipif(not _native_ready(), reason='requires CATAN_ENGINE=cython, torch, the local pinned c01h '
                            'checkpoints, value-c01vm, u158 and the calibration constants')


def _play(beam, prior, seed, dtype='float64', *, on_decision=None, record=False, max_turns=1000):
    """One seeded engine self-play game, four seats of one arm (every move through ``Game.apply``)."""
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    game = Game.new([f'value-swap-{i}' for i in range(4)], seed)
    bots = [hb.make_head_beam_planner(STEM, random.Random(seed * 17 + i + 1), dtype, beam=beam, prior=prior,
                                      record=record) for i in range(4)]
    actions = []
    while game.winner is None and game.turn < max_turns:
        seat = game.current
        obs = Observation.for_policy(game, seat, bots[seat])
        t = time.perf_counter()
        action = bots[seat].choose(obs, seat)
        ms = 1000 * (time.perf_counter() - t)
        if on_decision is not None:
            on_decision(game, seat, obs, action, bots[seat], ms)
        actions.append([seat, action])
        game.apply(seat, action)
    return game, bots, actions


@native
def test_flags_off_is_the_fast_seat_byte_for_byte():
    """beam u158 x prior u158 = ``vpto_perf_v3`` (the Release 20 fast seat): identical action traces."""
    from scripts import vpto_perf_v3 as fast
    assert hb.traces(STEM, 7, 2, 'float64', 'u158', 'u158') == fast.traces(STEM, 7, 2, 'float64')


@native
def test_flags_off_is_stock_release_20():
    """... and the stock Release 20 seat (``value_swap_seat.make_planner`` on the r20 base, eager u158)."""
    from scripts import value_swap_seat as vs
    base = vs.FACTORY_BASES['make_r16_vp_to_v3_seat']
    assert hb.traces(STEM, 11, 1, 'float64', 'u158', 'u158') == vs.traces(STEM, 11, 1, 'float64', base=base)


@pytest.fixture(scope='module')
def full_game():
    """One full-replacement self-play game with u158's loader, model class, npz bytes and scorer all booby-trapped;
    the head's node scoring calls are captured for the offline comparison."""
    if not _native_ready():
        pytest.skip('native prerequisites missing')
    import pathlib

    from catan_ai import hybrid_serving as hs
    from scripts import joint_model, vpto_perf_picker
    trips = []
    mp = pytest.MonkeyPatch()

    def trap(name):
        def f(*a, **k):
            trips.append(name)
            raise AssertionError(f'u158 touched: {name}')
        return f

    read_bytes = pathlib.Path.read_bytes

    def guarded_read(self):
        if self.name == 'u158.npz':
            trips.append('npz')
            raise AssertionError('u158 npz read')
        return read_bytes(self)

    hs._model.cache_clear()
    mp.setattr(hs, '_model', trap('_model'))
    mp.setattr(joint_model.JointModel, '__init__', trap('JointModel'))
    mp.setattr(vpto_perf_picker.LazyPicker, 'scores', trap('LazyPicker.scores'))
    mp.setattr(pathlib.Path, 'read_bytes', guarded_read)
    captured = []
    served = hb.HeadBeamMixin._plan_head_scores

    def capture(self, view, plans, state):
        cached = set(state['cache'])
        out = served(self, view, plans, state)
        if len(captured) < 400:
            # the served batch: this call's uncached plans in first-appearance order (``_plan_head_scores``)
            batch, seen = [], set()
            for p, o in zip(plans, out, strict=True):
                k = json.dumps(p, sort_keys=True)
                if k not in cached and k not in seen:
                    seen.add(k)
                    batch.append((list(p), o))
            if batch:
                captured.append((self, view, batch, state['world'].clone()))
        return out

    mp.setattr(hb.HeadBeamMixin, '_plan_head_scores', capture)
    decisions = []
    try:
        game, bots, actions = _play('head', 'head-cal', 5,
                                    on_decision=lambda g, s, o, a, b, ms: decisions.append(ms))
    finally:
        mp.undo()
    return {'game': game, 'bots': bots, 'actions': actions, 'trips': trips, 'captured': captured, 'ms': decisions}


@native
def test_full_replacement_never_loads_or_calls_u158(full_game):
    assert full_game['trips'] == []
    assert full_game['game'].winner is not None   # a legal engine game to the end (every move via Game.apply)
    for bot in full_game['bots']:
        assert isinstance(bot.model, hb.AbsentU158) and bot.joint_sha256 is None
        ident = bot.admission_identity()['head_beam']
        assert ident['u158_loaded'] is False and ident['beam'] == 'head' and ident['prior'] == 'head-cal'
    stats = [b.hb_stats for b in full_game['bots'] if b.hb_stats]
    assert sum(s['decisions'] for s in stats) >= 50 and sum(s['rows'] for s in stats) > 0


@native
def test_served_head_scores_match_offline_scoring(full_game):
    """Every captured node scoring call: the plans' rows re-derived from the planner's LIVE value scoring (real value
    net; ``search_record.tile`` checks each plan's value bit for bit), rebuilt the offline way
    (``search_head.Trunk.rows`` from the recorded float16 rows + recorded v3 context, ``Trunk.features``), head,
    weighted plan mean: equal to what the beam served."""
    import numpy as np
    import torch

    import search_head as sh
    from scripts.search_record import _context, tile
    from scripts.vpto_head_prior import HeadPriorMixin, load_head
    head = load_head()
    ns = type('NS', (), {})()
    ns.encoder, ns.torch, ns.d, ns.device, ns.mean, ns.sd, ns.net, ns._pooled = (
        'v3', torch, head.d, torch.device('cpu'), head.mean, head.sd, head.trunk, None)
    hook = head.trunk.norm.register_forward_hook(lambda _m, _i, out: setattr(ns, '_pooled', out))
    checked = 0
    try:
        for bot, view, batch, world in full_game['captured']:
            plans = [p for p, _ in batch]
            out = [o for _, o in batch]
            bot.net.bind(view)
            calls = []
            real = type(bot)._logits

            def rec(self, rows, calls=calls, real=real):
                got = real(self, rows)
                calls.append((list(rows), list(got)))
                return got
            bot._logits = rec.__get__(bot)
            try:
                scored = super(HeadPriorMixin, bot)._score_sequences(view, view.seat, plans, world)
            finally:
                del bot._logits
            rows, specs = tile(view, view.seat, scored, calls, None)
            if not rows:
                continue
            ctx_json = _context(bot)
            payload = {'x': np.asarray(rows, np.float64).astype(np.float16), 'game': np.zeros(len(rows), np.int64),
                       'decision': np.zeros(len(rows), np.int64),
                       'lines': [json.dumps({'game': 0, 'decision': 0, 'v3_context': ctx_json})]}
            x = sh.Trunk.rows(ns, payload)
            feats = sh.Trunk.features(ns, x)
            with torch.no_grad():
                s = head.head(torch.from_numpy(feats.astype(np.float32))).squeeze(-1).double().tolist()
            by_plan = {json.dumps(seq, sort_keys=True): hb.plan_score(spec, s) for (seq, _v, _w), spec in
                       zip(scored, specs, strict=True)}
            for p, served in zip(plans, out, strict=True):
                want = by_plan.get(json.dumps(p, sort_keys=True))
                if want is None or served is None:
                    assert want is served
                elif math.isinf(want):
                    assert served == want
                else:
                    assert served == pytest.approx(want, rel=0, abs=1e-6)   # the same batch as served
            checked += 1
    finally:
        hook.remove()
    assert checked >= 50


@native
def test_no_hidden_information_reaches_the_head_beam():
    """Mid-game, scrambling every opponent's hidden hand and dev cards (same counts) changes nothing the seat does:
    same observation, beam menu, node scores and pick. Scrambled in place and restored: ``Game.clone`` drops the event
    history, which the card-counted world is built from (a clone's observation differs in public events)."""
    from catan_ai.observation import Observation
    from scripts.vpto_head_prior import load_head
    head = load_head()
    seen = {'n': 0}
    calls = []
    real_scores = type(head).scores

    def spy(self, x):
        out = real_scores(self, x)
        calls.append(out)
        return out

    checked = 0
    mp = pytest.MonkeyPatch()
    mp.setattr(type(head), 'scores', spy)
    try:
        def on_decision(game, seat, obs, action, bot, ms):
            nonlocal checked
            seen['n'] += 1
            if checked >= 6 or obs.phase != 'actions' or seen['n'] % 7:
                return
            rng = random.Random(seen['n'])
            twin = game   # scrambled in place and restored below (a clone drops the event history)
            others = [s for s in range(4) if s != seat]
            saved = {s: (dict(twin.players[s].resources), list(twin.players[s].development)) for s in range(4)}
            runs = [_decide(game, seat)]
            assert _decide(game, seat) == runs[0]   # repeat control: identical inputs, identical scores and pick
            for _ in range(20):   # swap one card between two opponents: hand sizes and the bank are unchanged
                a, b = rng.sample(others, 2)
                ha, hb_ = dict(twin.players[a].resources), dict(twin.players[b].resources)
                ra = [r for r, n in ha.items() if n > 0]
                rb = [r for r, n in hb_.items() if n > 0]
                if not ra or not rb:
                    continue
                x, y = rng.choice(ra), rng.choice(rb)
                ha[x] -= 1
                ha[y] += 1
                hb_[y] -= 1
                hb_[x] += 1
                twin.players[a].resources, twin.players[b].resources = ha, hb_
            for s in others:
                p = twin.players[s]
                p.development = [(rng.choice(['knight', 'monopoly', 'road_building', 'year_of_plenty']), t)
                                 for _c, t in p.development]
            try:
                assert any(twin.players[s].resources != saved[s][0] for s in others) or not any(
                    sum(saved[s][0].values()) for s in others)
                runs.append(_decide(twin, seat))
            finally:
                for s, (res, dev) in saved.items():
                    twin.players[s].resources, twin.players[s].development = res, dev
            assert runs[0] == runs[1]
            checked += 1

        def _decide(g, seat):
            fresh = hb.make_head_beam_planner(STEM, random.Random(99), 'float64', beam='head', prior='head-cal',
                                              record=True)
            o = Observation.for_policy(g, seat, fresh)
            del calls[:]
            fresh.net.bind(o)
            pick = fresh._pick(o, seat)
            return (repr(o), json.dumps(pick, sort_keys=True), json.dumps(fresh.hb_record.get('menu')), list(calls))

        _play('head', 'head-cal', 13, on_decision=on_decision, max_turns=200)
    finally:
        mp.undo()
    assert checked >= 3


@native
def test_float32_float64_admission_passes(monkeypatch):
    """The arena's admission path (``openhex_arena.bind_tiles``) qualifies and attests the full-replacement seat."""
    from scripts import openhex_arena as oa
    if os.environ.get('CATAN_TILES_ACCEL') != '1':
        pytest.skip('requires CATAN_TILES_ACCEL=1')
    spec = f'plugin:scripts.vpto_head_beam:make_r20_head_full_cal_seat:{STEM}'
    config = {'role': 'dev', 'tiles_dtype': 'float32', 'tiles_accel': True,
              'tiles_qualification': {'seed': 23600000, 'games': 2},
              'matchups': [{'candidate': spec, 'opponents': ['plugin:tools.openhex.goodsettler:make:uniform'] * 3}]}
    from catan_ai.arena_tiles import ENV
    monkeypatch.delenv(ENV, raising=False)   # bind_tiles sets it in os.environ (seats read it); restored after
    out = oa.bind_tiles(config)
    q = out['qualification'][spec]
    assert q['pass'] and not q['differing_seeds']
    ident = out['identities'][spec]
    assert ident['tiles_dtype'] == 'float32' and ident['head_beam']['u158_loaded'] is False
    print(json.dumps({'qualification': q, 'identity': ident}))


@native
def test_latency_report(full_game):
    """Per-decision ms of the full replacement vs Release 20 (flags off) on the same seed (descriptive)."""
    r20 = []
    _play('u158', 'u158', 5, on_decision=lambda g, s, o, a, b, ms: r20.append(ms))

    def q(v, p):
        v = sorted(v)
        return round(v[min(len(v) - 1, int(p * len(v)))], 2)
    stats = [b.hb_stats for b in full_game['bots'] if b.hb_stats]
    rows = [r for s in stats for r in s['rows_per']]
    print(json.dumps({'r20_ms': {'n': len(r20), 'mean': round(sum(r20) / len(r20), 2), 'p50': q(r20, .5),
                                 'p95': q(r20, .95)},
                      'head_ms': {'n': len(full_game['ms']), 'mean': round(sum(full_game['ms']) / len(full_game['ms']), 2),
                                  'p50': q(full_game['ms'], .5), 'p95': q(full_game['ms'], .95)},
                      'beam_rows_per_ranked_pick': {'mean': round(sum(rows) / max(1, len(rows)), 1),
                                                    'p95': q(rows, .95) if rows else 0}}))
