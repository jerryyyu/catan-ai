"""Look-ahead on Release 23 (scripts/lookahead.py, scripts/two_nets.py): off it is Release 23, the turn net never judges a
playout, every changed plan is the plan that is played, and an offer nobody took does not reopen the choice before it."""
import json
import os
from pathlib import Path
import random
import sys

import pytest

np = pytest.importorskip('numpy')
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'tests')]
from scripts import lookahead as la, turn_phase as tp, two_nets as tn  # noqa: E402

NATIVE = os.environ.get('CATAN_ENGINE') == 'cython' and os.environ.get('CATAN_TILES_ACCEL') == '1'    # as the screen runs
ready = pytest.mark.skipif(not (NATIVE and la.NET.exists() and la.LIBRARY.exists() and all(
    (ROOT / f'checkpoints/{n}.npz').exists() for n in ('value-c02v', 'value-c02m'))), reason='needs cython_run with CATAN_TILES_ACCEL=1, the library and the nets')


def play(seed, on=True, dtype='float32', watch=None, turns=1000):
    """One native game of four seats of look-ahead on Release 23; ``watch(bot, view, action)`` sees every decision."""
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    game = Game.new([f'value-swap-{i}' for i in range(4)], seed)
    bots = [la.make_look_planner(la.STEM, random.Random(seed * 17 + i + 1), dtype, on, 'R23') for i in range(4)]
    while game.winner is None and game.turn < turns:
        s = game.current
        view = Observation.for_policy(game, s, bots[s])
        action = bots[s].choose(view, s)
        if watch:
            watch(bots[s], view, action)
        game.apply(s, action)
    return bots


@ready
@pytest.mark.parametrize('seed', [8400, 8401])
def test_off_is_release_23_move_for_move(seed):
    from scripts.r20_closer_dc import make_closer_planner
    other = [make_closer_planner(la.STEM, random.Random(seed * 17 + i + 1), 'float32', 'R23') for i in range(4)]
    asked = []

    def watch(bot, view, action):
        want = other[view.seat].choose(view, view.seat)
        assert json.dumps(action, sort_keys=True) == json.dumps(want, sort_keys=True)
        asked.append(view.phase)
    bots = play(seed, on=False, watch=watch)
    assert {'trade_response', 'robber', 'actions'} <= set(asked) and not any(b.look_stats['searched'] for b in bots)


@ready
def test_off_plays_the_game_the_release_23_screen_sealed(monkeypatch):
    from test_two_nets import SEALED
    monkeypatch.setattr(la.LookMixin, 'LOOK', False)
    monkeypatch.setattr(la, 'look_class', lambda base, on, real=la.look_class: real(base, False))
    assert la.traces(la.STEM, 33090960, 1, 'float64', 'R23') == [SEALED]


@ready
def test_the_turn_net_never_judges_a_playout(monkeypatch):
    phase, _ = tp.columns()
    judged, real = [], la.judge

    def spy(net, x, done):
        assert net.inner is not net.turn_net and net.inner.meta['npz_sha256'] == tn.PAIR[tn.PLAN][1] == la.JUDGE_SHA256
        live = x[done < 0]
        assert {tuple(p for p, c in phase.items() if row[c]) for row in live} <= {tp.END}
        judged.append(len(live))
        return real(net, x, done)
    monkeypatch.setattr(la, 'judge', spy)
    monkeypatch.setattr(la.LookMixin, 'look_sims', 4)
    net = play(8410)[0].net
    assert len(judged) > 20
    net.view = type('View', (), {'seat': 0})()
    with net.asking({0: tp.ACT}):
        with pytest.raises(RuntimeError, match='another net than the plan net'):
            la.plan_net(net)
    assert la.plan_net(net) is net
    monkeypatch.setattr(net, 'inner', net.turn_net)
    with pytest.raises(RuntimeError, match='another net than the plan net'):
        la.plan_net(net)


@ready
def test_every_changed_plan_is_played(monkeypatch):
    """Look-ahead is made to prefer the last close plan, so it changes nearly every close decision."""
    monkeypatch.setattr(la.LookMixin, 'look_sims', 1)
    monkeypatch.setattr(la, 'combine', lambda now, ahead, weight: list(range(len(now))))
    seen, plan, asked = {}, {}, []

    def watch(bot, view, action):
        seat = view.seat
        asked.append(view.phase == 'actions')
        if view.phase == 'actions':
            plan.pop(seat, None)
        if bot._changed is not None:
            new, = bot._changed
            kind = new[0].get('card', new[0]['type']) if new else 'end'
            seen[kind] = seen.get(kind, 0) + 1
            assert action == new[0] if new else action['type'] in ('end_turn', 'offer_trade')
            if new and new[0]['type'] == 'play_development':
                plan[seat] = (view.turn, view.rolled, new[1:])
        elif view.phase in ('robber', 'steal', 'free_roads') and plan.get(seat, (None,))[0] == view.turn:
            turn, rolled, rest = plan[seat]
            assert action == rest[0]                        # our card's own robber or road, not the turn net's or a new plan
            kind = 'free road' if view.phase == 'free_roads' else 'after a 7' if rolled == 7 else 'robber'
            seen[kind] = seen.get(kind, 0) + 1
            plan[seat] = (turn, rolled, rest[1:])
    bots = [b for seed in range(8420, 8428) for b in play(seed, watch=watch)]
    print(seen)
    assert sum(b.look_stats['changed'] for b in bots) == sum(n for k, n in seen.items() if k not in ('robber', 'after a 7', 'free road'))
    assert not any(b.look_stats['overruled'] for b in bots)
    assert sum(b.look_stats['changed'] for b in bots) <= sum(b.look_stats['decisions'] for b in bots) <= sum(asked)
    assert min(seen.get(k, 0) for k in ('end', 'knight', 'road_building', 'build_road', 'robber', 'after a 7', 'free road')) > 0


@ready
def test_an_overruled_plan_is_counted_with_the_move_played(monkeypatch):
    from scripts.r20_closer_dc import CloserDCMixin
    monkeypatch.setattr(la.LookMixin, 'look_sims', 1)
    monkeypatch.setattr(la, 'combine', lambda now, ahead, weight: list(range(len(now))))
    keep = CloserDCMixin.choose

    def other(self, view, seat):                            # a rule behind look-ahead that plays something else
        action = keep(self, view, seat)
        rest = [a for a in view.legal_actions(seat) if a['type'] == 'end_turn' and a != action]
        return rest[0] if view.phase == 'actions' and rest else action
    monkeypatch.setattr(CloserDCMixin, 'choose', other)
    bots = play(8430, turns=80)
    found = [row for b in bots for row in b.look_stats['overruled']]
    assert found and all(want != got == {'type': 'end_turn'} for want, got in found)


@ready
def test_an_offer_nobody_took_does_not_reopen_the_choice(monkeypatch):
    """With the same scored plans and the same estimate of the other hands, look-ahead chooses the same again. Refusals can change
    that estimate, and then the choice may change, as it does in Release 23."""
    monkeypatch.setattr(la.LookMixin, 'look_sims', 8)
    own, look = {}, la.LookMixin._look

    def remember(self, view, seat, pick, scored):
        own[seat] = (pick, [(p, v) for p, v, *_ in scored], [list(p.resources.values()) for p in self._world(view).players])
        return look(self, view, seat, pick, scored)
    monkeypatch.setattr(la.LookMixin, '_look', remember)
    before, same = {}, []

    def watch(bot, view, action):
        if view.phase != 'actions' or view.turn == 0:
            return
        me = view.players[view.seat]
        now = (view.seat, view.turn, str(sorted(me.resources.items())), str(sorted(me.development)), len(me.roads),
               len(me.settlements), len(me.cities), str(view.actions))
        last, pick = before.get(view.seat, (None, None))
        if last == now and pick == own.get(view.seat):
            assert action['type'] in ('offer_trade', 'end_turn')
            same.append(action['type'])
        before[view.seat] = (now, own.get(view.seat)) if action['type'] == 'offer_trade' else (None, None)
    for seed in range(8440, 8443):
        play(seed, watch=watch)
    assert len(same) > 20


def test_a_failed_playout_stops_the_arena_and_costs_the_daemon_one_look(capsys):
    """In the arena a fault must show. In a live game Release 23's plan is played and the position is logged."""
    class Seat(la.LookMixin):
        look_stats = {'failed': 0}

        def _looked(self, view, seat, pick, scored):
            raise self.error
    seat, view = Seat(), type('View', (), {'turn': 31})()
    seat.error = la.PlayoutError('too many steps: seed 77, turn 33, hands [1 0 2 0 0]')
    with pytest.raises(la.PlayoutError, match='seed 77'):
        seat._look(view, 2, ['plan'], [])
    seat.look_live = True
    assert seat._look(view, 2, ['plan'], []) == ['plan'] and seat.look_stats['failed'] == 1
    logged = capsys.readouterr().err
    assert logged.count('\n') == 1 and 'LOOK-AHEAD FAILED at turn 31, seat 2' in logged and 'hands [1 0 2 0 0]' in logged
    seat.error = RuntimeError('look-ahead was asked while another net than the plan net is in place')
    with pytest.raises(RuntimeError, match='another net'):  # anything else still stops, live as well
        seat._look(view, 2, ['plan'], [])


@ready
def test_a_real_failed_playout_live_plays_the_release_23_plan(monkeypatch, capsys):
    """Every playout is stopped after one step: the whole game is Release 23's, move for move."""
    from scripts.r20_closer_dc import make_closer_planner
    monkeypatch.setattr(la.LookMixin, 'look_live', True)
    monkeypatch.setattr(la.LookMixin, 'look_sims', 1)
    real = la.Bridge.set_view

    def short(self, view, world):
        la.library().la_limit(self.handle, 1)
        return real(self, view, world)
    monkeypatch.setattr(la.Bridge, 'set_view', short)
    seed = 8450
    other = [make_closer_planner(la.STEM, random.Random(seed * 17 + i + 1), 'float32', 'R23') for i in range(4)]

    def watch(bot, view, action):
        assert json.dumps(action, sort_keys=True) == json.dumps(other[view.seat].choose(view, view.seat), sort_keys=True)
    bots = play(seed, watch=watch)
    failed = sum(b.look_stats['failed'] for b in bots)
    assert failed > 10 and capsys.readouterr().err.count('LOOK-AHEAD FAILED') == failed


@ready
@pytest.mark.parametrize('change', ['replace', 'remove'])
def test_the_network_is_bound_when_the_seat_is_built(tmp_path, monkeypatch, change):
    """The file may change or vanish between the check at the start and the first close decision (Codex HOLD @25c7869)."""
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    net = tmp_path / 'fastroll-1m.bin'
    net.write_bytes(la.NET.read_bytes())
    monkeypatch.setattr(la.LookMixin, 'look_sims', 4)
    seed = 8460
    want = []
    play(seed, watch=lambda bot, view, action: want.append(action))
    monkeypatch.setattr(la, 'NET', net)
    bots = [la.make_release24_planner(la.STEM, random.Random(seed * 17 + i + 1), 'float32') for i in range(4)]
    if change == 'remove':
        net.unlink()
        with pytest.raises(FileNotFoundError):
            la.make_release24_planner(la.STEM, random.Random(0), 'float32')
    else:
        raw = bytearray(net.read_bytes())
        raw[-4] ^= 1                                        # one bit
        net.write_bytes(raw)
        for refused in (la.Bridge, lambda: la.make_release24_planner(la.STEM, random.Random(0), 'float32')):
            with pytest.raises(ValueError, match='not the pinned playout network'):
                refused()
    game, got = Game.new([f'value-swap-{i}' for i in range(4)], seed), []
    while game.winner is None and game.turn < 1000:
        s = game.current
        got.append(bots[s].choose(Observation.for_policy(game, s, bots[s]), s))
        game.apply(s, got[-1])
    assert got == want and sum(b.look_stats['searched'] for b in bots) > 20
