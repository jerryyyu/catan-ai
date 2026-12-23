"""Look-ahead (scripts/lookahead.py): the fast engine agrees with ours after every plan, no hidden card reaches it, and
with look-ahead off the seat is Release 22."""
import ctypes as C
import json
import math
import os
from pathlib import Path
import random
import sys

import pytest

np = pytest.importorskip('numpy')
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from scripts import lookahead as la  # noqa: E402

STEM = 'checkpoints/value-c02v'
NATIVE = os.environ.get('CATAN_ENGINE') == 'cython' and os.environ.get('CATAN_TILES_ACCEL') == '1'    # as the screen runs
ready = pytest.mark.skipif(not (NATIVE and la.NET.exists() and la.LIBRARY.exists() and (ROOT / f'{STEM}.npz').exists()),
                           reason='needs cython_run with CATAN_TILES_ACCEL=1, the built library, the fast network and c02v')


def test_whole_counts_add_up_and_fit():
    assert la.whole([1.5, 0.5, 0.0, 2.0, 1.0], 5, [19] * 5) in ([2, 0, 0, 2, 1], [1, 1, 0, 2, 1])
    assert la.whole([17.6, 0.7, 0.7], 19, [17, 19, 19]) == [17, 1, 1]       # 18 of a kind when we hold 2: not possible
    for seed in range(2000):
        r = random.Random(seed)
        most = [r.randrange(0, 20) for _ in range(5)]
        parts = [r.random() * (m + 2) for m in most]
        total = min(sum(most), max(0, round(sum(parts)) + r.randrange(-2, 3)))
        got = la.whole(parts, total, most)
        assert sum(got) == total and all(0 <= g <= m for g, m in zip(got, most))
    with pytest.raises(ValueError, match='do not fit'):
        la.whole([1, 1], 5, [2, 2])


def test_combine_uses_differences_only():
    now, ahead = [.30, .29, .28], [.40, .42, .35]
    base = la.combine(now, ahead, .5)
    assert base[0] == now[0] and max(range(3), key=base.__getitem__) == 1
    shifted = la.combine(now, [a + .1 for a in ahead], .5)      # an error every plan shares changes nothing
    assert all(math.isclose(a, b) for a, b in zip(base, shifted))
    assert la.combine(now, ahead, 0) == now


def test_close_plans_keep_one_plan_per_first_move():
    pytest.importorskip('torch')                            # joint_rank, which names a plan's first move, needs it
    road = {'type': 'build_road', 'edge': [1, 2]}
    city = {'type': 'build_city', 'vertex': 3}
    scored = [([], 0.0), ([road], .05), ([road, city], .10), ([city], -.02), ([{'type': 'buy_development'}], -.5)]
    got = la.close_plans(scored, [road, city], gap=.15)
    assert [p for p, _ in got] == [[road, city], [], [city]]
    assert la.close_plans([([], math.inf), ([road], 1.)], []) == []


def decisions(games, hook, seed=8100, dtype='float32', seen=None):
    """Native games of four seats with look-ahead's hook on every close decision; the served plan is always played."""
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    for g in range(games):
        game = Game.new(list('abcd'), seed + g)
        bots = [la.make_look_planner(STEM, random.Random(seed * 17 + g * 4 + i), dtype) for i in range(4)]
        if seen is not None:
            seen += bots
        for bot in bots:
            bot.look_hook = lambda view, seat, pick, plans, bot=bot, game=game: hook(game, bot, view, seat, pick, plans)
        while game.winner is None and game.turn < 400:
            s = game.current
            game.apply(s, bots[s].choose(Observation.for_policy(game, s, bots[s]), s))


def after(bridge, plan, seed=1, exact=1):
    x, o, codes = np.empty(la.WIDTH, np.float32), (C.c_int * 64)(), bridge.encode(plan)
    n = la.library().la_after(bridge.handle, (C.c_int * max(1, len(codes)))(*codes), len(codes), seed, x.ctypes.data, o, exact)
    return n, x, list(o[:40])


@ready
def test_engines_agree_after_every_plan():
    from catan_ai.encoding import encode_world
    from catan_ai.engine import RESOURCES
    from catan_ai.pv_search import _replay
    seen = {'plans': 0, 'rows': 0, 'random': 0}

    def hook(game, bot, view, seat, pick, plans):
        world = bot._world(view)
        for plan, _ in plans:
            kinds = {a.get('card') or a['type'] for a in plan}
            replayed = _replay(world.clone(), seat, [a for a in plan if a['type'] != 'steal'])    # a steal draws a card
            assert replayed is not None
            mine = replayed[0].players[seat]
            n, x, o = after(bot._bridge, plan)
            assert n == len(plan), (plan, n)
            seen['plans'] += 1
            assert o[30] == bot._bridge.tile[replayed[0].robber_tile]
            assert (o[28] if o[28] >= 0 else None, o[29] if o[29] >= 0 else None) == \
                (replayed[0].longest_road_holder, replayed[0].largest_army_holder)
            if kinds & {'steal', 'buy_development', 'monopoly'}:
                seen['random'] += 1
                continue
            assert o[:5] == [round(mine.resources[r]) for r in RESOURCES], plan
            assert (o[32] == seat) == (replayed[0].winner == seat)
            want = bot.net.rows([encode_world(replayed[0], seat)])[0]
            bad = np.flatnonzero(np.abs(want - x) > 1e-5)
            assert not len(bad), (plan, bad[:10], want[bad[:5]], x[bad[:5]])
            seen['rows'] += 1
        return pick
    decisions(2, hook)
    print(seen)
    assert seen['rows'] > 100 and seen['random'] > 20


@ready
def test_no_hidden_card_reaches_the_rollouts():
    """Redeal what our seat cannot see: opponents' hands, their development cards and the deck. Nothing may change."""
    from catan_ai.observation import Observation
    checked = []

    def hook(game, bot, view, seat, pick, plans):
        if len(checked) >= 12 or random.random() < .5:
            return pick
        other = game.clone(copy_events=True)
        rng = random.Random(len(checked))
        rivals = [p for i, p in enumerate(other.players) if i != seat]
        cards = [r for p in rivals for r, n in p.resources.items() for _ in range(n)]
        rng.shuffle(cards)
        for p in rivals:
            n = sum(p.resources.values())
            take, cards = cards[:n], cards[n:]
            p.resources = {r: take.count(r) for r in p.resources}
        pool = [c for p in rivals for c, _ in p.development] + other.deck
        rng.shuffle(pool)
        for p in rivals:
            p.development = [(pool.pop(), t) for _, t in p.development]
        other.deck = pool
        x, done, fast, _ = bot._bridge.run([p for p, _ in plans], 6, 5)
        again = Observation.for_policy(other, seat, bot)
        bot._bridge.set_view(again, bot._world(again))
        y, done2, fast2, _ = bot._bridge.run([p for p, _ in plans], 6, 5)
        assert np.array_equal(done, done2) and np.array_equal(fast, fast2) and np.array_equal(x[done < 0], y[done < 0])
        checked.append(1)
        return pick
    decisions(1, hook, seed=8200)
    assert len(checked) == 12


@ready
def test_deals_fit_what_the_seat_knows():
    from catan_ai.engine import RESOURCES
    checked = []

    def hook(game, bot, view, seat, pick, plans):
        o = (C.c_int * 45)()
        for seed in range(5):
            la.library().la_deal(bot._bridge.handle, seed, o)
            for s, p in enumerate(view.players):
                assert sum(o[5 * s:5 * s + 5]) == p.resource_count and sum(o[20 + 5 * s:25 + 5 * s]) == p.development_count
            assert all(sum(o[5 * s + r] for s in range(4)) <= 19 for r in range(5))
            for s, p in enumerate(bot._world(view).players):    # a card we know a seat does not hold is never dealt to it
                assert not any(o[5 * s + r] and p.resources[k] < 1e-6 for r, k in enumerate(RESOURCES))
        checked.append(1)
        return pick
    decisions(1, hook, seed=8300)
    assert checked


@ready
@pytest.mark.parametrize('seed', [8400, 8401])
def test_off_is_release_22_move_for_move(seed):
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    from scripts.r20_closer_dc import make_closer_planner
    game = Game.new(list('abcd'), seed)
    a = [la.make_look_planner(STEM, random.Random(seed + i), 'float32', on=False) for i in range(4)]
    b = [make_closer_planner(STEM, random.Random(seed + i), 'float32', 'C') for i in range(4)]
    while game.winner is None and game.turn < 400:
        s = game.current
        view = Observation.for_policy(game, s, a[s])
        x, y = a[s].choose(view, s), b[s].choose(view, s)
        assert json.dumps(x, sort_keys=True) == json.dumps(y, sort_keys=True)
        game.apply(s, x)
    assert sum(q.look_stats['searched'] for q in a) == 0


def close_positions(n, seed):
    """The first ``n`` close decisions of a native game: (game, bot, seat, plans)."""
    found = []

    def hook(game, bot, view, seat, pick, plans):
        if len(found) < n:
            found.append((game.clone(copy_events=True), bot, seat, [p for p, _ in plans]))
        return pick
    decisions(1, hook, seed=seed)
    return found


@ready
def test_every_playout_has_its_own_end_position_at_any_turn():
    """The end rows depend on this call's position and seed only, also when the game has passed turn 400."""
    from catan_ai.observation import Observation
    game, bot, seat, plans = close_positions(1, 8100)[0]

    def play(bridge, turn, seed):
        late = game.clone(copy_events=True)
        for p in late.players:
            p.development = [(c, turn if t == late.turn else t) for c, t in p.development]
        late.turn = turn
        view = Observation.for_policy(late, seat, bot)
        bridge.set_view(view, bot._world(view))
        x, done, fast, bad = bridge.run(plans, 8, seed)
        assert not bad
        return np.where(done[..., None] < 0, x, 0), done, fast
    used = la.Bridge()
    play(used, game.turn, 123)
    for turn in (game.turn, 395, 396, 399, 400, 640):
        got, want = play(used, turn, 456), play(la.Bridge(), turn, 456)
        assert all(np.array_equal(a, b) for a, b in zip(got, want))
        live = got[1] < 0
        assert live.any() and np.allclose(got[0][live][:, 1304 + 10], min(turn + 4, 400) / 400)    # the end of our next turn
        play(used, game.turn, 123)


@ready
def test_native_memory_is_released(monkeypatch):
    import gc
    lib, freed = la.library(), []
    monkeypatch.setattr(la, 'library', lambda: type('Lib', (), {
        '__getattr__': lambda s, k: (lambda h: (freed.append(h), lib.la_free(h))) if k == 'la_free' else getattr(lib, k)})())
    one = la.Bridge()
    one.close()
    one.close()
    del one
    assert len(freed) == 1
    made = []
    for seed in range(8500, 8503):
        for _, bot, _, _ in close_positions(1, seed):
            made.append(bot._bridge.handle)
        del bot
        gc.collect()
    assert len(made) == 3 and set(made) <= set(freed[1:]) and len(freed[1:]) >= len(made)


def inputs(monkeypatch, n, seed):
    """[(bridge, plans, the numbers ``la_view`` got)] of the first ``n`` close decisions of a native game."""
    calls, found, lib = [], [], la.library()

    class Lib:
        def __getattr__(self, name):
            return getattr(lib, name)

        def la_view(self, handle, *args):
            calls.append([list(a) for a in args])
            return lib.la_view(handle, *args)

    def hook(game, bot, view, seat, pick, plans):
        if len(found) < n:
            found.append((la.Bridge(), [p for p, _ in plans], calls[-1], view, bot._bridge))
            found[-1][0].set_board(view.board)
        return pick
    monkeypatch.setattr(la, 'library', lambda: Lib())
    decisions(1, hook, seed=seed)
    monkeypatch.setattr(la, 'library', lambda: lib)
    return found


def cards_only(hands, size, own=(0, 0, 0, 0, 0), me=0):
    """A bridge whose view has these expected hands of the other three seats, and the rounded totals; no board."""
    bridge, total = la.Bridge(), la.totals(hands, size, [19 - n for n in own])
    if total is None:
        return bridge, None, None
    rows, sizes = [list(h) for h in hands], list(size)
    rows.insert(me, list(own))
    sizes.insert(me, sum(own))
    bank = [19 - a - b for a, b in zip(own, total)]
    ints = [me, la.MAIN, me, 0, 0, 5, -1, -1, *bank, *sizes, *[0] * 34]
    return bridge, total, send(bridge, ints, [0] * 16, [x for h in rows for x in h])


def dealt(bridge, seed):
    o = (C.c_int * 45)()
    la.library().la_deal(bridge.handle, seed, o)
    return [list(o[5 * s:5 * s + 5]) for s in range(4)]


@ready
def test_a_cycle_over_three_seats_is_dealt():
    """Codex's case (#670): only seat 3 can take resource 0, and what it holds cannot go straight to seat 1."""
    hands = [(0, .6, 0, .4, 0), (0, .4, .6, 0, 0), (.7, 0, .3, 0, 0)]
    bridge, total, answer = cards_only(hands, [1, 1, 1])
    assert total == [1, 1, 1, 0, 0] and answer >= 0
    for seed in range(500):
        assert dealt(bridge, seed)[1:] == [[0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [1, 0, 0, 0, 0]]


@ready
def test_random_hands_are_dealt_or_refused_as_a_full_search_says():
    from itertools import product
    fits = none = 0
    for seed in range(1500):
        r = random.Random(seed)
        size = [r.randrange(0, 5) for _ in range(3)]
        exact = seed % 3                                    # two in three: rows that sum to the hand sizes, as real estimates do
        hands = []
        for n in size:
            row = [r.random() * (r.random() < .5) for _ in range(5)]
            if not any(row):
                row[r.randrange(5)] = 1.
            hands.append([x * n / sum(row) for x in row] if exact else row)
        bridge, total, answer = cards_only(hands, size)
        if total is None:
            assert not exact, (hands, size)                 # with exact rows a rounding always exists
            none += 1
            continue
        assert answer >= 0 and sum(total) == sum(size)
        fits += 1
        for k in range(6):
            got = dealt(bridge, k)[1:]
            assert [sum(g) for g in got] == size and [sum(c) for c in zip(*got)] == total
            assert not any(n and h[x] <= la.KNOWN_NONE for g, h in zip(got, hands) for x, n in enumerate(g))
        if max(size) <= 2 and sum(size) <= 5:               # Hall's condition against every way to hand the cards out
            ways = [[h for h in product(range(3), repeat=5) if sum(h) == n and all(not c or row[x] > la.KNOWN_NONE for x, c in enumerate(h))]
                    for n, row in zip(size, hands)]
            reachable = {tuple(map(sum, zip(*w))) for w in product(*ways)}
            for t in {tuple(total), *(tuple(r.randrange(3) for _ in range(5)) for _ in range(20))}:
                if sum(t) == sum(size):
                    assert la.placeable(t, hands, size) == (t in reachable)
    assert fits > 900 and none > 20


@ready
def test_a_decision_without_a_deal_keeps_the_releases_plan(monkeypatch):
    monkeypatch.setattr(la.LookMixin, 'look_sims', 2)
    monkeypatch.setattr(la, 'totals', lambda *a: None)
    bots = []

    def hook(game, bot, view, seat, pick, plans):
        raise AssertionError('no playout may follow')
    decisions(1, hook, seed=8505, seen=bots)
    assert sum(b.look_stats['no_deal'] for b in bots) > 5 and not any(b.look_stats['changed'] for b in bots)


def send(bridge, ints, masks, hands):
    return la.library().la_view(bridge.handle, (C.c_int * len(ints))(*ints), (C.c_uint64 * 16)(*masks), (C.c_float * 20)(*hands))


@ready
def test_a_bank_that_cannot_be_true_is_refused(monkeypatch):
    """#664 hung on this: a bank of -1 became 255 and a hand of -240 cards, which could not pay an owed discard."""
    bridge, _, (ints, masks, hands), _, _ = inputs(monkeypatch, 1, 8500)[0]
    assert send(bridge, ints, masks, hands) >= 0
    for change in ({8: -1}, {8: ints[8] - 1}, {8: ints[8] + 1}, {13 + (ints[0] + 1) % 4: -1}):
        assert send(bridge, [change.get(k, v) for k, v in enumerate(ints)], masks, hands) == -1


@ready
def test_full_hands_and_sevens_always_finish(monkeypatch):
    """Every other seat holds far more than seven cards, so each 7 makes all of them discard."""
    rng, played, owed = random.Random(3), 0, 0
    for bridge, plans, (ints, masks, hands), _, _ in inputs(monkeypatch, 12, 8501):
        me, ints, hands = ints[0], list(ints), list(hands)
        for _ in range(6):
            i, h = list(ints), list(hands)
            for p in {0, 1, 2, 3} - {me}:
                for r in range(5):
                    more = min(rng.randrange(6), i[8 + r])
                    h[5 * p + r] += more
                    i[8 + r] -= more
                    i[13 + p] += more
            assert send(bridge, i, masks, h) >= 0
            owed += sum(n > 7 for n in i[13:17])
            _, done, _, bad = bridge.run(plans, 64, rng.getrandbits(60))
            assert np.isin(done, (-1, 0, 1)).all()
            played += done.size
    assert played > 5000 and owed > 100
    assert 0 < la.library().la_most(bridge.handle) < 500        # the longest playout, far below the limit of 5,000 steps


@ready
def test_a_playout_that_cannot_go_on_says_where(monkeypatch):
    bridge, plans, numbers, _, _ = inputs(monkeypatch, 1, 8500)[0]
    send(bridge, *numbers)
    la.library().la_limit(bridge.handle, 2)
    with pytest.raises(RuntimeError, match=r'too many steps: seed 77, deal 0, plan 0, step 3, turn \d+, phase .* owes 0.*, bank \['):
        bridge.run(plans, 4, 77)
