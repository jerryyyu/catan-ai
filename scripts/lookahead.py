"""Look-ahead for the close whole-turn plans of Release 22 or 23 (native/lookahead). Opt-in; with ``LOOK`` off the seat is
that release.

When plan search ends, plans with different first moves can be nearly tied. Only the first move is played before Release
22 plans again, so the best plan of each first move stands for it. The close ones (2 to ``TOP``) are each played on to the
end of our next turn: hidden cards dealt from what our seat knows, all four seats moving with a small fast network, the
same deals and dice for every plan. Release 22's own value net then judges the end positions, which are ends of our turn,
the kind it was trained on. Errors shared by all plans of a position cancel in differences, so only differences are used:

    score(plan) = p(plan now) + WEIGHT x [ (judged(plan) - judged(top)) - (p(plan now) - p(top now)) ]

with p(plan now) the win chance of Release 22's final plan score (value, road-race term, prior penalty). The plan with
the highest score is served.

Trades, replies, discards, the robber after a 7, setup and every rule in front of plan search are untouched. On Release 23
the turn net (scripts/two_nets.py) still answers the first, second and fourth of these, before plan search or once it has
ended the turn, and never judges a playout (``plan_net``). The random
stream is a digest of our seat's public decision, never the planner's generator, so nothing else in the seat moves.
"""
from __future__ import annotations

import ctypes as C
from functools import lru_cache, partial
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import weakref

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'native' / 'lookahead'
LIBRARY = SOURCE / 'build' / 'liblookahead.dylib'
NET = ROOT / 'checkpoints' / 'fastroll-1m.bin'
JUDGE_SHA256 = '22a49b7c466c6a291b266f43d23d0abbcbe26ab9789a10c4e6ff9f94c32dc888'          # c02v, the plan net
NET_SHA256 = '709e92cabbeeca0753f83161d17d040aa636ffc9a3cab4ff44fc3bdb6f102481'
SOURCES_SHA256 = '49b11903ebba5b9c12b94bbb13cd0eca96ed80079c857ae4dca3745b9d1c6aa6'       # native/lookahead as screened (#670)
FLAGS = ('-O3', '-mcpu=native', '-ffast-math', '-std=c++17', '-shared', '-fPIC')
TOP, GAP, WEIGHT, SIMS, HORIZON = 5, 0.15, 0.5, 64, 1      # GAP in log-odds: the prior penalty's cap, so no close plan was skipped
ROUNDS = 1                                                 # trade rounds a seat may start per turn inside a rollout
WIDTH = 1797
KNOWN_NONE = 1e-4                                          # an expected count up to this means: known not to hold it
STEM = 'checkpoints/value-c02v'                             # Release 22's value net, the only one Release 24 serves
ROLL, END, ROAD, SETT, CITY, BUY, KNIGHT, RB, YOP, MONO, BANK, ROBBER, STEAL = range(13)
MAIN = 3
RES = ('brick', 'lumber', 'wool', 'grain', 'ore')          # the engine's order and the library's
DEV = ('knight', 'victory_point', 'road_building', 'year_of_plenty', 'monopoly')       # the library's order


def sources():
    return hashlib.sha256(b''.join(p.name.encode() + p.read_bytes() for p in sorted(SOURCE.glob('*.[hc]*')))).hexdigest()


def build():
    """Compile the library beside its sources and record which sources it came from."""
    import subprocess
    LIBRARY.parent.mkdir(exist_ok=True)
    tmp = LIBRARY.with_suffix(f'.{os.getpid()}.tmp')
    subprocess.run(['clang++', *FLAGS, str(SOURCE / 'lookahead.cpp'), '-framework', 'Accelerate', '-o', str(tmp)], check=True)
    os.replace(tmp, LIBRARY)
    LIBRARY.with_suffix('.json').write_text(json.dumps({'sources': sources(), 'binary': _sha(LIBRARY)}))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def library():
    made = json.loads(LIBRARY.with_suffix('.json').read_text())
    if made != {'sources': sources(), 'binary': _sha(LIBRARY)}:
        raise RuntimeError('the look-ahead library was not built from these sources; run scripts/lookahead.py build')
    lib, p, i, u = C.CDLL(str(LIBRARY)), C.c_void_p, C.c_int, C.c_uint64
    for name, out, args in (('la_new', p, [C.c_char_p]), ('la_free', None, [p]), ('la_why', C.c_char_p, [p]), ('la_most', i, [p]), ('la_limit', None, [p, i]),
                            ('la_topology', None, [p, p]), ('la_board', None, [p] * 6),
                            ('la_view', i, [p] * 4), ('la_deal', None, [p, u, p]), ('la_after', i, [p, p, i, u, p, p, i]),
                            ('la_run', i, [p, p, p, i, i, i, i, u, p, p, p])):
        f = getattr(lib, name)
        f.restype, f.argtypes = out, args
    return lib


def network():
    """The playout network's bytes, once they are exactly the pinned ones."""
    raw = NET.read_bytes()
    if hashlib.sha256(raw).hexdigest() != NET_SHA256:
        raise ValueError(f'{NET}: not the pinned playout network')
    return raw


def check_release(stem):
    """Release 24's one pinned set: plan net, turn net, playout network and playout library. Refuses, before a net is loaded,
    a missing or other file, library sources other than the screened ones, and a library not built from them."""
    from scripts import two_nets
    two_nets.check_pair(stem)
    network()
    if sources() != SOURCES_SHA256:
        raise ValueError(f'{SOURCE}: not the playout sources Release 24 was screened with')
    if not (LIBRARY.exists() and LIBRARY.with_suffix('.json').exists()):
        raise FileNotFoundError(f'{LIBRARY} is missing; build it with: python scripts/lookahead.py build')
    if json.loads(LIBRARY.with_suffix('.json').read_text()) != {'sources': SOURCES_SHA256, 'binary': _sha(LIBRARY)}:
        raise ValueError(f'{LIBRARY} was not built from these sources; run: python scripts/lookahead.py build')


def make_release24_planner(arg, rng, dtype=None, live=False):
    """Release 24: Release 23 with look-ahead, once the whole pinned set is in place. The library is loaded here, so a seat that
    cannot look ahead never starts, and the seat holds the checked network from here on. ``live``: on a failed playout play Release 23's plan and log the position, do not stop."""
    check_release(arg)
    library()
    bot = make_look_planner(arg, rng, dtype, arm='R23')
    bot.look_live = live
    return bot


@lru_cache(maxsize=1)
def topology():
    t, e = (C.c_int * 38)(), (C.c_int * 144)()
    library().la_topology(t, e)
    return ({(t[2 * k], t[2 * k + 1]): k for k in range(19)}, {(e[2 * k], e[2 * k + 1]): k for k in range(72)})


class PlayoutError(RuntimeError):
    """A playout that could not start or go on; the message holds the position."""


class Bridge:
    """One seat in the fast engine: only its own cards, public facts and its expected hands go in. It holds its own copy of the
    checked network from construction until it is freed with the seat."""

    def library(self):                                      # ``opening_playouts`` has its own, with this one's functions in it
        return library()

    def __init__(self):
        with tempfile.NamedTemporaryFile() as own:          # the library reads a path: give it a private copy of the checked bytes
            own.write(network())
            own.flush()
            self.handle = self.library().la_new(own.name.encode())
        if not self.handle:
            raise RuntimeError('cannot load the fast network')
        self.close = weakref.finalize(self, self.library().la_free, self.handle)    # frees once: on close() or when collected
        self.board = None

    def set_board(self, board):
        if board is self.board:
            return
        hexes, edges = topology()
        tile = [hexes[(t.q, t.r)] for t in board.tiles]
        res, num = [5] * 19, [0] * 19
        for t, k in zip(board.tiles, tile, strict=True):
            if t.number is not None:
                res[k], num[k] = RES.index(t.resource.value), t.number
        port = [-1] * 54
        for vertices, kind in board.ports:
            for v in vertices:
                port[v] = 5 if kind is None else RES.index(kind.value)
        self.edge = {tuple(sorted(e)): edges[tuple(sorted(e))] for e in board.edges}
        self.tile = tile
        self.library().la_board(self.handle, (C.c_uint8 * 19)(*res), (C.c_uint8 * 19)(*num), (C.c_int8 * 54)(*port),
                           (C.c_int * 19)(*tile), (C.c_int * 72)(*(self.edge[tuple(sorted(e))] for e in board.edges)))
        self.board = board

    def set_view(self, view, world):
        """``view``: our observation. ``world``: the planner's card-counted world (opponents' expected hands). None, and no
        playout may follow, if no deal of whole cards fits what our seat knows."""
        from catan_ai.engine import RESOURCES
        from encoding_v3 import context
        self.set_board(view.board)
        me, players = view.seat, view.players
        own = [int(players[me].resources[r]) for r in RESOURCES]
        hands = [own if s == me else [float(world.players[s].resources[r]) for r in RESOURCES] for s in range(4)]
        size = [p.resource_count for p in players]
        others = [s for s in range(4) if s != me]
        held_by_others = totals([hands[s] for s in others], [size[s] for s in others], [19 - a for a in own])
        if held_by_others is None:
            return None
        bank = [19 - a - b for a, b in zip(own, held_by_others)]
        new = [int(t == view.turn) for t in players[me].development_turns]
        cards = [[sum(c == d and n == k for c, n in zip(players[me].development, new)) for d in DEV] for k in (0, 1)]
        held = [p.development_count for p in players]
        fresh = [sum(cards[1]) if s == me else 0 for s in range(4)]
        played = context(view).played                       # seat-relative (monopoly, year of plenty, road building)
        ints = [me, MAIN, me, self.tile[view.robber_tile], int(view.played_development), view.turn,
                -1 if view.longest_road_holder is None else view.longest_road_holder,
                -1 if view.largest_army_holder is None else view.largest_army_holder, *bank, *size,
                *(h - f for h, f in zip(held, fresh)), *fresh, *(p.knights for p in players), *cards[0], *cards[1],
                *(n for s in range(4) for n in played[(s - me) & 3])]
        masks = []
        for p in players:
            roads = sum(1 << self.edge[tuple(sorted(e))] for e in p.roads)
            masks += [sum(1 << v for v in p.settlements), sum(1 << v for v in p.cities), roads & (1 << 64) - 1, roads >> 64]
        lengths = library().la_view(self.handle, (C.c_int * len(ints))(*ints), (C.c_uint64 * 16)(*masks),
                                    (C.c_float * 20)(*(x for h in hands for x in h)))
        if lengths == -2:                                   # the library's own check of the same condition
            return None
        if lengths < 0:
            raise PlayoutError(f'look-ahead: hands {hands}, sizes {size} and bank {bank} cannot all be true ({lengths})')
        return lengths

    def encode(self, plan):
        """A plan's engine actions as the library's codes."""
        out = []
        for a in plan:
            t = a['type']
            if t == 'build_road':
                c = (ROAD, self.edge[tuple(sorted(a['edge']))], 0)
            elif t in ('build_settlement', 'build_city'):
                c = (SETT if t == 'build_settlement' else CITY, a['vertex'], 0)
            elif t == 'buy_development':
                c = (BUY, 0, 0)
            elif t == 'bank_trade':
                c = (BANK, RES.index(a['give']), RES.index(a['receive']))
            elif t == 'move_robber':
                c = (ROBBER, self.tile[a['tile']], 0)
            elif t == 'steal':
                c = (STEAL, a['victim'], 0)
            elif t == 'play_development':
                k = a['card']
                r = sorted(RES.index(x) for x in a.get('resources') or ())
                c = {'knight': (KNIGHT, 0, 0), 'road_building': (RB, 0, 0), 'year_of_plenty': (YOP, *(r + [5, 5])[:2]),
                     'monopoly': (MONO, RES.index(a['resource']) if k == 'monopoly' else 0, 0)}[k]
            else:
                raise ValueError(f'no look-ahead code for {t}')
            out.append(c[0] << 16 | c[1] << 8 | c[2])
        return out

    def run(self, plans, sims, seed, horizon=HORIZON, rounds=ROUNDS):
        """(rows [sims, plans, 1797], done [sims, plans], fast [sims, plans], refused steps) for the position last set."""
        import numpy as np
        codes = [self.encode(p) for p in plans]
        flat, n = [c for p in codes for c in p], len(plans)
        x = np.empty((sims, n, WIDTH), np.float32)
        done, fast = np.empty((sims, n), np.float32), np.empty((sims, n), np.float32)
        bad = library().la_run(self.handle, (C.c_int * max(1, len(flat)))(*flat), (C.c_int * n)(*map(len, codes)), n, sims,
                               horizon, rounds, seed, x.ctypes.data, done.ctypes.data, fast.ctypes.data)
        if bad < 0:
            raise PlayoutError('look-ahead: ' + library().la_why(self.handle).decode())
        return x, done, fast, bad


def whole(parts, total, most):
    """Whole numbers from 0 to ``most`` that sum to ``total``, nearest to ``parts`` (largest remainders)."""
    if not 0 <= total <= sum(most):
        raise ValueError(f'{total} cards do not fit into {most}')
    out = [min(math.floor(max(0., p) + 1e-6), m) for p, m in zip(parts, most, strict=True)]
    while sum(out) != total:
        up = sum(out) < total
        k = max((k for k in range(len(out)) if (out[k] < most[k] if up else out[k])),
                key=lambda k: (parts[k] - out[k]) * (1 if up else -1))
        out[k] += 1 if up else -1
    return out


def placeable(total, hands, size):
    """Can cards of these totals be handed out so that every seat gets its ``size`` and no card it is known not to hold
    (expected count 0 in ``hands``)? Hall's condition over the groups of seats, as in the library."""
    may = [sum(1 << s for s, h in enumerate(hands) if h[r] > KNOWN_NONE) for r in range(5)]
    return all(sum(n for n, m in zip(total, may) if m & ~group == 0) <= sum(n for s, n in enumerate(size) if group >> s & 1)
               for group in range(1 << len(size)))


def totals(hands, size, most):
    """Whole cards of each resource in the other hands: the nearest rounding of the expected totals that can be handed out.
    Rounding every total up or down is enough when each expected hand sums to its size (a flow with whole capacities has a
    whole solution); otherwise there may be none, and the answer is None."""
    parts, cards = [sum(h[r] for h in hands) for r in range(5)], sum(size)
    if not cards <= sum(most):
        return None
    best = whole(parts, cards, most)
    if placeable(best, hands, size):
        return best
    down = [min(math.floor(p + 1e-6), m) for p, m in zip(parts, most)]
    near = sorted(([d + (k >> r & 1) for r, d in enumerate(down)] for k in range(32)),
                  key=lambda t: sum((a - p) ** 2 for a, p in zip(t, parts)))
    return next((t for t in near if sum(t) == cards and all(a <= m for a, m in zip(t, most)) and placeable(t, hands, size)), None)


def sigmoid(v):
    return 1 / (1 + math.exp(-v)) if v >= 0 else math.exp(v) / (1 + math.exp(v))


def stream(view):
    """A seed from our own cards and pieces and the turn. An offer nobody took changes none of them, so equal
    plans are then judged from the same deals and dice. The choice before it can change only through what
    the refusals tell us about the other hands."""
    me = view.players[view.seat]
    text = repr((view.seat, view.turn, sorted((r.value, n) for r, n in me.resources.items()),
                 sorted(me.development), sorted(me.roads), sorted(me.settlements), sorted(me.cities)))
    return int.from_bytes(hashlib.sha256(('lookahead:' + text).encode()).digest()[:8], 'big') >> 1


def close_plans(scored, pick, gap=GAP, top=TOP):
    """[(plan, final score)] of the served plan first, then each other first move's best plan within ``gap``."""
    from scripts.joint_rank import first
    best = {}
    for seq, value, *_ in scored:
        key = json.dumps(first(seq), sort_keys=True)
        if key not in best or value > best[key][1]:
            best[key] = (seq, value)
    mine = json.dumps(first(pick), sort_keys=True)
    if mine not in best or not math.isfinite(best[mine][1]):
        return []
    peak = best[mine][1]
    rest = sorted(((s, v) for k, (s, v) in best.items() if k != mine and v >= peak - gap), key=lambda x: -x[1])
    return [best[mine], *rest[:top - 1]]


def judge_of(arm):
    """(stem, npz sha256) of the arm's plan net. Where one net fills both places, that net judges the playouts, too."""
    from scripts.two_nets import PAIRS, PLAN
    return PAIRS[arm][PLAN][:2] if arm in PAIRS else (STEM, JUDGE_SHA256)


def plan_net(net, sha256=JUDGE_SHA256):
    """The seat's plan net, the only judge of a playout. Release 23's turn net has not learned from ends of turns."""
    if getattr(net, '_moments', None) is not None or net.inner.meta['npz_sha256'] != sha256:
        raise RuntimeError('look-ahead was asked while another net than the plan net is in place')
    return net


def judge(net, x, done):
    """[sims, plans] win chances: the value net where the game goes on, the result where it ended."""
    import numpy as np
    out = np.asarray(done, np.float64).copy()
    live = out < 0
    if live.any():
        out[live] = 1 / (1 + np.exp(-np.asarray(net.inner.logits(x[live]), np.float64)))
    return out


def combine(now, ahead, weight=WEIGHT):
    """Scores from present win chances and judged means, both in the plans' order with the served plan first."""
    return [n + weight * ((a - ahead[0]) - (n - now[0])) for n, a in zip(now, ahead, strict=True)]


class LookMixin:
    """In front of Release 22's planner class: replaces the served plan of a close decision after looking ahead."""

    LOOK = True
    look_sims, look_weight = SIMS, WEIGHT
    look_judge = JUDGE_SHA256                               # the plan net this seat was built on
    look_live = False                                       # True in the daemon only: a failed playout costs one look, not the game
    look_hook = None                                        # measurements only: called with every close decision
    _look_scored = _bridge = _changed = None
    _counted = False

    def choose(self, view, seat):
        self._changed, self._counted = None, False
        action = super().choose(view, seat)
        if self._changed is not None:                       # every changed plan must be the move we play; if not, say what was
            plan, = self._changed
            ok = action == plan[0] if plan else action['type'] in ('end_turn', 'offer_trade')
            if not ok:
                self.look_stats['overruled'].append([plan[0] if plan else {'type': 'end_turn'}, action])
        return action

    def admission_identity(self):
        made = json.loads(LIBRARY.with_suffix('.json').read_text())
        return {**super().admission_identity(), 'lookahead': {
            'on': self.LOOK, 'playouts': self.look_sims, 'weight': self.look_weight, 'gap': GAP, 'top': TOP, 'horizon': HORIZON,
            'trade_rounds': ROUNDS, 'fast_net_sha256': NET_SHA256, 'sources_sha256': made['sources'], 'binary_sha256': made['binary']}}

    def _argmax(self, scored):
        from scripts.joint_rank import adjust
        out = super()._argmax(scored)
        if self._look_scored is not None:
            prior = self.prior
            self._look_scored = scored if prior is None else adjust(scored, *prior, self.cfg)
        return out

    def _pick(self, view, seat, fixed=True):
        if not self.LOOK or not fixed or view.phase != 'actions':
            return super()._pick(view, seat, fixed)
        if self._memo_pick(view, seat) is not None:
            return super()._pick(view, seat, fixed)         # this decision's plan is made: see below
        self._look_scored = []
        try:
            pick = super()._pick(view, seat, fixed)
            scored = self._look_scored
        finally:
            self._look_scored = None
        pick = self._look(view, seat, pick, scored)
        if self._pick_memo is not None:                     # DevCardMixin.choose reads the plan again: it must find ours
            self._pick_memo = (self._pick_memo[0], pick)
        return pick

    def _look(self, view, seat, pick, scored):
        try:
            return self._looked(view, seat, pick, scored)
        except PlayoutError as exc:
            if not self.look_live:
                raise                                       # in the arena a fault must show
            self.look_stats['failed'] += 1
            print(f'LOOK-AHEAD FAILED at turn {view.turn}, seat {seat}: playing the plan without it. {exc}', file=sys.stderr, flush=True)
            return pick

    def _looked(self, view, seat, pick, scored):
        stats = self.look_stats
        stats['decisions'] += not self._counted             # distinct decisions, however often plan search is asked
        self._counted = True
        if pick is None:
            return pick
        plans = close_plans(scored, pick)
        if len(plans) < 2:
            return pick
        t0 = time.perf_counter()
        if self._bridge.set_view(view, self._world(view)) is None:
            stats['no_deal'] += 1                           # counted, and the release's own plan is played
            return pick
        if self.look_hook is not None:
            return self.look_hook(view, seat, pick, plans)
        x, done, _, bad = self._bridge.run([p for p, _ in plans], self.look_sims, stream(view))
        ahead = judge(plan_net(self.net, self.look_judge), x, done).mean(0)
        score = combine([sigmoid(v) for _, v in plans], ahead, self.look_weight)
        k = max(range(len(plans)), key=lambda k: (score[k], -k))
        stats['searched'] += 1
        stats['changed'] += k != 0
        self._changed = (plans[k][0],) if k else None
        stats['refused_steps'] += bad
        stats['ms'].append(round(1000 * (time.perf_counter() - t0), 2))
        return plans[k][0] if k else pick


@lru_cache(maxsize=4)
def look_class(base, on):
    return type(f'Look_{"on" if on else "off"}_{base.__name__}', (LookMixin, base), {'LOOK': on})


def make_look_planner(arg, rng, dtype=None, on=True, arm='C'):
    """Release 22's planner (``r20_closer_dc`` arm C on c02v), or Release 23's (arm R23: the turn net for offers, replies and the
    robber after a 7), with look-ahead in front of its plan search."""
    from scripts.r20_closer_dc import make_closer_planner
    from scripts.vpto_trade_rules import rebind_choose
    bot = make_closer_planner(arg, rng, dtype, arm)
    bot.__class__ = look_class(type(bot), on)
    rebind_choose(bot)
    if on:
        bot._bridge = Bridge()                              # the network is in memory from here on, whatever happens to its file
    bot.look_judge = judge_of(arm)[1]
    bot.look_stats = {'decisions': 0, 'searched': 0, 'changed': 0, 'refused_steps': 0, 'no_deal': 0, 'failed': 0, 'overruled': [], 'ms': []}
    return bot


def traces(stem, seed, games, dtype, arm='C'):
    """Per-game action-trace sha256 of seeded self-play of four look-ahead seats (``openhex_arena.bind_tiles``)."""
    import random

    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    out = []
    for s in range(seed, seed + games):
        game = Game.new([f'value-swap-{i}' for i in range(4)], s)
        bots = [make_look_planner(stem, random.Random(s * 17 + i + 1), dtype, arm=arm) for i in range(4)]
        digest = hashlib.sha256()
        while game.winner is None and game.turn < 1000:
            seat = game.current
            action = bots[seat].choose(Observation.for_policy(game, seat, bots[seat]), seat)
            digest.update(json.dumps([seat, action], sort_keys=True).encode())
            game.apply(seat, action)
        digest.update(json.dumps([game.winner, game.turn]).encode())
        out.append(digest.hexdigest())
    return out


def look_seat(client, color, seed, arg, counting=True, *, build_planner=make_look_planner):
    """Release 22's arena seat (same counted bridge, seat seed and derived seeds) on ``build_planner``'s planner."""
    import random

    from tools.openhex.decide_counted import R14_POLICY, policy_seat
    build_planner(arg, random.Random(0))                    # fail closed at seat construction
    made = []

    def factory(derived):
        made.append(build_planner(arg, random.Random(derived)))
        return made[-1]
    driver = policy_seat(R14_POLICY, client=client, color=color, seed=seed, counting=counting, factory=factory)
    bridge, end = driver.bridge, driver.bridge.end_game

    def end_game(game_id):
        found = getattr(bridge, 'diagnostics', None)
        if found is not None:
            found += [{'decision': 'lookahead', 'lookahead': dict(b.look_stats)} for b in made]
            found += [{'decision': 'closer_dc', 'closer_dc': b.cd_diagnostics()} for b in made]
            found += [{'decision': 'proposer', 'proposer': dict(b.proposer_stats)} for b in made if hasattr(b, 'proposer_stats')]
        made.clear()
        return end(game_id)
    bridge.end_game = end_game
    return driver


def make_r22_look_seat(*, client, color, seed, arg, counting: bool = True):
    """Arena plugin factory: Release 22 with look-ahead."""
    return look_seat(client, color, seed, arg, counting)


def make_r23_look_seat(*, client, color, seed, arg, counting: bool = True):
    """Arena plugin factory: Release 23 with look-ahead."""
    return look_seat(client, color, seed, arg, counting, build_planner=partial(make_look_planner, arm='R23'))


# Release 24 on other nets (experiments/c03-one-net-gs.json): {arena plugin factory: arm of two_nets.PAIRS}
CANDIDATES = {'make_c03_one_look_seat': 'C03_ONE', 'make_c03_open_look_seat': 'C03_OPEN',
              'make_c03_alone_look_seat': 'C03_ALONE', 'make_c03_pair_look_seat': 'C03_PAIR',
              'make_c03_no_u158_look_seat': 'C03_NO_U158'}


def _candidate(arm):
    def factory(*, client, color, seed, arg, counting: bool = True):
        if arg != judge_of(arm)[0]:
            raise ValueError(f'the {arm} seat serves {judge_of(arm)[0]} only, not {arg!r}')
        return look_seat(client, color, seed, arg, counting, build_planner=partial(make_look_planner, arm=arm))
    return factory


globals().update({name: _candidate(arm) for name, arm in CANDIDATES.items()})
make_r23_no_u158_look_seat = _candidate('R23_NO_U158')        # Release 24's own nets without u158: tests and timing only


if __name__ == '__main__':
    if sys.argv[1:] != ['build']:
        raise SystemExit('usage: lookahead.py build')
    build()
