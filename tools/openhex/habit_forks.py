"""Habit forks vs catanrl: does each game-review "mistake habit" of Release 14 cost wins against 3x catanrl-greedy?

A *trunk* is an OpenHex arena game of Release 14 (``make_r14_seat``) in one seat against three catanrl seats, on
the pinned reference engine, exactly the table and seats of ``tools/openhex/loss_attribution.play`` (#438), whose
``Shadow`` (catanrl asked in our seat, from our filtered view, never submitting) and fork method this module reuses.
At each actions-phase decision of ours a ``Hook`` placed between the counted bridge's ``CountedPolicy`` and the
planner sees the same counted ``Observation`` the planner sees (our exact hand, public information, card-counted
opponents) and runs the trigger detectors below. It never changes the action.

Habits (``HABITS``; triggers are pure functions of the view, tested on hand-built states):

* H1 near-city dev buy: we can buy a development card, cannot afford a city, are exactly one card short of one and
  have a settlement to upgrade (``h1_near_city``, the ``scripts/multiturn_horizon.near_city`` rule). Arms: alt =
  end the turn now, habit = buy now (both forced; Release 14 continues).
* H2 idle hoard: we held >= 3 of a resource at our previous turn's last actions decision and hold >= 3 of it now,
  and one bank or port trade giving that resource makes a city or settlement affordable with a legal location
  (``h2_hoard_plans``); Release 14 builds no city and no settlement for the rest of the turn.
  Arms: alt = [that trade, that build], habit = Release 14's own play.
* H3 skipped affordable city: a city is legal (``h3_city_plans``) and Release 14 builds no city for the rest of
  the turn. Arms: alt = [build that city], habit = Release 14's own play.
* H4 longest-road claim: up to ``H4_MAX_ROADS`` roads, after up to ``H4_MAX_TRADES`` bank/port trades for brick and
  lumber, take the longest-road award this turn (``h4_claim_plans``, fewest roads first), and Release 14 ends the
  turn without holding it. Arms: alt = [trades, roads], habit = Release 14's own play.
* H5 road where catanrl would end its turn: Release 14 builds a road in the actions phase and the shadow catanrl,
  asked in our seat at that decision, would end its turn. Arms: alt = end the turn, habit = Release 14's road.

Each habit is detected at most once per seat-turn (its first qualifying decision). Where several alt plans
qualify (H2-H4) the one Release 14's own scorer values highest is forked (``_score_sequences``, the T12s value
of the plan's afterstate, purchases over the deck prior). The scorer's values of the alt plan and of Release 14's
picked plan are kept for the value-net agreement measure.

Forks. The OpenHex engine has no clone and catanrl's seat state lives in an upstream process, so a playout is a
deterministic re-play from the first move (as #438): a fresh table on the same seed, fresh seats with the same
participant seeds, every seat live. At the fork decision the engine RNG is replaced by ``SplitRng(fork_seed)``
(dice from one stream, development draws and steals from another), identical in both arms: common random numbers.
Playout ``k`` of an instance uses the same ``fork_seed`` in both arms; ``K`` playouts per arm use ``K`` seeds. The
forced alt plan is fed to the planner's caller one step per decision; after it (or at once in the habit arm)
Release 14 plays on. Fidelity, fail closed: every playout's log hash at the fork decision equals the trunk's, every
forced step is legal when it is due, the habit arm's natural first action equals the trunk's, and no seat errors,
rejects, crashes or audit failures. A scheduled share of playouts is replayed and must give the same trace
(catanrl continuation determinism).
"""
from __future__ import annotations

import hashlib
import json
import random
import time

from . import arena
from .loss_attribution import CATANRL_SPEC, Shadow, _sha

R14_SPEC = 'plugin:tools.openhex.decide_counted:make_r14_seat:checkpoints/u158'
HABITS = ('H1', 'H2', 'H3', 'H4', 'H5')
END = {'type': 'end_turn'}
BUY = {'type': 'buy_development'}
H4_MAX_ROADS = 3
H4_MAX_TRADES = 2
BUILD_KINDS = ('city', 'settlement')


# ------------------------------------------------------------------------------------------- detectors
def _costs():
    from catan_ai.engine import COSTS
    return COSTS


def _resources():
    from catan_ai.engine import Resource
    return list(Resource)


def hand_of(view, seat) -> dict:
    """Our hand as {Resource: count} (exact for our own seat)."""
    res = view.players[seat].resources
    return {r: int(res[r]) for r in _resources()}


def missing(hand: dict, kind: str) -> dict:
    return {r: n - hand[r] for r, n in _costs()[kind].items() if hand[r] < n}


def h1_near_city(view, seat) -> bool:
    p = view.players[seat]
    if view.phase != 'actions' or not p.settlements or len(p.cities) >= 4 or BUY not in view.actions:
        return False
    short = missing(hand_of(view, seat), 'city')
    return sum(short.values()) == 1


def _try(world, seat, actions):
    """``world`` clone after ``actions`` (each must be legal when applied), else None."""
    w = world.clone()
    for a in actions:
        if a not in w.legal_actions(seat):
            return None
        w.apply(seat, a)
    return w


def h2_hoard_plans(view, seat, world, previous_hand: dict | None) -> list[list[dict]]:
    """[trade, build] plans converting a resource held >= 3 at our previous turn's end and now (one bank/port
    trade giving it) into a city or settlement that is not affordable now."""
    if view.phase != 'actions' or previous_hand is None:
        return []
    hand = hand_of(view, seat)
    plans = []
    for r in _resources():
        if hand[r] < 3 or previous_hand.get(r, 0) < 3:
            continue
        for kind in BUILD_KINDS:
            short = missing(hand, kind)
            if sum(short.values()) != 1:
                continue
            (m,) = short
            if m == r:
                continue
            trade = {'type': 'bank_trade', 'give': r.value, 'receive': m.value}
            if trade not in view.actions:
                continue
            after = _try(world, seat, [trade])
            if after is None:
                continue
            build = 'build_city' if kind == 'city' else 'build_settlement'
            plans.extend([trade, a] for a in after.legal_actions(seat) if a['type'] == build)
    return plans


def h3_city_plans(view, seat) -> list[list[dict]]:
    if view.phase != 'actions':
        return []
    return [[a] for a in view.actions if a['type'] == 'build_city']


def _road_lengths(world):
    from catan_ai.scoring import longest_road
    occupied = world.occupied()
    return [longest_road({tuple(e) for e in p.roads}, {v for v, o in occupied.items() if o != s})
            for s, p in enumerate(world.players)]


def road_trades(world, seat, roads: int, max_trades: int) -> list[dict] | None:
    """Bank/port trades (at most ``max_trades``) that leave ``roads`` brick and ``roads`` lumber, giving the
    resource with the most to spare each time; None if impossible."""
    from catan_ai.engine import Resource
    hand = {r: int(world.players[seat].resources[r]) for r in _resources()}
    rates = world.trade_rates(seat)
    trades = []
    for need in (Resource.BRICK, Resource.LUMBER):
        while hand[need] < roads:
            if len(trades) >= max_trades:
                return None
            keep = {r: (roads if r in (Resource.BRICK, Resource.LUMBER) else 0) for r in hand}
            spare = [(hand[g] - keep[g] - rates[g], -i, g) for i, g in enumerate(_resources())
                     if g != need and hand[g] - keep[g] >= rates[g]]
            if not spare:
                return None
            _, _, give = max(spare)
            hand[give] -= rates[give]
            hand[need] += 1
            trades.append({'type': 'bank_trade', 'give': give.value, 'receive': need.value})
    return trades


def _claim_roads(w, seat, k, trades, roads, plans, seen, limit):
    """Depth-first: every set of ``k`` roads (any order once) after which we hold the longest-road award."""
    if len(plans) >= limit:
        return
    if len(roads) == k:
        key = frozenset(tuple(a['edge']) for a in roads)
        if w.longest_road_holder == seat and key not in seen:
            seen.add(key)
            plans.append(trades + roads)
        return
    for a in w.legal_actions(seat):
        if a['type'] == 'build_road':
            nxt = w.clone()
            nxt.apply(seat, a)
            _claim_roads(nxt, seat, k, trades, roads + [a], plans, seen, limit)


def h4_claim_plans(view, seat, world, max_roads: int = H4_MAX_ROADS, max_trades: int = H4_MAX_TRADES,
                   limit: int = 64) -> list[list[dict]]:
    """Plans of trades then roads that take the longest-road award this turn, with the fewest roads possible."""
    if view.phase != 'actions' or world.longest_road_holder == seat:
        return []
    lengths = _road_lengths(world)
    target = max(5, max((n for s, n in enumerate(lengths) if s != seat), default=0) + 1)
    if target - lengths[seat] > max_roads:
        return []
    for k in range(max(1, target - lengths[seat]), max_roads + 1):
        trades = road_trades(world, seat, k, max_trades)
        if trades is None:
            continue
        base = _try(world, seat, trades)
        if base is None:
            continue
        plans: list[list[dict]] = []
        _claim_roads(base, seat, k, trades, [], plans, set(), limit)
        if plans:
            return plans
    return []


def h5_road_crl_ends(view, r14_action: dict, crl_action: dict | None) -> bool:
    return (view.phase == 'actions' and r14_action.get('type') == 'build_road'
            and (crl_action or {}).get('type') == 'endTurn')


# ------------------------------------------------------------------------------------------- scoring
def r14_plan(inner, view, seat, action) -> list[dict]:
    """Release 14's picked plan whose first action is ``action`` ([] = end the turn now)."""
    if action.get('type') == 'end_turn':
        return []
    try:
        pick = inner._pick(view, seat)
    except Exception:  # noqa: BLE001
        pick = None
    if pick and pick[0] == action:
        return [dict(a) for a in pick]
    return [dict(action)]


def plan_values(inner, view, seat, plans: list[list[dict]]) -> list[float | None]:
    """Release 14's own score (T12s logit, inf for a win) of each plan, None where the replay fails."""
    out = {json.dumps(s, sort_keys=True): v for s, v, _ in inner._score_sequences(view, seat, plans)}
    vals = [out.get(json.dumps(p, sort_keys=True)) for p in plans]
    return [None if v is None else (1e9 if v == float('inf') else (-1e9 if v == float('-inf') else float(v)))
            for v in vals]


# ------------------------------------------------------------------------------------------- hooks
class Hook:
    """Between ``CountedPolicy`` and the planner: trunk mode observes, fork mode forces a plan."""

    def __init__(self, inner, probe):
        self.inner, self.probe = inner, probe

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def choose(self, view, seat):
        probe = self.probe
        if probe.fork is not None:
            fork, step = probe.fork, probe.index - probe.fork['index']
            plan = fork['forced']
            if plan is not None and 0 <= step < len(plan):
                want = plan[step]
                if view.phase == 'actions' and want in view.actions:
                    probe.forced_ok.append(step)
                    return dict(want)
                probe.forced_failed = {'step': step, 'phase': view.phase}
            return self.inner.choose(view, seat)
        action = self.inner.choose(view, seat)
        if probe.observe and view.phase == 'actions':
            probe.observe_decision(self.inner, view, seat, action)
        return action


class SplitRng:
    """The reference engine's RNG: dice (``randint``) from one stream, card draws and steals from another."""

    def __init__(self, seed: int):
        self.dice, self.other = random.Random(seed), random.Random(seed ^ 0x5EED5EED)

    def randint(self, a, b):
        return self.dice.randint(a, b)

    def choice(self, seq):
        return self.other.choice(seq)

    def random(self):
        return self.other.random()

    def shuffle(self, x):
        return self.other.shuffle(x)


class Probe:
    """Wraps our seat's bridge. Trunk: runs the detectors (and the shadow for H5). Fork: reseeds and forces."""

    def __init__(self, bridge, table, color, *, shadow=None, fork=None, observe=False):
        self.bridge, self.table, self.color = bridge, table, color
        self.shadow, self.fork, self.observe = shadow, fork, observe
        self.index = 0
        self.hooked = False
        self.records: list[dict] = []      # every actions-phase decision of ours (trunk)
        self.candidates: list[dict] = []   # detector hits (trunk)
        self.turn_hands: dict[int, dict] = {}
        self.seen: set = set()
        self.pending_h5 = None
        self.forced_ok: list[int] = []
        self.forced_failed = None
        self.fork_check = None
        self.shadow_asks = 0
        self.shadow_errors = 0

    def __getattr__(self, name):
        return getattr(self.bridge, name)

    # trunk detectors ---------------------------------------------------------------------------
    def observe_decision(self, inner, view, seat, action):
        turn, hand = view.turn, hand_of(view, seat)
        self.records.append({'index': self.index, 'turn': turn, 'type': action['type'],
                             'lr_us': view.longest_road_holder == seat})
        previous = [t for t in self.turn_hands if t < turn]
        prev_hand = self.turn_hands[max(previous)] if previous else None
        self.turn_hands[turn] = hand
        world = None
        hits = []
        if ('H1', turn) not in self.seen and h1_near_city(view, seat):
            hits.append(('H1', [[], [dict(BUY)]], {}))
        if ('H2', turn) not in self.seen:
            world = inner._world(view)
            plans = h2_hoard_plans(view, seat, world, prev_hand)
            if plans:
                kinds = sorted({p[1]['type'] for p in plans})
                hits.append(('H2', plans, {'build_kinds': kinds}))
        if ('H3', turn) not in self.seen:
            plans = h3_city_plans(view, seat)
            if plans:
                hits.append(('H3', plans, {}))
        if ('H4', turn) not in self.seen:
            world = world if world is not None else inner._world(view)
            plans = h4_claim_plans(view, seat, world)
            if plans:
                hits.append(('H4', plans, {}))
        h5 = ('H5', turn) not in self.seen and action.get('type') == 'build_road'
        if not hits and not h5:
            return
        mine = r14_plan(inner, view, seat, action)
        for habit, plans, extra in hits:
            self.seen.add((habit, turn))
            if habit == 'H1':
                alt, habit_plan = [], [dict(BUY)]
                v_alt, v_hab = plan_values(inner, view, seat, [alt, habit_plan])
                forced_habit = [dict(BUY)]
            else:
                values = plan_values(inner, view, seat, plans)
                best = max(range(len(plans)), key=lambda i: (values[i] is not None, values[i] or 0.0, -i))
                alt, v_alt = plans[best], values[best]
                habit_plan, forced_habit = mine, None
                (v_hab,) = plan_values(inner, view, seat, [mine])
            self.candidates.append({'habit': habit, 'index': self.index, 'turn': turn, 'r14': dict(action),
                                    'r14_plan': mine, 'alt': alt, 'forced_alt': alt or [dict(END)],
                                    'forced_habit': forced_habit, 'v_alt': v_alt, 'v_habit': v_hab,
                                    'n_plans': len(plans), 'points': view.players[seat].public_points,
                                    'hand': {r.value: n for r, n in hand.items()}, **extra})
        if h5:
            v_alt, v_hab = plan_values(inner, view, seat, [[], mine])
            self.pending_h5 = {'habit': 'H5', 'index': self.index, 'turn': turn, 'r14': dict(action),
                               'r14_plan': mine, 'alt': [], 'forced_alt': [dict(END)], 'forced_habit': None,
                               'v_alt': v_alt, 'v_habit': v_hab, 'n_plans': 1,
                               'points': view.players[seat].public_points,
                               'hand': {r.value: n for r, n in hand.items()}}

    def decide(self, state, me, board, **kw):
        if not self.hooked:
            policy = self.bridge.policy_for(kw['game_id'])
            policy.inner = Hook(policy.inner, self)
            self.hooked = True
        prefix = _sha(self.table.log)
        i = self.index
        if self.fork is not None and i == self.fork['index']:
            self.fork_check = {'prefix_ok': prefix == self.fork['prefix_sha256']}
            self.table.engine.rng = SplitRng(self.fork['rng_seed'])
        self.pending_h5 = None
        reply = self.bridge.decide(state, me, board, **kw)
        if self.fork is not None and i == self.fork['index'] and self.fork['forced'] is None:
            self.fork_check['natural_action'] = reply.get('engine_action')
        if self.observe:
            for c in self.candidates:
                if c['index'] == i:
                    c['prefix_sha256'] = prefix
            if self.pending_h5 is not None and self.shadow is not None:
                cand, self.pending_h5 = self.pending_h5, None
                self.shadow_asks += 1
                ask = self.shadow.ask(kw.get('decision') or reply.get('decision'), kw.get('offer'))
                if ask.get('error') or 'placeholder_winner' in ask or 'placeholder_fallbacks' in ask:
                    self.shadow_errors += bool(ask.get('error'))
                elif ask.get('action') is not None and ask['action'].get('type') == 'endTurn' \
                        and (reply.get('engine_action') or {}).get('type') == 'build_road':
                    self.seen.add(('H5', cand['turn']))
                    self.candidates.append({**cand, 'crl': ask['action'], 'prefix_sha256': prefix})
        self.index += 1
        return reply


# ------------------------------------------------------------------------------------------- games
def play(seed: int, rotation: int, *, max_actions: int, variant: str | None = None, fork: dict | None = None,
         candidate: str = R14_SPEC, opponents: tuple = (CATANRL_SPEC,) * 3) -> dict:
    """One game: ``variant`` set = trunk with detectors and shadow; ``fork`` set = a playout of one arm."""
    from .client import LocalTable, SeatDriver
    t0 = time.perf_counter()
    table = LocalTable(seed, max_actions=max_actions)
    colors = table.colors
    table.client(colors[0]).enable_events()
    refused = dict.fromkeys(colors, 0)
    submit = table.submit

    def counted(color, action):
        result = submit(color, action)
        if not result['success']:
            refused[color] += 1
        return result
    table.submit = counted
    by_position = arena.seat_assignment([candidate, *opponents], rotation)
    seats, probe = {}, None
    for position, color in enumerate(colors):
        slot = (position - rotation) % 4
        seat = arena.make_seat(by_position[position], table, color, arena.participant_seed(seed, rotation, slot),
                               f'arena-{seed}-r{rotation}-{color}')
        if position == rotation:
            shadow = (Shadow(table.client(color), color, arena.participant_seed(seed, rotation, 0), variant)
                      if variant else None)
            seat.bridge = probe = Probe(seat.bridge, table, color, shadow=shadow, fork=fork,
                                        observe=variant is not None)
        table.seats[color] = seats[color] = seat
    crash = None
    try:
        outcome = table.play()
    except Exception as exc:  # noqa: BLE001
        crash = f'{type(exc).__name__}: {exc}'[:500]
        outcome = {'winner': None, 'actions': table.actions, 'turns': table.state.turn_number,
                   'vp': {c.value: table.state.compute_vp(c) for c in table.state.turn_order}}
    errors, audit_failures = 0, 0
    for color in colors:
        s = seats[color]
        if isinstance(s, SeatDriver):
            audit = s.audit()
            audit_failures += audit['timeouts'] != 0 or not audit['log_verified']
            errors += s.stats.get('errors', 0)
            s.bridge.end_game(s.game_id)
        else:
            errors += int((getattr(s, 'stats', None) or {}).get('errors', 0))
            try:
                s.close()
            except Exception as exc:  # noqa: BLE001
                crash = crash or f'{type(exc).__name__}: {exc}'[:500]
    me = colors[rotation]
    winner = outcome['winner']
    row = {'seed': seed, 'rotation': rotation, 'color': me, 'won': winner == me, 'winner': winner,
           'vp': outcome['vp'][me], 'turns': outcome['turns'], 'actions': outcome['actions'],
           'truncated': winner is None and crash is None, 'rejected': sum(refused.values()), 'errors': errors,
           'audit_failures': audit_failures, 'crash': crash, 'action_trace_sha256': _sha(table.log),
           'decisions_ours': probe.index}
    row['healthy'] = not (row['rejected'] or errors or audit_failures or crash)
    if variant is not None:
        row.update(records=probe.records, candidates=probe.candidates, shadow_asks=probe.shadow_asks,
                   shadow_errors=probe.shadow_errors)
        row['healthy'] = row['healthy'] and probe.shadow_errors == 0
    if fork is not None:
        check = probe.fork_check or {}
        forced = fork['forced']
        check['forced_ok'] = forced is None or (probe.forced_failed is None and len(probe.forced_ok) == len(forced))
        if forced is None:
            check['natural_ok'] = check.get('natural_action') == fork.get('trunk_action')
        row['fork_check'] = check
        row['healthy'] = row['healthy'] and bool(check.get('prefix_ok')) and check['forced_ok'] \
            and check.get('natural_ok', True)
    row['seconds'] = round(time.perf_counter() - t0, 3)
    return row


def resolve(trunk: dict) -> list[dict]:
    """The habit instances of one trunk: detector hits whose turn-level condition holds in the trunk's play."""
    recs = trunk.get('records') or []
    out = []
    for c in trunk.get('candidates') or []:
        later = [r for r in recs if r['turn'] == c['turn'] and r['index'] >= c['index']]
        habit = c['habit']
        if habit == 'H2':
            ok = not any(r['type'] in ('build_city', 'build_settlement') for r in later)   # the hoard stays idle
        elif habit == 'H3':
            ok = not any(r['type'] == 'build_city' for r in later)
        elif habit == 'H4':
            ok = bool(later) and later[-1]['type'] == 'end_turn' and not later[-1]['lr_us']
        else:
            ok = True
        if ok:
            out.append(c)
    return out


def fork_seed(seed: int, rotation: int, index: int, habit: str, k: int) -> int:
    key = f'habit-forks:{seed}:{rotation}:{index}:{habit}:{k}'.encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:6], 'big')


def run_trunk(task: dict) -> dict:
    t0 = time.perf_counter()
    trunk = play(task['seed'], task['rotation'], max_actions=task['max_actions'], variant=task['variant'])
    out = {'trunk': trunk, 'instances': resolve(trunk) if trunk['healthy'] else []}
    if task.get('replay_plain') and trunk['healthy']:
        replay = play(task['seed'], task['rotation'], max_actions=task['max_actions'])
        out['replay_plain'] = {'healthy': replay['healthy'],
                               'trace_equal': replay['action_trace_sha256'] == trunk['action_trace_sha256']}
    out['seconds'] = round(time.perf_counter() - t0, 3)
    return out


def run_instance(task: dict) -> dict:
    """K playouts per arm of one habit instance, common random numbers across arms."""
    t0 = time.perf_counter()
    inst = task['instance']
    arms = {'alt': inst['forced_alt'], 'habit': inst['forced_habit']}
    out = {'seed': task['seed'], 'rotation': task['rotation'], 'habit': inst['habit'], 'index': inst['index'],
           'playouts': []}
    for k in range(task['k']):
        rng_seed = fork_seed(task['seed'], task['rotation'], inst['index'], inst['habit'], k)
        pair = {'k': k}
        for arm, forced in arms.items():
            fork = {'index': inst['index'], 'prefix_sha256': inst['prefix_sha256'], 'rng_seed': rng_seed,
                    'forced': forced, 'trunk_action': inst['r14']}
            row = play(task['seed'], task['rotation'], max_actions=task['max_actions'], fork=fork)
            pair[arm] = {key: row[key] for key in ('won', 'vp', 'truncated', 'healthy', 'turns', 'seconds',
                                                   'action_trace_sha256', 'fork_check', 'crash', 'errors',
                                                   'rejected')}
            if task.get('determinism') and k == 0 and arm == 'habit':
                again = play(task['seed'], task['rotation'], max_actions=task['max_actions'], fork=fork)
                out['determinism'] = {'healthy': again['healthy'],
                                      'trace_equal': again['action_trace_sha256'] == row['action_trace_sha256']}
        out['playouts'].append(pair)
    out['seconds'] = round(time.perf_counter() - t0, 3)
    return out
