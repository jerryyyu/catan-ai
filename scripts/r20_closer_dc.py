"""Opt-in Release 20 seat variants for the closer + discard combo screen (searchdiag 2026-12-20, sections (e), (f)).

Every variant is Release 20's fast screening seat (``vpto_perf_v3.make_fast_planner`` on the pinned encoder-v3 stem
c01vm, the decision-identical fast build of ``value_swap_seat.make_r16_vp_to_v3_seat``, the seat ``--release r20``
plays) with ``CloserDCMixin`` composed in front of its class, as ``vpto_trade_rules`` composes its rules. With no
flag the mixin is the stock seat move for move (only ``admission_identity`` gains ``closer_dc: off``). Arm C is
served as Release 21 (``openhex_daemon.LADDER_CLOSER_ARM``); no pinned file (``src/catan_ai``, ``tools/openhex``) is edited.

Flags (``FLAGS``) and arms (``ARMS``):

* ``closer`` (endgame closer). At our ``actions`` decision, our pre-roll ``roll`` decision (a knight that takes
  Largest Army) and our ``free_roads`` steps, when our true VP (public points + held victory-point cards) is >=
  ``CLOSER_VP`` (7): an exact own-turn win search (``closer_plan``) runs BEFORE every other rule of the seat,
  including the offer-first gate, E, D1/D2 and the end-of-turn offers. The search is ``finish.winning_plan``'s DFS
  (``src/catan_ai/finish.py``: same move filter ``chain_planner.supported`` over the same bank floor
  ``chain_planner.bank_floor``, same move order, same memo key, every step applied by the engine on
  ``tactical.public_projection``; no development buys, no player trades), extended in three ways: (1) a Monopoly
  counts only at its lower-bound yield: the projection's opponent hands are set to the per-resource lower bounds
  that public history proves (``monopoly_lower_bounds``), so the engine's Monopoly moves exactly those cards;
  (2) a knight counts only as the plan's last move, when it wins by itself (Largest Army reaches the target); a knight
  that does not end the game is never expanded, so no plan depends on a robber move or a steal (Codex HOLD
  @98b68b7: a continuation through the projection's robber could certify an illegal path); (3) one
  node cap over the whole search, ``NODE_CAP`` (2,000 engine applications), after an admissible VP bound
  (``gain_bound``) has ruled the root in. Hitting the cap, or no win, falls through to the stock seat. On a win the
  first move is played; every later decision re-searches, and if that search fails (cap) the cached plan's next
  move is played when it is legal in the same turn. ``finish.py`` is source-bound (``checkpoints/planner_parameter.json``
  pins it), so the DFS is reproduced here with the three extensions instead of edited there; ``winning_plan`` stays
  the reference: ``tests/test_r20_closer_dc.py`` checks the closer finds every win ``winning_plan`` finds and that
  every closer plan replays as a legal, winning engine sequence on the real game.
* ``denial`` (leader denial on trades). A seat is a *threat* (``threat``) when its public points are >=
  ``THREAT_POINTS`` (8), or == ``THREAT_POINTS_HIDDEN`` (7) with an age-aware P(holds >= 1 victory-point card)
  (``p_holds_vp``) >= ``THREAT_P_VP`` (0.7). Against a threat: every trade proposal it makes (or counter it sends) is
  rejected; our offers never name it (the TO ranking reruns without it, ``ranked_excluding``) and it is never a
  confirmable partner of our offer (``offer_partners``: OpenHex shows every offer to every seat).
* ``belief`` (belief-filled opponent development cards). Rows the value net scores from an opponent's perspective
  (``V3ServingNet.seat_rows(s)``: the trade-answer value arm's proposer rows, the TO offer rows of every recipient)
  carried that opponent's development cards as the card-counted world's placeholders, all knights (so 0 victory
  points). ``BeliefServingNet`` fills them with expected card types (``expected_cards``): each held card is a victory
  point with the age-aware probability below, else one of the other types in proportion to the unseen pool; the
  encoder-v2 own-card columns take these expectations, and the encoder-v3 belief columns that depend on them (that
  seat's held-by-type and P(holds VP), the pool, the other seats' held-by-type and P(holds VP) under that pool, the
  playable counts) are recomputed with the unrounded expectations.
* ``stop8``, a sub-flag of arm A: no offers of our own while our public points are >= ``STOP_OFFERS_POINTS`` (8). The
  ranked offer list is empty, so the turn continues exactly as when no offer qualifies (the ranked planner decides,
  or the turn ends). The 2026-12-20 trade study: 4% of our offers were made at 8+ public VP and none executed.
* ``dc`` (value-net discards): ``value_heuristics_r16`` arm ``dc`` (``dc_target`` / ``dc_action``, unchanged) at our
  discard decisions. It scores through ``value_heuristics_r16.probs`` with this seat's own value net, i.e. the c01vm
  ``V3ServingNet`` the fast seat binds (``tiles_value_v3.bind_planner``; float32 on ``forward_global_f32`` under the
  arena dtype), with our own perspective's context: the same binding as every other value-net use of R20.

Arms: A ``closer + denial + belief + stop8``; B ``dc``; C = A + B.

Age-aware hidden-VP estimate (``p_holds_vp``, ``card_vp_probability``). Public information only: the unseen pool
(the standard deck minus our own held cards minus every publicly played card, as ``encoding_v3``) and each opponent's
public purchase history (``buy_development`` events; the card type is never read). A card's age is the number of
the holder's completed turns since it was bought (0 in the turn it was bought); plays remove the oldest card first
(FIFO, as the feature audit). Per-card P(victory point) = the pool's VP share q, odds-scaled by an age multiplier:
odds(p) = odds(q) x M(age). M is fitted on the 2026-12-20 feature audit (4,000 R19 games, test shards 0-3; 496,237
opponent rows with >= 1 held card): the share of held cards that are victory points by true age, 0.237 (age 1-2),
0.396 (3-5), 0.490 (6-9), 0.540 (10-14), 0.565 (15+), as odds ratios to the youngest bucket: ``AGE_MULTIPLIERS``.
P(holds >= 1) = 1 - prod(1 - p_i). Calibration on those rows (script and output in the PR description): at
public 7 (40,250 rows) predicted vs true by decile within 0.04 everywhere, Brier 0.183 (encoder hypergeometric
0.200). Threshold 0.7, chosen from that table before any game: at public 7 it flags 46% of seats holding a card, with
precision 0.85 (P(true VP >= 8) among flagged seats; the 0.5 threshold flags 70% at 0.75, close to #460's blanket
"7 public + any card" rule, which FAILED); unflagged seats hold a VP card 46% of the time.

    plugin:scripts.r20_closer_dc:make_r20_closer_seat:checkpoints/value-c01vm      (arm A)
    plugin:scripts.r20_closer_dc:make_r20_dc_seat:checkpoints/value-c01vm          (arm B)
    plugin:scripts.r20_closer_dc:make_r20_closer_dc_seat:checkpoints/value-c01vm   (arm C)
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from functools import lru_cache
import time

# Declared 2026-12-20 before any game of the combo screen.
CLOSER_VP = 7                 # closer: own true VP at or above this
CLOSER_PHASES = ('roll', 'actions', 'free_roads')
NODE_CAP = 2000               # closer: engine applications per search, then fall through
DEPTH = 12                    # closer: moves per plan (the memo and the cap bind first in practice)
WIN_POINTS = 10
THREAT_POINTS = 8             # denial: public points at or above this
THREAT_POINTS_HIDDEN = 7      # ... or exactly this with P(holds a VP card) >= THREAT_P_VP
THREAT_P_VP = 0.7
STOP_OFFERS_POINTS = 8        # stop8: no offers of ours at or above this many public points
AGE_BUCKETS = ((0, 2), (3, 5), (6, 9), (10, 14), (15, 10 ** 9))
AGE_VP_SHARE = (0.237, 0.396, 0.490, 0.540, 0.565)   # feature audit 2026-12-20, share of held cards that are VP
AGE_MULTIPLIERS = tuple((p / (1 - p)) / (AGE_VP_SHARE[0] / (1 - AGE_VP_SHARE[0])) for p in AGE_VP_SHARE)
CARDS = ('victory_point', 'knight', 'monopoly', 'year_of_plenty', 'road_building')   # encoder order
DECK = (5, 14, 2, 2, 2)
FLAGS = ('closer', 'denial', 'belief', 'stop8', 'dc')
ARMS = {'off': (), 'A': ('closer', 'denial', 'belief', 'stop8'), 'B': ('dc',),
        'C': ('closer', 'denial', 'belief', 'stop8', 'dc')}
TWO_NETS = 'R23'                    # Release 23: arm C plus the second value net (scripts/two_nets.py)
# two_nets.PAIRS: Release 23, and its candidates on other nets, which only play with look-ahead (scripts/lookahead.py)
NET_ARMS = (TWO_NETS, 'C03_ONE', 'C03_OPEN', 'C03_ALONE', 'C03_PAIR', 'C03_NO_U158', 'R23_NO_U158')
WITHOUT_P1 = ('C03_ALONE',)          # built without the placement net, which net_placement replaces
WITHOUT_U158 = ('C03_NO_U158', 'R23_NO_U158')      # built without u158; the playout network proposes (net_proposer)
ARMS.update(dict.fromkeys(NET_ARMS, ARMS['C']))
FACTORIES = {'make_r20_closer_seat': 'A', 'make_r20_dc_seat': 'B', 'make_r20_closer_dc_seat': 'C',
             'make_r23_seat': TWO_NETS}
STEM = 'checkpoints/value-c01vm'   # Release 20's value net (openhex_daemon.LADDER_VALUE_SWAP['r20'])
# Value nets each arm's arena seat may serve. Arm C is Release 21's seat; c02v is its value-net challenger
# (experiments/c02v-gs-confirm.json). Every stem must also be pinned in value_swap_seat.PINS_V3.
SEAT_STEMS = {'A': (STEM,), 'B': (STEM,), 'C': (STEM, 'checkpoints/value-c02v'),
              TWO_NETS: ('checkpoints/value-c02v',), 'C03_ONE': ('checkpoints/value-c03n',),
              'C03_OPEN': ('checkpoints/value-c03o',), 'C03_ALONE': ('checkpoints/value-c03o',),
              'C03_PAIR': ('checkpoints/value-c03v',), 'C03_NO_U158': ('checkpoints/value-c03n',),
              'R23_NO_U158': ('checkpoints/value-c02v',)}
IDENTITY = 'r20-closer-dc-v1'


def _key(r) -> str:
    return getattr(r, 'value', r)


# ------------------------------------------------------------------------------------------- public card belief
def unseen_pool(view) -> tuple:
    """Unseen development cards per ``CARDS`` type: the deck minus our own held cards minus every publicly played
    card (knights from the public knight counts, the rest from ``play_development`` events)."""
    own = [0] * 5
    for card in view.players[view.seat].development or ():
        own[CARDS.index(card)] += 1
    played = [0] * 5
    played[1] = sum(p.knights for p in view.players)
    for event in view.events:
        action = event.get('action') or {}
        if action.get('type') == 'play_development' and action.get('card') in CARDS[2:]:
            played[CARDS.index(action['card'])] += 1
    return tuple(max(d - o - p, 0) for d, o, p in zip(DECK, own, played))


def held_ages(view) -> dict:
    """{opponent seat: [age of each held card, oldest first]} from public history: purchases (``buy_development``,
    the type never read) aged by the holder's completed turns (``end_turn``), plays removing the oldest card (FIFO).
    The list always has the seat's public held count: cards the history does not show are age 0, surplus history
    drops its oldest entries."""
    turns = [0] * 4
    bought = [[] for _ in range(4)]   # holder's completed-turn count at purchase
    for event in view.events:
        action = event.get('action') or {}
        kind, s = action.get('type'), event.get('seat')
        if s is None or not 0 <= s < 4:
            continue
        if kind == 'buy_development':
            bought[s].append(turns[s])
        elif kind == 'play_development' and bought[s]:
            bought[s].pop(0)
        elif kind == 'end_turn':
            turns[s] += 1
    out = {}
    for s, p in enumerate(view.players):
        if s == view.seat:
            continue
        ages = [turns[s] - t for t in bought[s]]
        h = p.development_count
        ages = ages[-h:] if h else []
        out[s] = ages + [0] * (h - len(ages))
    return out


def age_multiplier(age: int) -> float:
    return next(m for (lo, hi), m in zip(AGE_BUCKETS, AGE_MULTIPLIERS) if lo <= age <= hi)


def card_vp_probability(q: float, age: int) -> float:
    """P(a held card of this age is a victory point) given the pool's VP share ``q`` (odds-scaled, see module doc)."""
    if q <= 0:
        return 0.0
    if q >= 1:
        return 1.0
    odds = q / (1 - q) * age_multiplier(age)
    return odds / (1 + odds)


def expected_cards(view, seat, pool=None, ages=None) -> tuple:
    """(expected held cards of ``seat`` per ``CARDS`` type, P(holds >= 1 victory point)) from public information."""
    pool = unseen_pool(view) if pool is None else pool
    ages = held_ages(view)[seat] if ages is None else ages
    total = sum(pool)
    q = pool[0] / total if total else 0.0
    rest = sum(pool[1:])
    shares = [n / rest if rest else 0.0 for n in pool[1:]]
    expected = [0.0] * 5
    none = 1.0
    for age in ages:
        p = card_vp_probability(q, age)
        expected[0] += p
        for i, share in enumerate(shares, start=1):
            expected[i] += (1 - p) * share
        none *= 1 - p
    return tuple(expected), (1.0 - none if ages else 0.0)


def p_holds_vp(view, seat) -> float:
    return expected_cards(view, seat)[1]


def threat(view, seat) -> bool:
    """Denial's trigger on public information only (see module doc)."""
    p = view.players[seat].public_points
    return p >= THREAT_POINTS or (p == THREAT_POINTS_HIDDEN and view.players[seat].development_count > 0
                                  and p_holds_vp(view, seat) >= THREAT_P_VP)


def threats(view, seat) -> frozenset:
    return frozenset(s for s in range(len(view.players)) if s != seat and threat(view, s))


# ------------------------------------------------------------------------------------------- belief-filled rows
def _encoding_v3():
    from scripts.value_swap_seat import _v3
    _v3()   # puts scripts/ on sys.path, where tiles_value_v3 imports encoding_v3 from
    import encoding_v3
    return encoding_v3


def fill_rows(rows, ctx, expected, p_vp):
    """Encoder-v3 rows of [n, 1324] encoder-v2 rows encoded from an opponent's perspective, with that opponent's
    own-card columns set to ``expected`` (per ``CARDS`` type) and every v3 belief column that reads them recomputed
    with the unrounded values (``encoding_v3.extend`` rounds own-card counts)."""
    import numpy as np
    ev3 = _encoding_v3()
    x = np.array(rows, dtype=np.float64)
    e = np.asarray(expected, dtype=np.float64)
    x[:, ev3.G0:ev3.G0 + 5] = e[None, :]
    out = ev3.extend(x, ctx)
    n = len(x)
    pcols = ev3.P0 + np.arange(4) * 27
    dev_counts = np.rint(x[:, pcols + 8] * 25)
    knights = np.rint(x[:, pcols + 7] * 14)
    played = np.broadcast_to(np.asarray(ctx.played, dtype=np.float64), (n, 4, 3))
    deck = np.asarray(ev3.DECK, dtype=np.float64)
    own = np.broadcast_to(e, (n, 5))
    pool = np.empty((n, 5))
    pool[:, 0] = deck[0] - own[:, 0]
    pool[:, 1] = deck[1] - own[:, 1] - knights.sum(1)
    pool[:, 2:5] = deck[2:5][None, :] - own[:, 2:5] - played.sum(1)
    pool = np.clip(pool, 0, None)
    held = np.empty((n, 4, 5))
    held[:, 0, :] = own
    held[:, 1:, :] = dev_counts[:, 1:, None] * ev3.belief_share(pool)[:, None, :]
    px = out[:, ev3.XP0:ev3.XG0].reshape(n, 4, ev3.PX)
    px[:, :, ev3.P_HELD:ev3.P_HELD + 5] = held / deck
    px[:, 0, ev3.P_VP] = p_vp
    px[:, 1:, ev3.P_VP] = ev3.p_any_vp(pool, dev_counts[:, 1:])
    g = out[:, ev3.XG0:ev3.WIDTH]
    g[:, ev3.G_POOL:ev3.G_POOL + 5] = pool / deck[None, :]
    g[:, ev3.G_PLAYABLE:ev3.G_PLAYABLE + 4] = np.clip(own[:, 1:5] - np.asarray(ctx.bought, dtype=np.float64)[None, 1:5],
                                                     0, None)
    return out


class BeliefRows:
    """``encoding_v3.V3Rows(view, seat)`` for an opponent ``seat``, with its development cards belief-filled."""

    def __init__(self, view, seat):
        self.base = _encoding_v3().V3Rows(view, seat)
        self.ctx = self.base.ctx
        self.expected, self.p_vp = expected_cards(view, seat)

    def __call__(self, rows):
        return fill_rows(rows, self.ctx, self.expected, self.p_vp)


@lru_cache(maxsize=4)
def belief_net_class(base):
    """``tiles_value_v3.V3ServingNet`` (``base``) whose ``seat_rows`` belief-fills an opponent's rows."""

    class BeliefServingNet(base):
        belief_rows = 0   # opponent-perspective row batches filled (diagnostic)

        @contextmanager
        def seat_rows(self, seat: int):
            if self.view is None:
                raise RuntimeError('V3ServingNet.seat_rows before a decision bound its context')
            if seat == self.view.seat:
                with super().seat_rows(seat) as net:
                    yield net
                return
            rows = self.rows
            self.rows = BeliefRows(self.view, seat)
            self.belief_rows += 1
            try:
                yield self
            finally:
                self.rows = rows

    return BeliefServingNet


# ------------------------------------------------------------------------------------------- closer
def true_vp(view, seat) -> int:
    p = view.players[seat]
    return p.public_points + sum(card == 'victory_point' for card in p.development or ())


def monopoly_lower_bounds(view) -> list:
    """Per seat and resource, the fewest cards public history proves the seat holds: every public ``resource_deltas``
    applied exactly (floored at 0), every card that leaves a hand unseen (a steal or a discard without deltas) taken
    from every resource (floored at 0), each capped by the public hand size. Our own seat is exact. The ladder's
    fallback snapshot (``openhex_hands``, tools/openhex/state.py) carries hand-size estimates, not history: it proves
    nothing. The arena's strict counted seats never see it."""
    from catan_ai.engine import RESOURCES
    low = [{r: 0 for r in RESOURCES} for _ in range(4)]
    for event in view.events:
        deltas = event.get('resource_deltas')
        action = event.get('action') or {}
        if action.get('type') == 'openhex_hands':
            deltas = None
        if deltas is not None:
            for hand, delta in zip(low, deltas):
                for r in RESOURCES:
                    hand[r] = max(0, hand[r] + delta.get(r.value, 0))
        elif action.get('type') in ('steal', 'discard'):
            source = action.get('victim') if action['type'] == 'steal' else event.get('seat')
            if source is not None and 0 <= source < 4:
                for r in RESOURCES:
                    low[source][r] = max(0, low[source][r] - 1)
        counts = event.get('counts')
        if counts:
            for hand, count in zip(low, counts):
                for r in RESOURCES:
                    hand[r] = min(hand[r], count)
    for s, p in enumerate(view.players):
        if s == view.seat:
            low[s] = dict(p.resources)
        else:
            for r in RESOURCES:
                low[s][r] = min(low[s][r], p.resource_count)
    return low


def _playable(view, seat, card) -> bool:
    p = view.players[seat]
    return (not view.played_development
            and any(c == card and t < view.turn for c, t in zip(p.development or (), p.development_turns or ())))


def gain_bound(view, seat) -> int:
    """An upper bound on the VP our turn can still add (admissible: no win is pruned). Cards: our hand plus the most
    one development play can add (Year of Plenty 2, Monopoly every opponent card). Builds: every 4 cards at most one
    VP, within piece limits. Longest Road +2 if not ours and our road count plus affordable roads (2 cards each, +2
    with Road Building) reaches 5 (a road adds at most one road to the longest road). Largest Army +2 if a playable
    knight would give us more than the holder's count and at least 3."""
    me = view.players[seat]
    cards = sum(me.resources.values())
    extra = 0
    if _playable(view, seat, 'year_of_plenty'):
        extra = 2
    if _playable(view, seat, 'monopoly'):
        extra = max(extra, sum(p.resource_count for s, p in enumerate(view.players) if s != seat))
    budget = cards + extra
    pieces = (5 - len(me.settlements)) + (4 - len(me.cities))
    gain = min(budget // 4, pieces)
    if view.longest_road_holder != seat and len(me.roads) < 15:
        roads = budget // 2 + (2 if _playable(view, seat, 'road_building') else 0)
        if len(me.roads) + roads >= 5:
            gain += 2
    if view.largest_army_holder != seat and _playable(view, seat, 'knight'):
        holder = view.largest_army_holder
        need = 3 if holder is None else max(3, view.players[holder].knights + 1)
        if me.knights + 1 >= need:
            gain += 2
    return gain


def _apply(game, seat, action):
    """The search's only engine application (one per node; tests count them through this hook)."""
    game.apply(seat, action)


def closer_plan(view, seat, node_cap: int = NODE_CAP, depth: int = DEPTH) -> tuple:
    """(plan, nodes, status): an own-turn winning move sequence from ``view`` (empty when none), the engine
    applications spent, and 'off' (not triggered), 'bound' (cannot reach 10), 'win', 'none' or 'cap'."""
    from catan_ai.chain_planner import bank_floor, supported
    from catan_ai.engine import COSTS, RESOURCES, Resource
    from catan_ai.tactical import public_projection

    if view.phase not in CLOSER_PHASES or view.seat != seat or true_vp(view, seat) < CLOSER_VP:
        return [], 0, 'off'
    if true_vp(view, seat) + gain_bound(view, seat) < WIN_POINTS:
        return [], 0, 'bound'
    root = public_projection(view)
    root.robber_tile = view.robber_tile
    mono = _playable(view, seat, 'monopoly')
    low = None
    if mono:
        low = monopoly_lower_bounds(view)
        for s, player in enumerate(root.players):
            if s != seat:
                player.resources = {r: low[s][r] for r in RESOURCES}
    priority = {'build_city': 0, 'build_settlement': 1, 'play_development': 2, 'bank_trade': 3, 'build_road': 4}
    nodes = 0
    capped = False
    seen = {}

    def allowed(action, floor):
        if action['type'] == 'play_development':
            card = action['card']
            if card == 'knight':
                return True
            if card == 'monopoly':
                r = Resource(action['resource'])
                return low is not None and sum(low[s][r] for s in range(4) if s != seat) > 0
        return supported(action, floor)

    def order(game, action):
        usefulness = 0
        if action['type'] == 'bank_trade':
            hand = game.players[seat].resources
            give, receive = Resource(action['give']), Resource(action['receive'])
            usefulness = max(weight * int(hand[receive] < cost.get(receive, 0))
                             * int(hand[give] - game.trade_rate(seat, give) >= cost.get(give, 0))
                             for weight, cost in ((2, COSTS['city']), (1, COSTS['settlement'])))
        return priority.get(action['type'], 9), -usefulness

    def visit(game, actions, floor, path):
        nonlocal nodes, capped
        for action in sorted(actions, key=lambda a: order(game, a)):
            if action['type'] in ('buy_development', 'offer_trade', 'end_turn', 'roll') or not allowed(action, floor):
                continue
            if nodes >= node_cap:
                capped = True
                return []
            nodes += 1
            child = game.clone()
            _apply(child, seat, action)
            plan = path + [action]
            if child.winner == seat:
                return plan
            if action['type'] == 'play_development' and action['card'] == 'knight':
                continue   # a knight short of the win: never expanded (no robber-move or steal dependency)
            if len(plan) >= depth or child.phase not in ('actions', 'free_roads'):
                continue
            p = child.players[seat]
            remaining = {r: floor[r] + game.players[seat].resources[r] - p.resources[r] for r in floor}
            key = (tuple(p.resources.values()), frozenset(p.roads), frozenset(p.settlements),
                   frozenset(p.cities), tuple(p.development), p.knights, child.phase,
                   child.free_roads, child.played_development, tuple(remaining.values()))
            if seen.get(key, depth + 1) <= len(plan):
                continue
            seen[key] = len(plan)
            result = visit(child, child.legal_actions(seat), remaining, plan)
            if result or capped:
                return result
        return []

    plan = visit(root, [dict(a) for a in view.actions], bank_floor(view), [])
    return plan, nodes, ('win' if plan else 'cap' if capped else 'none')


# ------------------------------------------------------------------------------------------- TO offers without threats
def ranked_excluding(planner, view, seat, excluded):
    """``vpto_perf_v3.ranked`` with the seats ``excluded`` removed from the candidate recipients (same batches,
    rows and ranking otherwise; ``excluded`` empty is ``ranked`` exactly)."""
    from scripts.value_heuristics_r16 import TO_MARGIN
    from scripts.vpto_perf_v3 import _sigmoid, candidates, offer_batches

    net = planner.net
    world = planner._world(view)
    cands = [c for c in candidates(planner, world, seat) if c[2] not in excluded]
    if not cands:
        return []

    def extend_for(s, rows):
        with net.seat_rows(s):
            return net.rows(rows)

    probs = {}
    for s, rows in offer_batches(world, seat, cands, extend_for):
        probs[s] = [_sigmoid(float(x)) for x in net.inner.logits(rows)]
    base_us = probs[seat][0]
    best, order = {}, []
    k = dict.fromkeys(probs, 0)
    for give, get, rec in cands:
        k[seat] += 1
        k[rec] += 1
        ours = probs[seat][k[seat]] - base_us
        theirs = probs[rec][k[rec]] - probs[rec][0]
        key = (tuple(sorted((r.value, n) for r, n in give.items())), get.value)
        if key not in best:
            order.append(key)
            best[key] = None
        if ours > TO_MARGIN and theirs <= ours and (best[key] is None or ours > best[key][0]):
            best[key] = (ours, {'type': 'offer_trade', 'recipient': rec,
                                'give': {r.value: n for r, n in give.items()}, 'receive': {get.value: 1}})
    out = [best[key] for key in order if best[key] is not None]
    out.sort(key=lambda t: -t[0])
    return out


# ------------------------------------------------------------------------------------------- mixin
class CloserDCMixin:
    """In front of the fast v3 planner class; ``CD_FLAGS`` empty is the fast seat move for move."""

    CD_FLAGS: frozenset = frozenset()

    def _cd_state(self):
        if not hasattr(self, 'cd_stats'):
            self.cd_stats = {
                'decisions': 0,
                'closer_checks': 0, 'closer_bound': 0, 'closer_none': 0, 'closer_cap': 0, 'closer_win': 0,
                'closer_acts': 0, 'closer_follow': 0, 'closer_nodes_max': 0, 'closer_ms': [],
                'denial_threat_answers': 0, 'denial_rejects': 0, 'denial_offer_calls': 0, 'denial_partner_gates': 0,
                'denial_guard': 0, 'stop8_calls': 0, 'stop8_suppressed': 0, 'stop8_offers': 0, 'stop8_guard': 0,
                'dc_decisions': 0, 'dc_flips': 0, 'dc_ms': [], 'belief_batches': 0}
            self._cd_plan = None
            self._cd_threats = frozenset()
            self._cd_discard = None
        return self.cd_stats

    def admission_identity(self):
        flags = [f for f in FLAGS if f in self.CD_FLAGS]
        return {**super().admission_identity(), 'closer_dc': f'{IDENTITY}: {"+".join(flags)}' if flags else 'off'}

    # --------------------------------------------------------------------------------------- offers
    def ranked_offers(self, view, seat):
        flags = self.CD_FLAGS
        if 'stop8' not in flags and 'denial' not in flags:
            return super().ranked_offers(view, seat)
        stats = self._cd_state()
        if 'stop8' in flags and view.players[seat].public_points >= STOP_OFFERS_POINTS:
            stats['stop8_calls'] += 1
            offers = super().ranked_offers(view, seat)   # descriptive count only; never offered
            stats['stop8_suppressed'] += bool(offers)
            stats['stop8_offers'] += len(offers)
            return []
        if 'denial' in flags:
            excluded = threats(view, seat)
            if excluded:
                stats['denial_offer_calls'] += 1
                return ranked_excluding(self, view, seat, excluded)
        return super().ranked_offers(view, seat)

    def offer_partners(self, offer):
        """Seats our offer may be confirmed with (``tools/openhex/decide.Bridge``): None (the client default) unless
        denial is on and some opponent was a threat at the decision that made the offer."""
        if 'denial' not in self.CD_FLAGS or not isinstance(offer, dict) or offer.get('type') != 'offer_trade':
            return None
        self._cd_state()
        if not self._cd_threats:
            return None
        self.cd_stats['denial_partner_gates'] += 1
        return [s for s in range(4) if s != self._cd_seat and s not in self._cd_threats]

    # --------------------------------------------------------------------------------------- closer
    def _closer(self, view, seat):
        stats = self.cd_stats
        t0 = time.perf_counter()
        plan, nodes, status = closer_plan(view, seat)
        if status == 'off':
            return None
        stats['closer_checks'] += 1
        stats['closer_' + status] += 1
        stats['closer_nodes_max'] = max(stats['closer_nodes_max'], nodes)
        stats['closer_ms'].append(round(1000 * (time.perf_counter() - t0), 3))
        legal = [dict(a) for a in view.actions]
        if plan and plan[0] in legal:
            stats['closer_acts'] += 1
            self._cd_plan = (view.turn, [dict(a) for a in plan[1:]])
        else:
            cached = self._cd_plan
            if not (cached and cached[0] == view.turn and cached[1] and cached[1][0] in legal):
                return None
            stats['closer_follow'] += 1
            plan = cached[1]
            self._cd_plan = (view.turn, [dict(a) for a in plan[1:]])
        if hasattr(self, '_dev_plan'):
            self._dev_plan = None   # a D2 plan of this turn no longer applies
        return dict(plan[0])

    # --------------------------------------------------------------------------------------- choice
    def choose(self, view, seat):
        flags = self.CD_FLAGS
        if not flags:
            return super().choose(view, seat)
        stats = self._cd_state()
        stats['decisions'] += 1
        phase = view.phase
        if 'closer' in flags and phase in CLOSER_PHASES:
            action = self._closer(view, seat)
            if action is not None:
                return action
        if phase == 'trade_response':
            served = super().choose(view, seat)
            if 'denial' not in flags or view.trade_offer is None:
                return served
            from scripts.trade_answers_r15 import answer_options
            options = answer_options(view)
            if options is None or not threat(view, view.trade_offer['owner']):
                return served
            stats['denial_threat_answers'] += 1
            stats['denial_rejects'] += served == options[0]
            return dict(options[1])
        if phase == 'discard':
            served = super().choose(view, seat)
            if 'dc' not in flags or view.discard_remaining.get(seat, 0) <= 0:
                return served
            from scripts.value_heuristics_r16 import _reachable, dc_action, dc_target
            t0 = time.perf_counter()
            cached = self._cd_discard
            if cached is None or cached[0] != (view.turn, seat) or not _reachable(view, seat, cached[1]):
                self._cd_discard = cached = ((view.turn, seat), dc_target(self, view, seat)[0])
            action = dc_action(view, seat, cached[1])
            if action is None or action not in view.actions:
                return served
            stats['dc_decisions'] += 1
            stats['dc_flips'] += action != served
            stats['dc_ms'].append(round(1000 * (time.perf_counter() - t0), 3))
            return action
        if phase == 'actions':
            self._cd_seat = seat
            self._cd_threats = threats(view, seat) if 'denial' in flags else frozenset()
        action = super().choose(view, seat)
        if action.get('type') == 'offer_trade':   # never expected: every offer path goes through ranked_offers
            if 'stop8' in flags and view.players[seat].public_points >= STOP_OFFERS_POINTS:
                stats['stop8_guard'] += 1
            if 'denial' in flags and action.get('recipient') in self._cd_threats:
                stats['denial_guard'] += 1
        return action

    def cd_diagnostics(self) -> dict:
        stats = dict(self._cd_state())
        stats['belief_batches'] = getattr(self.net, 'belief_rows', 0)
        stats.update(getattr(self, 'robber_stats', {}))
        return stats


@lru_cache(maxsize=16)
def flags_class(base, arm: str):
    if arm not in ARMS:
        raise ValueError(f'unknown closer/dc arm {arm!r}; one of {sorted(ARMS)}')
    from scripts.vpto_perf_picker import LazyPicker
    if not issubclass(base, LazyPicker):
        raise TypeError('the closer/dc flags wrap the fast (lazy picker) v3 planner')
    return type(f'CloserDC_{arm}_VPTOv3', (CloserDCMixin, base), {'CD_FLAGS': frozenset(ARMS[arm])})


def make_closer_planner(arg, rng, dtype=None, arm: str = 'off'):
    """``vpto_perf_v3.make_fast_planner(arg, rng, dtype)`` (same build, attestation and global kernel) with the arm's
    flags in front; ``belief`` also recomposes the bound v3 serving net (``belief_net_class``)."""
    from scripts.vpto_perf_v3 import make_fast_planner
    from scripts.vpto_trade_rules import rebind_choose
    if arm not in ARMS:
        raise ValueError(f'unknown closer/dc arm {arm!r}')
    if arm in NET_ARMS:
        from scripts import two_nets
        two_nets.check_pair(arg, arm)   # both nets' files, before either is loaded
    from scripts.net_placement import attach, without_p1
    without_u158 = nullcontext
    if arm in WITHOUT_U158:
        from scripts import net_proposer
        without_u158 = net_proposer.without_u158
    with without_p1() if arm in WITHOUT_P1 else nullcontext(), without_u158():
        bot = make_fast_planner(arg, rng) if dtype is None else make_fast_planner(arg, rng, dtype)
    if arm in WITHOUT_U158:
        net_proposer.attach(bot)
    bot.__class__ = flags_class(type(bot), arm)
    rebind_choose(bot)
    if 'belief' in ARMS[arm]:
        bot.net.__class__ = belief_net_class(type(bot.net))
    if arm in NET_ARMS:
        two_nets.attach(bot, attested=dtype is None, arm=arm)
    if arm in WITHOUT_P1:
        attach(bot)
    bot._cd_state()
    return bot


def play(stem: str, seed: int, dtype: str, arm: str, seats=None, record=None):
    """One seeded native self-play game of four seats (``arm`` at ``seats``, default all four; the others are the
    stock fast seat): (action-trace sha256, bots). Every move goes through ``Game.apply`` (engine legality).
    ``record(seat, seconds)`` receives each decision's think time."""
    import hashlib
    import json
    import random

    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    seats = range(4) if seats is None else seats
    game = Game.new([f'value-swap-{i}' for i in range(4)], seed)
    bots = [make_closer_planner(stem, random.Random(seed * 17 + i + 1), dtype, arm if i in seats else 'off')
            for i in range(4)]
    digest = hashlib.sha256()
    while game.winner is None and game.turn < 1000:
        seat = game.current
        obs = Observation.for_policy(game, seat, bots[seat])
        t0 = time.perf_counter()
        action = bots[seat].choose(obs, seat)
        if record is not None:
            record(seat, time.perf_counter() - t0)
        digest.update(json.dumps([seat, action], sort_keys=True).encode())
        game.apply(seat, action)
    digest.update(json.dumps([game.winner, game.turn]).encode())
    return digest.hexdigest(), bots


def traces(stem: str, seed: int, games: int, dtype: str, arm: str) -> list[str]:
    """``vpto_perf_v3.traces`` for this seat itself (``openhex_arena.bind_tiles`` qualification)."""
    return [play(stem, s, dtype, arm)[0] for s in range(seed, seed + games)]


def _seat(arm, *, client, color, seed, arg, counting=True):
    import random

    from tools.openhex.decide_counted import R14_POLICY, policy_seat

    if arg not in SEAT_STEMS[arm]:
        raise ValueError(f'the closer/dc arm {arm} seat serves {SEAT_STEMS[arm]} only, not {arg!r}')
    make_closer_planner(arg, random.Random(0), arm=arm)   # fail closed at seat construction
    made = []

    def factory(derived_seed):
        bot = make_closer_planner(arg, random.Random(derived_seed), arm=arm)
        made.append(bot)
        return bot

    driver = policy_seat(R14_POLICY, client=client, color=color, seed=seed, counting=counting, factory=factory)
    bridge = driver.bridge
    end = bridge.end_game

    def end_game(game_id):
        # Descriptive per-game counters, sealed in the receipt row's diagnostics of our seat (never gating).
        diagnostics = getattr(bridge, 'diagnostics', None)
        if diagnostics is not None:
            for bot in made:
                diagnostics.append({'decision': 'closer_dc', 'closer_dc': {'arm': arm, **bot.cd_diagnostics()}})
        made.clear()
        return end(game_id)

    bridge.end_game = end_game
    return driver


def make_r20_closer_seat(*, client, color, seed, arg, counting: bool = True):
    """Arena plugin factory, arm A: closer + denial + belief-filled opponent cards + stop8 (same counted bridge, seat
    seed and derived seeds as the fast seat)."""
    return _seat('A', client=client, color=color, seed=seed, arg=arg, counting=counting)


def make_r20_dc_seat(*, client, color, seed, arg, counting: bool = True):
    """Arena plugin factory, arm B: value-net discards (``value_heuristics_r16`` arm dc) on Release 20."""
    return _seat('B', client=client, color=color, seed=seed, arg=arg, counting=counting)


def make_r20_closer_dc_seat(*, client, color, seed, arg, counting: bool = True):
    """Arena plugin factory, arm C: A + B."""
    return _seat('C', client=client, color=color, seed=seed, arg=arg, counting=counting)


def make_r23_seat(*, client, color, seed, arg, counting: bool = True):
    """Arena plugin factory, Release 23: arm C with the turn net for offers, replies and the robber after a 7."""
    return _seat(TWO_NETS, client=client, color=color, seed=seed, arg=arg, counting=counting)
