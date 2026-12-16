"""Opt-in value-net heuristics for the Release 16 candidate (Release 15 + value-net trade answers). Arena candidates only.

Release 16 is ``value_swap_seat.make_r15_ta_value_seat`` on t15c: the Release 15 planner with
``trade_answers_r15.TradeAnswerMixin`` (arm 'value') in front. ``ValueHeuristicMixin`` is composed in front of that
built planner's class (``vh_class``); no pinned file is edited. With ``VH`` None it is Release 16 move for move.
Release 16's own ``choose`` always runs first, so planner state (D2 plan following, offer bookkeeping, RNG) evolves as
in Release 16; only the returned action can differ, and only at the decisions an arm owns.

Each arm replaces one hand-written heuristic with a t15c value-net comparison in the pattern of the #460 value arm
(``trade_answers_r15.value_answer``): on the seat's card-counted world (``self._world(view)``: public board, our exact
hand, opponents' hands estimated from public history, their development cards as placeholders) build the candidate
afterstates, encode each with the seat-relative ``encode_world`` (reads only that world: no hidden state) from the
seats the rule names, and score every row in one batch with the planner's own value net. P(win) = sigmoid(logit).
Declared 2026-12-15, before any game of experiments/value-heuristics-probe-r16-v1.json or value-heuristics-r16-dev.json:

* ``to`` (trade offers; replaces ``openhex_tuned.OpenHexTunedPlanner.ranked_offers``' scoring and filter). The
  generator, the 3-per-turn cap, the per-turn de-duplication and the end-of-turn timing (``_end_of_turn_offer``) are
  Release 16's. Candidates are the served shapes (``_gives`` x every resource not given: 1:1, 2:1, 1+1:1) and, for each,
  every other seat whose counted hand holds the requested card (the served feasibility filter; the served
  ``LEADER_POINTS`` recipient filter is dropped, the two-sided test replaces it). For each (shape, recipient) the accept
  world moves our ``give`` to the recipient and one requested card to us. A pair qualifies iff
  ``our_gain > TO_MARGIN`` (0) and ``recipient_gain <= our_gain``, gains being P(win) after - before from that seat.
  Each shape names the qualifying recipient with the largest ``our_gain`` (ties: lower seat); shapes are ranked by
  that ``our_gain`` (ties: generator order). No acceptance-probability weighting (declared: not needed to rank).
* ``rb`` (robber move and steal; replaces ``UnifiedPlanner._best_robber`` / ``_robber_value`` / ``_steal_value``). At
  every ``move_robber`` / ``steal`` decision Release 16 does not take from a D2 knight plan it is following, each
  legal tile x victim (a tile without a victim: the move alone) gives post-move, post-steal worlds, the steal expected
  over the victim's counted hand (weight n_r / total, as ``_steal_value``). Every world is scored from all four seats.
  Combination rule: maximize ``E[P_us] - max_{o != us} E[P_o]`` (ties: lower tile, then lower victim). At the steal
  step the same rule picks among the legal victims on the robber's tile. Not changed: D2's knight plans
  (``devcard_planner._knight_plans`` already score [knight, move, steal] with t15c from our seat over the served
  robber score's best ``KNIGHT_TILES`` tiles and are followed step by step) and the pre-roll knight gate.
* ``dc`` (discard on a 7; replaces the one-card-at-a-time fitted-score discard in ``UnifiedPlanner.choose``). At the
  first discard step enumerate every multiset of ``view.discard_remaining[seat]`` cards from our hand; if there are
  more than ``DC_CAP`` (500), keep the ``DC_CAP`` best by the served fitted score of the kept hand
  (``_eval_plan_node``; ties: enumeration order). Score each kept hand's world from our seat; the target is the max
  P(win) (ties: enumeration order, lexicographic in ``RESOURCES``). Each step discards the first resource (``RESOURCES``
  order) still above the target. Because the encoder reads hands, not the discard debt, recomputing at a later step
  returns the same target; the per-turn cache only saves the work.
* ``to_dc`` (stacked, declared 2026-12-15 for experiments/r17-dc.json before any game): arms ``to`` and ``dc`` together,
  each exactly as above and nothing else. ``to`` lives in ``ranked_offers`` and ``dc`` only at our discard steps, so
  at every decision other than a discard the seat is the ``to`` seat (Release 17 candidate) move for move.
* ``tp`` (partner choice) is NOT implemented: the confirmation partner is chosen in the pinned OpenHex client
  (``tools/openhex/client.SeatDriver._offer``: the named recipient if it accepted, else the first accepting seat; a
  policy can only restrict the set through ``offer_partners``). Stopped per the task (no pinned edit).
"""
from __future__ import annotations

import math
import time

# Declared 2026-12-15 before any probe or screen game.
TO_MARGIN = 0.0      # to: offer only if our_gain > TO_MARGIN and recipient_gain <= our_gain
DC_CAP = 500         # dc: at most this many discard sets scored (best by the served fitted score when more)
ARMS = ('to', 'rb', 'dc')
COMBOS = {'to_dc': ('to', 'dc')}   # stacked arms (one base each); every component rule unchanged
DROPPED = {'tp': 'partner choice lives in the pinned tools/openhex/client.py (SeatDriver._offer)'}
RULES = {
    'to': f'offer iff our_gain>{TO_MARGIN} and recipient_gain<=our_gain; recipient argmax our_gain; rank by our_gain',
    'rb': 'argmax E[P_us] - max_opp E[P_opp] over tile x victim, steal expected over counted hand; D2 knights kept',
    'dc': f'argmax P_us over discard sets (cap {DC_CAP} by served fitted score); first resource above target',
}


def arms_of(vh: str | None) -> tuple:
    """The single arms ``vh`` turns on: () when off, the components of a stacked combo, else (vh,)."""
    return () if vh is None else COMBOS.get(vh, (vh,))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def probs(planner, pairs):
    """P(win) of each (world, seat) pair: seat-relative encodings, one batch through the planner's value net."""
    from catan_ai.encoding import encode_world
    if not pairs:
        return []
    return [_sigmoid(x) for x in planner._logits([encode_world(w, s) for w, s in pairs])]


# ----------------------------------------------------------------------------------------------- to: offers
def to_ranked(planner, view, seat):
    """[(our_gain, offer)] best first: the ``to`` arm's replacement of ``ranked_offers`` (pure)."""
    from catan_ai.engine import RESOURCES
    game = planner._world(view)
    n = len(game.players)
    hand = game.players[seat].resources
    cands = []
    for give in planner._gives(hand):
        for get in RESOURCES:
            if get in give:
                continue
            for rec in range(n):
                if rec == seat or game.players[rec].resources[get] < 1:
                    continue
                child = game.clone()
                me, other = child.players[seat].resources, child.players[rec].resources
                for r, k in give.items():
                    me[r] -= k
                    other[r] += k
                me[get] += 1
                other[get] -= 1
                cands.append((give, get, rec, child))
    recs = sorted({c[2] for c in cands})
    pairs = [(game, seat)] + [(game, r) for r in recs]
    for _, _, rec, child in cands:
        pairs += [(child, seat), (child, rec)]
    p = probs(planner, pairs)
    base_us, base_rec = (p[0], dict(zip(recs, p[1:1 + len(recs)]))) if p else (None, {})
    best = {}
    order = []
    for i, (give, get, rec, _) in enumerate(cands):
        ours = p[1 + len(recs) + 2 * i] - base_us
        theirs = p[2 + len(recs) + 2 * i] - base_rec[rec]
        key = (tuple(sorted((r.value, k) for r, k in give.items())), get.value)
        if key not in best:
            order.append(key)
            best[key] = None
        if ours > TO_MARGIN and theirs <= ours and (best[key] is None or ours > best[key][0]):
            best[key] = (ours, {'type': 'offer_trade', 'recipient': rec,
                                'give': {r.value: k for r, k in give.items()}, 'receive': {get.value: 1}})
    out = [best[k] for k in order if best[k] is not None]
    out.sort(key=lambda t: -t[0])
    return out


# ----------------------------------------------------------------------------------------------- rb: robber
def _steal_worlds(world, seat, victim):
    """[(weight, world)] after ``seat`` steals one card from ``victim``'s counted hand (unchanged if it is empty)."""
    hand = world.players[victim].resources
    total = sum(n for n in hand.values() if n > 0)
    if total <= 0:
        return [(1.0, world)]
    out = []
    for r, n in hand.items():
        if n <= 0:
            continue
        child = world.clone()
        child.players[victim].resources[r] -= 1
        child.players[seat].resources[r] += 1
        out.append((n / total, child))
    return out


def rb_options(planner, view, seat):
    """{(tile, victim|None): score} for the decision in ``view`` (pure). Score = E[P_us] - max_opp E[P_opp]."""
    game = planner._world(view)
    n = len(game.players)
    options = []
    if view.phase == 'steal' or any(a['type'] == 'steal' for a in view.actions):
        tile = game.robber_tile
        for v in sorted({a['victim'] for a in view.actions if a['type'] == 'steal'}):
            options.append(((tile, v), _steal_worlds(game, seat, v)))
    else:
        for tile in sorted({a['tile'] for a in view.actions if a['type'] == 'move_robber'}):
            moved = game.clone()
            moved.robber_tile = tile
            victims = planner._victims(moved, seat, tile)
            if not victims:
                options.append(((tile, None), [(1.0, moved)]))
            for v in victims:
                options.append(((tile, v), _steal_worlds(moved, seat, v)))
    pairs = [(w, s) for _, worlds in options for _, w in worlds for s in range(n)]
    p = probs(planner, pairs)
    scores, i = {}, 0
    for key, worlds in options:
        e = [0.0] * n
        for weight, _ in worlds:
            for s in range(n):
                e[s] += weight * p[i]
                i += 1
        scores[key] = e[seat] - max(e[s] for s in range(n) if s != seat)
    return scores


def rb_choice(planner, view, seat):
    """The ``rb`` arm's action at a move_robber / steal decision (pure)."""
    scores = rb_options(planner, view, seat)
    best = None
    for key in sorted(scores, key=lambda k: (k[0], -1 if k[1] is None else k[1])):
        if best is None or scores[key] > scores[best]:
            best = key
    if any(a['type'] == 'steal' for a in view.actions):
        return next(dict(a) for a in view.actions if a['type'] == 'steal' and a['victim'] == best[1])
    return next(dict(a) for a in view.actions if a['type'] == 'move_robber' and a['tile'] == best[0])


# ----------------------------------------------------------------------------------------------- dc: discard
def _discard_sets(hand, k):
    """Every tuple d (per ``RESOURCES``) with 0 <= d_r <= hand_r and sum k, lexicographic."""
    out = []

    def rec(i, left, cur):
        if i == len(hand):
            if left == 0:
                out.append(tuple(cur))
            return
        rest = sum(hand[i + 1:])
        for d in range(max(0, left - rest), min(hand[i], left) + 1):
            cur.append(d)
            rec(i + 1, left - d, cur)
            cur.pop()
    rec(0, k, [])
    return out


def dc_target(planner, view, seat):
    """(kept hand per ``RESOURCES``, number of sets scored) for the discard decision in ``view`` (pure)."""
    from catan_ai.engine import RESOURCES
    game = planner._world(view)
    hand = tuple(game.players[seat].resources[r] for r in RESOURCES)
    k = view.discard_remaining.get(seat, 0)
    sets = _discard_sets(hand, k)
    if len(sets) > DC_CAP:
        planner._scoring = True
        try:
            node = planner._make_plan_node(game, seat)
            fitted = [planner._eval_plan_node(node, seat, *(h - d for h, d in zip(hand, s)), 0) for s in sets]
        finally:
            planner._scoring = False
        keep = sorted(range(len(sets)), key=lambda i: (-fitted[i], i))[:DC_CAP]
        sets = [sets[i] for i in sorted(keep)]
    worlds = []
    for s in sets:
        child = game.clone()
        child.players[seat].resources = {r: h - d for r, h, d in zip(RESOURCES, hand, s)}
        worlds.append((child, seat))
    p = probs(planner, worlds)
    best = max(range(len(sets)), key=lambda i: (p[i], -i))
    return tuple(h - d for h, d in zip(hand, sets[best])), len(sets)


def dc_action(view, seat, target):
    """The discard step toward ``target``: the first resource (``RESOURCES`` order) still above it."""
    from catan_ai.engine import RESOURCES
    hand = view.players[seat].resources
    for r, t in zip(RESOURCES, target):
        if hand[r] > t:
            return {'type': 'discard', 'resource': r.value}
    return None


def _reachable(view, seat, target):
    from catan_ai.engine import RESOURCES
    hand = [view.players[seat].resources[r] for r in RESOURCES]
    return (all(h >= t for h, t in zip(hand, target))
            and sum(hand) - sum(target) == view.discard_remaining.get(seat, 0))


# ----------------------------------------------------------------------------------------------- mixin
class ValueHeuristicMixin:
    """In front of the Release 16 planner class; ``VH`` None is the base planner action for action."""

    VH: str | None = None

    def _vh_state(self):
        if not hasattr(self, 'vh_stats'):
            self.vh_stats = {'decisions': 0, 'flips': 0, 'd2_kept': 0, 'offer_calls': 0, 'ms': []}
            self._vh_discard = None
        return self.vh_stats

    def admission_identity(self):
        ident = super().admission_identity()
        if self.VH in COMBOS:
            ident['value_heuristics'] = f'{self.VH}: ' + ' | '.join(f'{a}: {RULES[a]}' for a in COMBOS[self.VH])
        else:
            ident['value_heuristics'] = f'{self.VH}: {RULES[self.VH]}' if self.VH else 'off'
        return ident

    def ranked_offers(self, view, seat):
        if 'to' not in arms_of(self.VH):
            return super().ranked_offers(view, seat)
        stats = self._vh_state()
        t0 = time.perf_counter()
        out = to_ranked(self, view, seat)
        stats['offer_calls'] += 1
        stats['ms'].append(1000 * (time.perf_counter() - t0))
        return out

    def choose(self, view, seat):
        dev = getattr(self, 'dev_stats', None)
        followed = dev['d2_followed'] if dev else 0
        served = super().choose(view, seat)
        arms = arms_of(self.VH)
        if 'rb' not in arms and 'dc' not in arms:
            return served
        stats = self._vh_state()
        kinds = {a['type'] for a in view.actions}
        t0 = time.perf_counter()
        if 'rb' in arms and kinds & {'move_robber', 'steal'}:
            if dev and dev['d2_followed'] != followed:
                stats['d2_kept'] += 1
                return served
            action = rb_choice(self, view, seat)
        elif 'dc' in arms and 'discard' in kinds and view.discard_remaining.get(seat, 0) > 0:
            cached = self._vh_discard
            if cached is None or cached[0] != (view.turn, seat) or not _reachable(view, seat, cached[1]):
                self._vh_discard = cached = ((view.turn, seat), dc_target(self, view, seat)[0])
            action = dc_action(view, seat, cached[1])
            if action is None or action not in view.actions:
                return served
        else:
            return served
        stats['ms'].append(1000 * (time.perf_counter() - t0))
        stats['decisions'] += 1
        stats['flips'] += action != served
        return action


_CLASSES: dict = {}


def vh_class(base, arm: str | None):
    """``base`` with ``ValueHeuristicMixin`` in front (cached per base and arm)."""
    if arm is not None and arm not in ARMS and arm not in COMBOS:
        raise ValueError(f'unknown value-heuristic arm {arm!r}')
    key = (base, arm)
    if key not in _CLASSES:
        _CLASSES[key] = type(f'ValueHeuristic_{arm or "off"}_{base.__name__}', (ValueHeuristicMixin, base), {'VH': arm})
    return _CLASSES[key]


ENABLED = True   # tests switch the arms off to compare with Release 16 move for move


def attach(bot, arm: str):
    """Recompose a built Release 16 planner in place (constructor, RNG draws and weights untouched)."""
    bot.__class__ = vh_class(type(bot), arm if ENABLED else None)
    bot._vh_state()
    return bot
