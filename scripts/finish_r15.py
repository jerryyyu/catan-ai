"""Opt-in endgame finishing for the Release 15 candidate (``planner_hybrid_158k_d12_fin``). Arena candidate only.

Release 15 is Release 14 (``devcard_planner.make('D1+D2')`` over the pinned ``joint_rank.ServingPlanner``) with the
t15c value net (``scripts/value_swap_seat.make_planner(..., base=R14_BASE)``). ``FinishMixin`` is composed in front
of that planner's class (``finish_class``); no pinned file is edited. With ``FIN`` off it is Release 15 move for
move.

Two parts, both on information the seat is allowed to see:

* **Exact this-turn win** (own points incl. victory-point cards in hand >= ``EXACT_POINTS``, phases roll / actions /
  free_roads): a depth-first search over this turn's legal sequences of builds (city, settlement, road), bank and
  port trades, and development plays (knight, Road Building and its free roads, Year of Plenty) on the public
  projection of the view (``tactical.public_projection``: public board, our exact hand and cards, no opponent hand).
  Longest-road and largest-army awards and victory-point cards count through the engine's own win check. Anything
  random or estimated is excluded, so a line it finds is a certain win: development purchases (unknown draw),
  monopoly (opponents' hands are only estimates), steals (a robber step is applied with no victim, never
  relied on), and a bank trade or Year of Plenty only for resources the bank certainly holds
  (``chain_planner.bank_floor``: 19 minus our cards minus every opponent's public card count, tracked down the
  line). States are deduplicated (hand, pieces, cards, awards, phase, bank floor), so the search is exhaustive up
  to ``EXACT_DEPTH`` actions unless it hits ``EXACT_NODES``. A found line is played, and its remaining steps are
  followed on the turn's next decisions while each is legal; robber / steal / discard decisions in between are
  left to Release 15; a step that is no longer legal drops the line and the search runs again.
* **Next-turn finish** (own points >= ``FINISH_POINTS``, actions phase, no exact win, served move a build, trade,
  purchase or end of turn): the 2026-11-03 ``finish_search.NextTurnFinishPlanner`` estimate, unchanged in its
  constants, on the chooser's card-counted world (``self._world``: opponents' hands estimated from public history,
  their cards placeholders). Each candidate first action is scored by the chance of winning on the next turn
  (depth-3 continuations of builds, trades and purchases, 32 nodes each, 128 common dice samples of the next four
  rolls, bank-trade affordability); Release 15's move is replaced only when the best candidate's chance is at least
  ``FINISH_MARGIN`` higher.

``finish_decision`` is the pure decision (no planner state touched) that the mixin and the missed-win audit
(``scripts/finish_audit.py``) share.
"""
from __future__ import annotations

import random

# Declared 2026-12-14 before any game of experiments/finish-audit-r15-v1.json or finish-r15-dev.json.
EXACT_POINTS = 7      # exact this-turn win check from this many own points (victory-point cards included)
EXACT_DEPTH = 12      # actions per this-turn line
EXACT_NODES = 4000    # search nodes per exact check (the audit's exhaustive reference uses AUDIT_NODES)
AUDIT_NODES = 200000
FINISH_POINTS = 8     # next-turn finish search from this many own points (as planner_finish_next)
FINISH_DEPTH = 3
FINISH_NODES = 32
FINISH_SAMPLES = 128
FINISH_MARGIN = .05
VP_SHARE = 5 / 25
EXACT_PHASES = ('roll', 'actions', 'free_roads')
EXACT_CARDS = ('knight', 'road_building', 'year_of_plenty')
NEXT_KINDS = ('build_city', 'build_settlement', 'build_road', 'bank_trade', 'buy_development')
_PRIORITY = {'build_city': 0, 'build_settlement': 1, 'play_development': 2, 'bank_trade': 3, 'build_road': 4}


def own_points(view, seat) -> int:
    player = view.players[seat]
    return player.public_points + list(player.development or ()).count('victory_point')


# ------------------------------------------------------------------------------------------- exact win
def exact_win(view, seat, *, depth: int = EXACT_DEPTH, node_cap: int = EXACT_NODES) -> tuple[list[dict], dict]:
    """(plan, info): a certain winning line for this turn from ``view`` (empty if none found) and search stats.

    ``info['capped']`` is True when the node cap stopped the search before it was exhaustive."""
    from catan_ai.chain_planner import bank_floor
    from catan_ai.engine import COSTS, Resource
    from catan_ai.tactical import public_projection
    info = {'nodes': 0, 'capped': False}
    if view.phase not in EXACT_PHASES or own_points(view, seat) < EXACT_POINTS:
        return [], info
    root = public_projection(view)
    seen: dict = {}

    def allowed(action, floor):
        kind = action['type']
        if kind in ('build_city', 'build_settlement', 'build_road'):
            return True
        if kind == 'bank_trade':
            return floor[Resource(action['receive'])] >= 1
        if kind == 'play_development':
            card = action['card']
            if card == 'year_of_plenty':
                return all(action['resources'].count(r.value) <= floor[r] for r in Resource)
            return card in EXACT_CARDS
        return False

    def order(game, action):
        useful = 0
        if action['type'] == 'bank_trade':
            hand = game.players[seat].resources
            give, receive = Resource(action['give']), Resource(action['receive'])
            useful = max(w * int(hand[receive] < cost.get(receive, 0))
                         * int(hand[give] - game.trade_rate(seat, give) >= cost.get(give, 0))
                         for w, cost in ((2, COSTS['city']), (1, COSTS['settlement'])))
        return _PRIORITY.get(action['type'], 9), -useful

    def settle(game):
        """Resolve a knight's robber / steal steps without relying on them (no victim has cards here)."""
        while game.winner is None and game.phase in ('robber', 'steal'):
            options = game.legal_actions(seat)
            if not options:
                return
            game.apply(seat, options[0])

    def visit(game, actions, floor, path):
        for action in sorted((a for a in actions if allowed(a, floor)), key=lambda a: order(game, a)):
            if info['nodes'] >= node_cap:
                info['capped'] = True
                return []
            info['nodes'] += 1
            child = game.clone()
            child.apply(seat, action)
            plan = path + [action]
            if child.winner == seat:
                return plan
            settle(child)
            if child.winner == seat:
                return plan
            if len(plan) >= depth or child.phase not in ('actions', 'free_roads'):
                continue
            p = child.players[seat]
            before = game.players[seat].resources
            remaining = {r: floor[r] + before[r] - p.resources[r] for r in floor}
            key = (tuple(p.resources[r] for r in Resource), frozenset(p.roads), frozenset(p.settlements),
                   frozenset(p.cities), tuple(p.development), p.knights, child.phase, child.free_roads,
                   child.played_development, child.longest_road_holder, child.largest_army_holder,
                   tuple(remaining[r] for r in Resource))
            if seen.get(key, depth + 1) <= len(plan):
                continue
            seen[key] = len(plan)
            found = visit(child, child.legal_actions(seat), remaining, plan)
            if found:
                return found
        return []

    plan = visit(root, view.actions, bank_floor(view), [])
    return [dict(a) for a in plan], info


# ------------------------------------------------------------------------------------------- next turn
def _roll(rng):
    return rng.randint(1, 6) + rng.randint(1, 6)


def next_turn_values(world, view, seat, actions) -> list[float]:
    """``finish_search.NextTurnFinishPlanner``'s chance of winning next turn for each first action in ``actions``,
    on ``world`` (the chooser's card-counted world), with the same constants and common dice samples."""
    from catan_ai.finish_search import _can_finish, _production
    from catan_ai.engine import Resource
    res = tuple(Resource)
    rng = random.Random(1_000_003 * view.turn + seat)
    rolls = [[_roll(rng) for _ in range(4)] for _ in range(FINISH_SAMPLES)]
    cache, nodes = {}, [0]

    def chance(game, vp_bonus=0):
        p = game.players[seat]
        needed = 10 - p.points - vp_bonus
        if needed <= 0:
            return 1.
        key = (tuple(p.resources[r] for r in res), frozenset(p.settlements), frozenset(p.cities),
               frozenset(p.roads), needed)
        if key in cache:
            return cache[key]
        table = _production(game, seat)
        rates = [game.trade_rate(seat, r) for r in res]
        spots = len(game._legal_settlements(seat))
        settlements, cities_left = len(p.settlements), 4 - len(p.cities)
        settlements_left = 5 - len(p.settlements)
        wins = 0
        for sample in rolls:
            hand = [p.resources[r] for r in res]
            for n in sample:
                if n == 7:
                    total = sum(hand)
                    for _ in range(total // 2 if total > 7 else 0):
                        hand[hand.index(max(hand))] -= 1
                else:
                    hand = [a + b for a, b in zip(hand, table[n])]
            wins += _can_finish(hand, rates, needed, spots, settlements, cities_left, settlements_left)
        cache[key] = wins / len(rolls)
        return cache[key]

    def best(game, depth):
        value = chance(game)
        if depth == 0:
            return value
        for action in game.legal_actions(seat):
            if action['type'] not in NEXT_KINDS or nodes[0] >= FINISH_NODES:
                continue
            nodes[0] += 1
            child = game.clone()
            if action['type'] == 'buy_development':
                child.players[seat].pay('development')
                value = max(value, VP_SHARE * chance(child, 1) + (1 - VP_SHARE) * best(child, depth - 1))
                continue
            child.apply(seat, action)
            if child.winner == seat:
                return 1.
            value = max(value, best(child, depth - 1))
        return value

    def first_value(action):
        nodes[0] = 0
        if action['type'] == 'end_turn':
            return chance(world)
        child = world.clone()
        if action['type'] == 'buy_development':
            child.players[seat].pay('development')
            return VP_SHARE * chance(child, 1) + (1 - VP_SHARE) * best(child, FINISH_DEPTH - 1)
        child.apply(seat, action)
        return 1. if child.winner == seat else best(child, FINISH_DEPTH - 1)

    return [first_value(a) for a in actions]


def next_turn(world, view, seat, served) -> dict | None:
    """{'served': p, 'best': p, 'action': a, 'n': candidates} for the served move vs every candidate first action;
    None when the served move is not a candidate kind or is not legal on the counted world (kept as is)."""
    if served['type'] not in NEXT_KINDS + ('end_turn',):
        return None
    legal = world.legal_actions(seat)
    if served not in legal:
        return None
    candidates = [a for a in legal if a['type'] in NEXT_KINDS + ('end_turn',) and a in view.actions]
    values = next_turn_values(world, view, seat, [served] + candidates)
    served_value, scored = values[0], values[1:]
    i = max(range(len(candidates)), key=lambda k: (scored[k], -k))
    return {'served': served_value, 'best': scored[i], 'action': dict(candidates[i]), 'n': len(candidates)}


# ------------------------------------------------------------------------------------------- planner
def finish_decision(planner, view, seat, served=None, *, node_cap: int = EXACT_NODES) -> dict:
    """The finishing decision without touching planner state.

    Returns {'kind': 'exact', 'plan': [...]} when a certain win exists this turn; otherwise, when ``served`` is given
    and the next-turn rule applies, {'kind': 'next', 'override': bool, 'action', 'served_p', 'best_p'}; else
    {'kind': None}. ``exact_info`` (nodes, capped) is attached whenever the exact search ran."""
    out: dict = {'kind': None}
    points = own_points(view, seat)
    if points >= EXACT_POINTS and view.phase in EXACT_PHASES:
        plan, info = exact_win(view, seat, node_cap=node_cap)
        out['exact_info'] = info
        if plan:
            return {**out, 'kind': 'exact', 'plan': plan}
    if served is None or points < FINISH_POINTS or view.phase != 'actions':
        return out
    result = next_turn(planner._world(view), view, seat, served)
    if result is None:
        return out
    override = result['best'] > result['served'] + FINISH_MARGIN
    return {**out, 'kind': 'next', 'override': override, 'action': result['action'] if override else served,
            'served_p': result['served'], 'best_p': result['best'], 'candidates': result['n']}


class FinishMixin:
    """In front of the Release 15 planner class; ``FIN`` False is the base planner action for action."""

    FIN = True

    def _fin_state(self):
        if not hasattr(self, 'fin_stats'):
            self.fin_stats = {'exact_checks': 0, 'exact_plans': 0, 'exact_capped': 0, 'followed': 0, 'dropped': 0,
                              'next_checks': 0, 'next_overrides': 0}
            self._fin_plan = None
        return self.fin_stats

    def admission_identity(self):
        ident = super().admission_identity()
        ident['finish'] = (f'exact>={EXACT_POINTS} d{EXACT_DEPTH} n{EXACT_NODES}; next>={FINISH_POINTS} '
                           f'm{FINISH_MARGIN}' if self.FIN else 'off')
        return ident

    def choose(self, view, seat):
        if not self.FIN:
            return super().choose(view, seat)
        stats = self._fin_state()
        plan = self._fin_plan
        if plan is not None:
            turn, owner, steps = plan
            if turn == view.turn and owner == seat and steps:
                if steps[0] in view.actions:
                    self._fin_plan = (turn, owner, steps[1:]) if len(steps) > 1 else None
                    stats['followed'] += 1
                    return dict(steps[0])
                if view.phase not in EXACT_PHASES:
                    # an intermediate decision inside the turn (a knight's robber / steal, a discard, a trade
                    # response): Release 15 decides and the line stays stored for the next actions decision
                    return super().choose(view, seat)
            stats['dropped'] += turn == view.turn and owner == seat and bool(steps)
            self._fin_plan = None
        if view.phase not in EXACT_PHASES or own_points(view, seat) < EXACT_POINTS:
            return super().choose(view, seat)
        stats['exact_checks'] += 1
        first = finish_decision(self, view, seat)
        stats['exact_capped'] += first.get('exact_info', {}).get('capped', False)
        if first['kind'] == 'exact':
            stats['exact_plans'] += 1
            steps = first['plan']
            if len(steps) > 1:
                self._fin_plan = (view.turn, seat, steps[1:])
            return dict(steps[0])
        served = super().choose(view, seat)
        if view.phase != 'actions' or own_points(view, seat) < FINISH_POINTS:
            return served
        stats['next_checks'] += 1
        result = next_turn(self._world(view), view, seat, served)
        if result is None or not result['best'] > result['served'] + FINISH_MARGIN:
            return served
        stats['next_overrides'] += 1
        return result['action']


_CLASSES: dict = {}


def finish_class(base, fin: bool = True):
    """``base`` with ``FinishMixin`` in front (cached per base and switch)."""
    key = (base, fin)
    if key not in _CLASSES:
        _CLASSES[key] = type(('Finish_' if fin else 'FinishOff_') + base.__name__, (FinishMixin, base), {'FIN': fin})
    return _CLASSES[key]


ENABLED = True   # tests switch the finishing off to compare with Release 15 move for move


def attach(bot, fin: bool | None = None):
    """Recompose a built Release 15 planner in place (constructor, RNG draws and weights untouched)."""
    bot.__class__ = finish_class(type(bot), ENABLED if fin is None else fin)
    bot._fin_state()
    return bot
