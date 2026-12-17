"""Opt-in development-card variants of Release 13 (``planner_hybrid_158k``). Arena candidates only; never served.

Release 13 is ``scripts.joint_rank.ServingPlanner`` (hash-pinned by ``hybrid_serving.DEPENDENCIES``) wrapping the
T12s planner. This module never edits it: ``make`` resolves the served class through ``hybrid_serving.resolve`` (the
same pins, weights and picker) and composes ``DevCardMixin`` in front of it, so the hybrid policy prior, the E/T
switches and every other decision stay the release's. With both switches off the mixin is the base planner action
for action.

* **D1 (dev-buy candidates).** The plan list the value net scores (``_openhex_sequences``) gains, when a purchase is
  possible: ``[buy]``; every candidate plan of at most three steps that still affords a card afterwards, followed by
  ``buy`` (build then buy, Year of Plenty then buy); and one or two bank/port trades that complete the card's cost,
  then ``buy``. Production buys only as a one-step plan or from leftovers after the served search. Each purchase is
  scored as production scores ``[buy]``: the mean win probability over the chooser's deck estimate
  (``purchase_scoring.purchase_variants``; a winning victory-point draw counts as a win).
* **D2 (scored dev-card play).** Every playable card becomes candidate plans scored by the same value net, instead
  of the served fixed rules (the heuristic turn search's Year of Plenty / Road Building first moves, the end-of-turn
  ``_fallback`` that plays a card by the hand-score, and the pre-roll knight rule):
  knight -> ``[knight, move_robber t, steal v]`` for the ``KNIGHT_TILES`` tiles the served robber score ranks best,
  each victim, the steal averaged over the victim's card-counted hand; monopoly / Year of Plenty -> the play alone
  and the play followed by one city, settlement or purchase; Road Building -> up to ``ROAD_PAIRS`` road pairs ranked
  by the served leaf. A chosen knight or Road Building plan is followed through its robber, steal and free-road
  steps while each step stays legal. A served dev play the value net did not choose is re-decided by the value net
  (ending the turn through the served offer step when it prefers that). Pre-roll, a knight is considered only when
  the robber blocks one of our producing tiles (the served gate) and is played only if its best plan beats rolling
  with the card held.

Every plan is built and scored on the chooser's card-counted world (``_world``: the public board, our exact hand,
opponents' hands estimated from public history, opponents' development cards as placeholders), so no decision reads
hidden information.
"""
from __future__ import annotations

import math

from .encoding import encode_world
from .engine import COSTS, RESOURCES
from .purchase_scoring import _sigmoid

NAMES = {
    'planner_hybrid_158k_d1': 'D1',
    'planner_hybrid_158k_d2': 'D2',
    'planner_hybrid_158k_d12': 'D1+D2',
}
SWITCHES = ('D1', 'D2')
# Declared 2026-12-12 before any game.
KNIGHT_TILES = 3     # robber tiles per knight, the served robber score's best
ROAD_PAIRS = 24      # Road Building plans, the served leaf's best road pairs
PREFIX_STEPS = 3     # D1 appends a purchase to candidate plans of at most this many steps
DECK_SIZE = 25
BUY = {'type': 'buy_development'}
DEV_COST = COSTS['development']
FOLLOW_PHASES = ('robber', 'steal', 'free_roads')
FOLLOWED = ('knight', 'road_building')


def _val_key(value):
    t = type(value)
    if t is dict:
        return tuple(sorted((k, _val_key(v)) for k, v in value.items()))
    if t is list or t is tuple:
        return tuple(_val_key(v) for v in value)
    return value


def _action_key(action):
    kind = action['type']
    if kind == 'build_road':
        e = action['edge']
        return (kind, e[0], e[1])
    if kind in ('build_settlement', 'build_city'):
        return (kind, action['vertex'])
    if kind == 'bank_trade':
        return (kind, action['give'], action['receive'])
    if kind == 'buy_development' or kind == 'end_turn':
        return (kind,)
    if kind == 'move_robber':
        return (kind, action['tile'])
    if kind == 'steal':
        return (kind, action['victim'])
    if kind == 'play_development':
        res = action.get('resources')
        return (kind, action['card'], action.get('resource'), tuple(res) if res is not None else None)
    return tuple(sorted((k, _val_key(v)) for k, v in action.items()))


def _key(seq):
    return tuple(_action_key(a) for a in seq)


def _deck_left(view):
    return sum((e.get('action') or {}).get('type') == 'buy_development' for e in view.events) < DECK_SIZE


class DevCardMixin:
    """Put in front of a T12s-family planner (``ServingPlanner`` in production); switches ``D1`` and ``D2``."""

    D1 = D2 = False

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.dev_stats = {'d1_plans': 0, 'd2_plans': 0, 'd2_redecided': 0, 'd2_followed': 0,
                          'd2_preroll_considered': 0, 'd2_preroll_knights': 0}
        self.probe = None          # diagnostics: a list that each fixed pick appends its score record to
        self._dev_plan = None
        self._pick_memo = None
        self._new_keys = set()
        self._capture = False
        self._record = None

    def admission_identity(self):
        ident = super().admission_identity()
        ident['devcard'] = '+'.join(k for k in SWITCHES if getattr(self, k)) or 'off'
        return ident

    # ----------------------------------------------------------------------------------- choice
    def choose(self, view, seat):
        self._pick_memo = None
        if not self.D2:
            return super().choose(view, seat)
        follow = self._follow(view, seat)
        if follow is not None:
            return follow
        self._dev_plan = None
        if view.phase == 'roll' and any(a['type'] == 'play_development' and a['card'] == 'knight'
                                        for a in view.actions):
            return self._preroll(view, seat)
        action = super().choose(view, seat)
        if view.phase != 'actions' or action.get('type') != 'play_development':
            return action
        pick = self._memo_pick(view, seat)
        if pick is None or not pick or pick[0] != action:
            # A served dev play (heuristic turn search or end-of-turn fallback) the value net did not choose.
            self.dev_stats['d2_redecided'] += 1
            pick = self._pick(view, seat)
            if pick is None:
                return action
            if not pick:
                return self._end_of_turn_offer(view, seat, {'type': 'end_turn'})
            action = pick[0]
        if action.get('type') == 'play_development' and action['card'] in FOLLOWED and len(pick) > 1:
            self._dev_plan = (view.turn, seat, [dict(a) for a in pick[1:]])
        return action

    def _follow(self, view, seat):
        plan = self._dev_plan
        if plan is None or view.phase not in FOLLOW_PHASES:
            return None
        turn, owner, steps = plan
        if turn == view.turn and owner == seat and steps and steps[0] in view.actions:
            self._dev_plan = (turn, owner, steps[1:])
            self.dev_stats['d2_followed'] += 1
            return dict(steps[0])
        self._dev_plan = None
        return None

    def _preroll(self, view, seat):
        roll = next(a for a in view.actions if a['type'] == 'roll')
        knight = next(a for a in view.actions if a['type'] == 'play_development' and a['card'] == 'knight')
        tile = view.board.tiles[view.robber_tile]
        mine = view.players[seat]
        if tile.number is None or not any(v in mine.settlements or v in mine.cities for v in tile.vertices):
            return roll   # the served gate: production never plays a pre-roll knight here either
        self.dev_stats['d2_preroll_considered'] += 1
        world = self._world(view)
        scored = self._score_sequences(view, seat, [[]] + self._knight_plans(world, seat, knight), world)
        hold = next((v for s, v, _ in scored if not s), -math.inf)
        best, plan = -math.inf, None
        for seq, value, _ in scored:
            if seq and value > best:
                best, plan = value, seq
        if self.probe is not None:
            self.probe.append({'kind': 'preroll', 'best_new': best, 'best_old': hold})
        if plan is None or not best > hold:
            return roll
        self.dev_stats['d2_preroll_knights'] += 1
        self._dev_plan = (view.turn, seat, [dict(a) for a in plan[1:]])
        return plan[0]

    # ----------------------------------------------------------------------------------- PV pick
    def _memo_pick(self, view, seat):
        memo = self._pick_memo
        return memo[1] if memo is not None and memo[0] == (id(view), seat, len(view.events), view.phase) else None

    def _pick(self, view, seat, fixed=True):
        if not fixed or not (self.D1 or self.D2):
            return super()._pick(view, seat, fixed)
        key = (id(view), seat, len(view.events), view.phase)
        if self._pick_memo is not None and self._pick_memo[0] == key:
            return self._pick_memo[1]
        self._new_keys, self._capture, self._record = set(), True, None
        try:
            pick = super()._pick(view, seat, fixed)
        finally:
            self._capture = False
        if self.probe is not None and self._record is not None:
            self.probe.append(dict(self._record, new_pick=pick is not None and _key(pick) in self._new_keys))
        self._pick_memo = (key, pick)
        return pick

    def _argmax(self, scored):
        if self._capture and self.probe is not None:
            new = [v for seq, v, _ in scored if _key(seq) in self._new_keys]
            old = [v for seq, v, _ in scored if _key(seq) not in self._new_keys]
            # The E picker calls _argmax twice (plain, then road-biased); the last call is the deciding one.
            self._record = {'kind': 'pick', 'best_new': max(new, default=None), 'best_old': max(old, default=None)}
        return super()._argmax(scored)

    def _openhex_sequences(self, view, seat):
        seqs = super()._openhex_sequences(view, seat)
        keys = {_key(s) for s in seqs}
        extra = []
        if self.D2:
            plays = self._play_plans(view, seat)
            self.dev_stats['d2_plans'] += len(plays)
            extra += plays
        if self.D1:
            buys = self._buy_plans(view, seat, seqs + extra)
            self.dev_stats['d1_plans'] += len(buys)
            extra += buys
        for seq in extra:
            k = _key(seq)
            if k not in keys:
                keys.add(k)
                seqs.append(seq)
                self._new_keys.add(k)
        return seqs

    # ----------------------------------------------------------------------------------- D1
    def _buy_plans(self, view, seat, seqs):
        if not _deck_left(view):
            return []
        world = self._world(view)
        out = [[dict(BUY)]] if BUY in view.actions else []
        for seq in seqs:
            if (not seq or len(seq) > PREFIX_STEPS
                    or any(a['type'] in ('buy_development', 'steal') for a in seq)):
                continue
            child = world.clone()
            ok = True
            for a in seq:
                if a not in child.legal_actions(seat):
                    ok = False
                    break
                child.apply_trusted(seat, a)
            if ok and child.winner is None and child.phase == 'actions' and child.players[seat].can_afford('development'):
                out.append(list(seq) + [dict(BUY)])
        hand = view.players[seat].resources
        missing = [r for r in DEV_COST for _ in range(max(0, DEV_COST[r] - hand[r]))]
        if 1 <= len(missing) <= 2:
            out += [trades + [dict(BUY)] for trades in self._dev_completions(view, hand, missing)]
        return [seq for seq in out if seq[0] in view.actions]

    @staticmethod
    def _dev_completions(view, hand, missing):
        """Bank/port trade lists that turn ``hand`` into one affording a development card (surplus cards only)."""
        out, seen = [], set()

        def rec(h, need, done):
            if not need:
                k = _key(done)
                if k not in seen:
                    seen.add(k)
                    out.append(done)
                return
            want = need[0]
            for give in RESOURCES:
                rate = view.rates[give]
                if give == want or h[give] - DEV_COST.get(give, 0) < rate:
                    continue
                h2 = dict(h)
                h2[give] -= rate
                h2[want] += 1
                rec(h2, need[1:], done + [{'type': 'bank_trade', 'give': give.value, 'receive': want.value}])
        rec(dict(hand), list(missing), [])
        return out

    # ----------------------------------------------------------------------------------- D2
    def _play_plans(self, view, seat):
        plays = [a for a in view.actions if a['type'] == 'play_development']
        if not plays:
            return []
        world = self._world(view)
        deck = _deck_left(view)
        out = []
        for a in plays:
            card = a['card']
            if card == 'knight':
                out += self._knight_plans(world, seat, a)
            elif card == 'road_building':
                out += self._road_plans(world, seat, a)
            else:   # monopoly, year_of_plenty
                child = world.clone()
                if a not in child.legal_actions(seat):
                    continue
                child.apply_trusted(seat, a)
                out.append([a])
                if child.winner is None:
                    out += [[a, b] for b in child.legal_actions(seat) if b['type'] in ('build_city', 'build_settlement')]
                    # The card-counted world keeps no deck (its contents are hidden), so its legal set never offers a
                    # purchase: check the public remaining count and the post-play hand instead, as _buy_plans does.
                    # The draw stays marginalized over the deck estimate when the plan is scored.
                    if deck and child.phase == 'actions' and child.players[seat].can_afford('development'):
                        out.append([a, dict(BUY)])
        return out

    def _knight_plans(self, world, seat, knight):
        child = world.clone()
        if knight not in child.legal_actions(seat):
            return []
        child.apply_trusted(seat, knight)
        if child.winner == seat:
            return [[knight]]
        moves = [m for m in child.legal_actions(seat) if m['type'] == 'move_robber']
        moves = sorted(moves, key=lambda m: -self._robber_value(child, seat, m['tile']))[:KNIGHT_TILES]
        out = []
        for move in moves:
            after = child.clone()
            after.apply_trusted(seat, move)
            steals = [s for s in after.legal_actions(seat) if s['type'] == 'steal'] if after.phase == 'steal' else []
            out += [[knight, move, s] for s in steals] if steals else [[knight, move]]
        return out

    def _road_plans(self, world, seat, card):
        child = world.clone()
        if card not in child.legal_actions(seat):
            return []
        child.apply_trusted(seat, card)
        plans = {}
        for first in child.legal_actions(seat):
            if first['type'] != 'build_road':
                continue
            one = child.clone()
            one.apply_trusted(seat, first)
            seconds = [b for b in one.legal_actions(seat) if b['type'] == 'build_road'] if one.phase == 'free_roads' else []
            if not seconds:
                plans.setdefault(frozenset([tuple(first['edge'])]), ([card, first], one))
            for second in seconds:
                k = frozenset([tuple(first['edge']), tuple(second['edge'])])
                if k in plans:
                    continue
                two = one.clone()
                two.apply_trusted(seat, second)
                plans[k] = ([card, first, second], two)
        ranked = sorted(plans.values(), key=lambda t: -self._leaf(t[1], seat))[:ROAD_PAIRS]
        return [seq for seq, _ in ranked]

    def _score_sequences(self, view, seat, seqs, base_world=None):
        steals = [s for s in seqs if s and s[-1]['type'] == 'steal']
        if not steals:
            return super()._score_sequences(view, seat, seqs, base_world)
        base_world = self._world(view) if base_world is None else base_world
        rows = {id(r[0]): r for r in super()._score_sequences(
            view, seat, [s for s in seqs if not (s and s[-1]['type'] == 'steal')], base_world)}
        rows.update({id(r[0]): r for r in self._score_steals(seat, steals, base_world)})
        return [rows[id(s)] for s in seqs if id(s) in rows]

    def _score_steals(self, seat, seqs, base_world):
        """[(seq, value, world)] for plans ending in a steal: the logit of the win probability averaged over the card
        taken, each resource weighted by its share of the victim's card-counted hand."""
        rows, specs = [], []
        for seq in seqs:
            g = base_world.clone()
            ok = True
            for a in seq:
                if a not in g.legal_actions(seat):
                    ok = False
                    break
                if a is not seq[-1]:
                    g.apply_trusted(seat, a)
            if not ok:
                continue
            victim = seq[-1]['victim']
            hand = dict(g.players[victim].resources)
            total = sum(n for n in hand.values() if n > 0)
            if total <= 0:
                continue
            spec, last = [], None
            for r in RESOURCES:
                n = hand.get(r, 0)
                if n <= 0:
                    continue
                child = g.clone()
                child.players[victim].resources = {x: int(x == r) for x in hand}   # the engine draws r
                child.apply_trusted(seat, seq[-1])
                child.players[victim].resources = {x: max(0, hand[x] - (x == r)) for x in hand}
                if child.winner == seat:
                    spec.append((n / total, True, None))
                else:
                    spec.append((n / total, False, len(rows)))
                    rows.append(encode_world(child, seat))
                last = child
            specs.append((seq, spec, last))
        logits = self._logits(rows) if rows else []
        out = []
        for seq, spec, world in specs:
            if all(won for _, won, _ in spec):
                value = math.inf
            else:
                p = sum(w * (1.0 if won else _sigmoid(logits[i])) for w, won, i in spec)
                value = math.log(max(p, 1e-12) / max(1.0 - p, 1e-12))
            out.append((seq, value, world))
        return out


def compose(base, switches):
    """``base`` with ``DevCardMixin`` in front and the switches in ``switches`` ('D1', 'D2', 'D1+D2'; '' for none)."""
    on = set(filter(None, switches.split('+')))
    if on - set(SWITCHES):
        raise ValueError(f'unknown devcard switches {switches!r}')
    name = 'DevCard_' + ('_'.join(k for k in SWITCHES if k in on) or 'off') + '_' + base.__name__
    return type(name, (DevCardMixin, base), {k: k in on for k in SWITCHES})


def make(switches, rng=None, read_history=None):
    """Release 13 (same pins, weights and picker as ``hybrid_serving.make_hybrid``) with the devcard switches on."""
    from .hybrid_serving import PICKER, PRIMARY, resolve
    if not set(filter(None, switches.split('+'))):
        raise ValueError('a devcard variant needs at least one switch')
    base, model, digest = resolve(PRIMARY)
    bot = compose(base, switches)(rng, model, PICKER.copy(), read_history)
    bot.joint_sha256 = digest
    return bot
