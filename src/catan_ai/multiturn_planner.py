"""Opt-in two-turn lookahead over Release 14 (``planner_hybrid_158k_d12``). Arena candidate only; never served.

Release 14 scores every plan of the current turn by the T12s value of its end-of-turn afterstate, so a hand kept
for next turn is priced only by what the net reads from the cards held (docs/MULTITURN.md, the horizon diagnosis).
``MultiTurnMixin`` (switch ``L``) re-scores the plans the release already ranked best with one chance layer past
``end_turn``:

1. Take the release's own scored list from its plan pick (the E picker's road-biased list; the release's prior
   penalty is applied exactly as ``joint_rank.adjust`` does). Keep the ``TOP_PLANS`` best plans by that final score,
   always including "end the turn now" and the release's pick; plans that play a development card or steal are
   left out (the D2 paths keep owning them) and the release decides alone when its pick is one.
2. Draw ``SAMPLES`` chance outcomes, shared by every plan (common random numbers, seeded from the public decision
   key, never from ``self.rng``): the three opponents' rolls and our next roll (independent 2d6), plus, for a plan
   that bought a development card, the card drawn from the chooser's deck estimate (``deck_prior``).
3. For each plan and outcome: the plan's afterstate (card-counted world) receives the four rolls' production
   (engine rules incl. the robber tile and bank shortage; on a 7 every seat over seven cards loses half; we drop our
   most plentiful cards), opponents pass (no builds, no robber move: the cheap opponent model), and the turn counter
   advances by four. Our next-turn plans are then enumerated on that world: none, each city / settlement, a
   purchase, the ``NEXT_ROADS`` best roads by the served leaf, and one bank/port trade followed by a city,
   settlement or purchase it completes (at most ``NEXT_PLANS`` plans). Each is scored by the same value net and
   purchase scoring as the release (``_score_sequences``) and the best is kept.
4. A plan's lookahead value is the logit of its mean best-next-turn win probability. Its final score is that value
   plus the release's own additive terms for the plan (prior penalty, road-race bias). The release's pick is
   replaced only when another plan beats it by more than ``MARGIN`` logits.

Compute is bounded by a declared count, not a clock (a clock would make the policy non-deterministic and break the
float32 trace qualification): at most ``TOP_PLANS * SAMPLES`` worlds and ``NEXT_PLANS`` scored plans per world.
With the switch off the mixin is Release 14 action for action.
"""
from __future__ import annotations

import hashlib
import json
import math
import random

from .engine import RESOURCES
from .purchase_scoring import _sigmoid, deck_prior

NAMES = {'planner_hybrid_158k_d12_l2': 'L'}
# Declared 2026-12-14 before any game (docs/MULTITURN.md, experiments/multiturn-v1-dev.json).
TOP_PLANS = 4        # plans of this turn re-scored with the lookahead (end now and the release pick always in)
SAMPLES = 24         # shared chance outcomes (3 opponent rolls + our roll [+ a drawn card])
NEXT_PLANS = 12      # next-turn plans scored per world
NEXT_ROADS = 2       # best roads by the served leaf among next-turn plans
MARGIN = 0.05        # logits the lookahead winner must beat the release pick by
WIN_POINTS = 10
DECK_SIZE = 25
BUY = {'type': 'buy_development'}
EXCLUDED = ('play_development', 'steal', 'move_robber', 'offer_trade')


def _key(seq):
    return json.dumps(seq, sort_keys=True)


def _deck_left(view):
    return sum((e.get('action') or {}).get('type') == 'buy_development' for e in view.events) < DECK_SIZE


def _dice(rng):
    return rng.randint(1, 6) + rng.randint(1, 6)


def chance_outcomes(view, seat, prior, samples=SAMPLES):
    """``samples`` shared outcomes ``(rolls, card)``: four 2d6 sums in turn order after ours (three opponents, then
    us) and a card drawn from ``prior``. Seeded by the public decision key only, so every plan and every replay of
    this decision sees the same outcomes."""
    key = f'{view.turn}|{seat}|{len(view.events)}|{view.robber_tile}'.encode()
    rng = random.Random(int.from_bytes(hashlib.sha256(key).digest()[:8], 'big'))
    cards = [card for card, n in prior for _ in range(n)]
    out = []
    for _ in range(samples):
        rolls = tuple(_dice(rng) for _ in range(4))
        out.append((rolls, rng.choice(cards) if cards else None))
    return out


def produce(world, roll):
    """Apply one roll's production to ``world`` in place (engine ``_roll`` rules, no robber move): on a 7 every seat
    holding more than seven cards drops half, most plentiful resource first."""
    if roll == 7:
        for p in world.players:
            hand = p.resources
            total = sum(hand.values())
            if total <= 7:
                continue
            drop = int(total) // 2
            new = dict(hand)
            for _ in range(drop):
                r = max(RESOURCES, key=lambda x: new[x])
                if new[r] < 1:
                    break
                new[r] -= 1
            p.resources = new
        return
    claims = {r: [0, 0, 0, 0] for r in RESOURCES}
    owner = {}
    for s, p in enumerate(world.players):
        for v in p.settlements:
            owner[v] = (s, 1)
        for v in p.cities:
            owner[v] = (s, 2)
    for i, tile in enumerate(world.board.tiles):
        if tile.number != roll or i == world.robber_tile:
            continue
        row = claims.get(tile.resource)
        if row is None:
            continue
        for v in tile.vertices:
            if v in owner:
                s, n = owner[v]
                row[s] += n
    bank = world.bank
    for r, amounts in claims.items():
        total = sum(amounts)
        if not total:
            continue
        if total <= bank[r]:
            for s, n in enumerate(amounts):
                if n:
                    world.players[s].resources = {**world.players[s].resources, r: world.players[s].resources[r] + n}
        elif sum(n > 0 for n in amounts) == 1:
            s = next(i for i, n in enumerate(amounts) if n)
            give = max(0, bank[r])
            world.players[s].resources = {**world.players[s].resources, r: world.players[s].resources[r] + give}


def next_turn_world(world, seat, rolls, card):
    """Our next actions phase after ``world`` (our end-of-turn afterstate) under one chance outcome; opponents pass."""
    w = world.clone()
    if card is not None:
        w.players[seat].development = list(w.players[seat].development) + [(card, w.turn)]
    for roll in rolls:
        produce(w, roll)
    w.turn += 4
    w.current, w.phase, w.rolled, w.played_development = seat, 'actions', rolls[-1], False
    return w


class MultiTurnMixin:
    """Put in front of Release 14's class (``DevCardMixin`` over ``ServingPlanner``); switch ``L``."""

    L = False

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.lookahead_stats = {'decisions': 0, 'changed': 0, 'worlds': 0, 'plans': 0}
        self.lookahead_probe = None   # diagnostics: a list each lookahead decision appends its record to
        self._lt_scored = None
        self._lt_memo = None

    def admission_identity(self):
        ident = super().admission_identity()
        ident['lookahead'] = (f'L2 top{TOP_PLANS} s{SAMPLES} n{NEXT_PLANS} r{NEXT_ROADS} m{MARGIN}'
                              if self.L else 'off')
        return ident

    def choose(self, view, seat):
        self._lt_memo = None
        return super().choose(view, seat)

    def _argmax(self, scored):
        if self._lt_scored is not None:
            self._lt_scored.append((list(scored), getattr(self, 'prior', None)))
        return super()._argmax(scored)

    def _pick(self, view, seat, fixed=True):
        if not self.L or not fixed:
            return super()._pick(view, seat, fixed)
        key = (id(view), seat, len(view.events), view.phase)
        if self._lt_memo is not None and self._lt_memo[0] == key:
            return self._lt_memo[1]
        self._lt_scored = []
        try:
            pick = super()._pick(view, seat, fixed)
            calls, self._lt_scored = self._lt_scored, None
            if pick is not None and view.phase == 'actions' and calls:
                pick = self._lookahead(view, seat, pick, calls)
        finally:
            self._lt_scored = None
        self._lt_memo = (key, pick)
        return pick

    # ----------------------------------------------------------------------------------- lookahead
    def _final_scores(self, calls):
        """{key: (seq, raw value, release final score, world)} from the release's own picker calls: raw = the first
        (plain) call's value; final = the last call's value after the release's prior penalty."""
        plain, (last, prior) = calls[0][0], calls[-1]
        if prior is not None:   # the release's penalty, as RankedPlanner._argmax applies it below this mixin
            from scripts.joint_rank import adjust
            last = adjust(last, *prior, self.cfg)
        raw = {_key(seq): (value, world) for seq, value, world in plain}
        out = {}
        for seq, value, _ in last:
            k = _key(seq)
            if k in raw:
                out[k] = (seq, raw[k][0], value, raw[k][1])
        return out

    def _lookahead(self, view, seat, pick, calls):
        if any(a['type'] in EXCLUDED for a in pick):
            return pick
        rows = self._final_scores(calls)
        mine = _key(pick)
        if mine not in rows or _key([]) not in rows or not math.isfinite(rows[mine][2]):
            return pick
        ranked = sorted((r for k, r in rows.items() if math.isfinite(r[2]) and math.isfinite(r[1])
                         and not any(a['type'] in EXCLUDED for a in r[0])), key=lambda r: -r[2])
        chosen, seen = [], set()
        for r in [rows[mine], rows[_key([])]] + ranked:
            k = _key(r[0])
            if k not in seen and len(chosen) < TOP_PLANS:
                seen.add(k)
                chosen.append(r)
        if len(chosen) < 2:
            return pick
        self.lookahead_stats['decisions'] += 1
        prior = deck_prior(view, seat)
        outcomes = chance_outcomes(view, seat, prior)
        deck = _deck_left(view)
        results = []
        for seq, raw, final, world in chosen:
            bought = any(a['type'] == 'buy_development' for a in seq)
            p = sum(self._best_next(view, seat, next_turn_world(world, seat, rolls, card if bought else None), deck)
                    for rolls, card in outcomes) / len(outcomes)
            value = math.log(max(p, 1e-12) / max(1.0 - p, 1e-12))
            results.append((seq, value + (final - raw), value, raw, final))
        best = max(results, key=lambda t: t[1])
        base = next(t for t in results if _key(t[0]) == mine)
        new = best[0] if _key(best[0]) != mine and best[1] - base[1] > MARGIN else pick
        if self.lookahead_probe is not None:
            self.lookahead_probe.append({'turn': view.turn, 'seat': seat, 'release': pick, 'pick': new,
                                         'plans': [{'seq': s, 'score': sc, 'lookahead': v, 'raw': r, 'final': f}
                                                   for s, sc, v, r, f in results]})
        if new is not pick:
            self.lookahead_stats['changed'] += 1
        return new

    def _best_next(self, view, seat, world, deck):
        """Best win probability over our next-turn plans on ``world`` (the value net, release purchase scoring)."""
        self.lookahead_stats['worlds'] += 1
        if world.players[seat].points >= WIN_POINTS:
            return 1.0
        plans = self._next_plans(world, seat, deck)
        self.lookahead_stats['plans'] += len(plans)
        scored = self._score_sequences(view, seat, plans, world)
        best = 0.0
        for _, value, _ in scored:
            best = max(best, 1.0 if value == math.inf else _sigmoid(value))
        return best

    def _next_plans(self, world, seat, deck):
        legal = world.legal_actions(seat)
        me = world.players[seat]
        plans = [[]]
        plans += [[a] for a in legal if a['type'] in ('build_city', 'build_settlement')]
        if deck and me.can_afford('development'):
            plans.append([dict(BUY)])
        roads = [a for a in legal if a['type'] == 'build_road']
        if roads:
            def leaf(a):
                child = world.clone()
                child.apply_trusted(seat, a)
                return self._leaf(child, seat)
            plans += [[a] for a in sorted(roads, key=lambda a: -leaf(a))[:NEXT_ROADS]]
        have = {kind for kind in ('city', 'settlement', 'development') if me.can_afford(kind)}
        for a in legal:
            if a['type'] != 'bank_trade' or len(plans) >= NEXT_PLANS:
                continue
            child = world.clone()
            child.apply_trusted(seat, a)
            after = child.legal_actions(seat)
            for b in after:
                if b['type'] in ('build_city', 'build_settlement') and b['type'][6:] not in have:
                    plans.append([a, b])
            if deck and 'development' not in have and child.players[seat].can_afford('development'):
                plans.append([a, dict(BUY)])
        return plans[:NEXT_PLANS]


def compose(base):
    """``base`` (Release 14's class) with ``MultiTurnMixin`` in front and the lookahead on."""
    return type('MultiTurn_L_' + base.__name__, (MultiTurnMixin, base), {'L': True})


def make(rng=None, read_history=None, *, lookahead=True):
    """Release 14 (``devcard_planner.make('D1+D2')``: same pins, weights, picker and switches) with the two-turn
    lookahead in front; ``lookahead=False`` builds the same class with the switch off (the equivalence control)."""
    from .devcard_planner import compose as devcard_compose
    from .hybrid_serving import PICKER, PRIMARY, resolve
    base, model, digest = resolve(PRIMARY)
    cls = compose(devcard_compose(base, 'D1+D2'))
    bot = cls(rng, model, PICKER.copy(), read_history)
    bot.L = lookahead
    bot.joint_sha256 = digest
    return bot


__all__ = ['MARGIN', 'MultiTurnMixin', 'NAMES', 'NEXT_PLANS', 'NEXT_ROADS', 'SAMPLES', 'TOP_PLANS', 'chance_outcomes',
           'compose', 'make', 'next_turn_world', 'produce']
