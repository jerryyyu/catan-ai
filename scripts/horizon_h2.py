"""Two-turn planning horizon (H2) for the Release 19 seat. Opt-in arena candidate only; never served.

Release 19 is ``value_swap_seat.make_r16_vp_to_v3_seat`` on t16v3 (R16-VP + value-net trade offers, TO, on the
encoder-v3 value net). Every actions-phase plan and every TO offer is scored by the value net at ONE afterstate: the
end of this turn. A road alone moves P(win) by about 3 pp there, while a city or a development card pays at once, so
the seat steers wood and brick into ore and wheat and expands late (red team R18, VALUE-EXPANSION-CHECK: the net prices
settlement vs city right; the horizon is the problem).

``H2Mixin`` (composed in front of the built Release 19 planner, ``attach``) values a position W at the end of our turn
by what it is worth after OUR NEXT TURN, with the same value net and nothing hand-written:

    p2(W, s) = sum_k w_k * max_{b in B_s(W_k)} P_s(b(W_k))

* ``W_k`` (``round_worlds``): W after one round of dice, ``ROLLS`` (4) rolls (three opponents' and ours), sampled
  ``SAMPLES`` (16) times; samples with equal hands merge (weights summed). Each roll pays every seat by the board
  (settlement 1, city 2, robber tile blocked; the engine's bank-shortage rule on the world's bank). A 7 pays nothing;
  each seat holding more than 7 cards loses half (our seat: one card at a time from its largest pile, ties in
  ``RESOURCES`` order; an opponent's counted, possibly fractional, hand scales down). No opponent builds, trades,
  plays or moves the robber (the opponents are the current position). ``W_k.turn`` advances one round.
* ``B_s(W_k)`` (``build_options``): the next turn's builds affordable in ``W_k``: nothing; each legal road; each
  legal settlement; each city; a development card (deck-prior mixture, as the served purchase scoring); a road then
  a settlement on a spot that road opens; and a settlement or city completed by one or two bank/port trades of
  surplus cards, each legal in the engine at that point (rate and bank stock re-projected per exchange). Each is
  applied with the engine (longest road, awards, a win counts as P = 1).
* ``P_s``: sigmoid of the planner's own value net (t16v3) on the encoding from seat ``s`` (v3 rows under
  ``seat_rows(s)`` for an opponent, exactly as the TO arm scores them).
* The dice stream is a digest of the public turn (seat, turn); it draws no planner RNG, and the same stream serves
  every candidate of every decision of the turn (common random numbers), so a world's p2 is memoised for the turn.

Decisions with H2 (all others are Release 19's, unchanged):

* actions-phase plan choice (``_pick``, fixed picker) when an expansion plan is a candidate: some plan builds a road
  and no settlement, or an open spot is at most ``REACH`` (2) roads away. Every candidate plan's served one-step value
  V1 (logit) is replaced by ``logit(p2(W))``, W the plan's replayed world (V1 is V(W) itself there, so equal
  two-turn values tie exactly in float64 and float32 alike); a plan ending in a purchase or a steal keeps its card
  mixture and becomes ``V1 + logit(p2(W)) - V(W)`` (the next-turn change of the world it leaves). Immediate wins
  stay +inf. Everything downstream (Release 19's road race bias, the joint-policy prior penalty, the argmax) is
  unchanged and sees the same units. The E settlement override and the pre-roll knight test stay one-step.
* TO offers (``ranked_offers``): our gain of a shape is ``p2(after) - p2(before)`` with the trade applied to our hand
  (shared by every recipient of the shape); the recipient's gain is ``p2(after) - p2(before)`` from its seat on the
  full trade, with Release 19's rule unchanged (our gain > 0, recipient gain <= our gain; recipient: the lowest
  qualifying seat; shapes ranked by our gain). The recipient's two-turn gain is computed best pair first until
  ``OFFERS_PER_TURN`` shapes qualify (the only ones ``_end_of_turn_offer`` can reach); the list is the full ranking's
  prefix.

Information: every world is the seat's card-counted world (``self._world(view)``: public board, our exact hand,
opponents' hands as public-history estimates, opponents' development cards as placeholders, no deck); dice and
production read only the public board. No hidden state enters (``tests/test_horizon_h2.py`` redeal test).

With ``H2`` off the seat is Release 19 move for move (tested); no pinned file is edited.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import time

VERSION = 'h2-v2'   # v2: trade completions by engine legality, bank re-projected per exchange (Codex HOLD #572);
#                     plans without a card mixture valued exactly logit(p2) (float32 ties, admission qualification)
# Declared 2026-12-17 before any game of experiments/r19-h2-gs-dev.json.
ROLLS = 4          # dice rolls between the end of this turn and our next build: three opponents' and ours
SAMPLES = 16       # sampled rounds per decision (common to every candidate)
REACH = 2          # an open spot at most this many roads away makes a pick an expansion decision
OFFERS_PER_TURN = 3
RULE = (f'{VERSION}: value = logit(p2) (card mixtures: V1 + logit(p2) - V); p2 = mean over {SAMPLES} sampled {ROLLS}-roll rounds of max P(win) '
        f'over next-turn builds; plan choice (expansion decisions) and TO offers')


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def _logit(p: float) -> float:
    p = min(max(p, 1e-12), 1.0 - 1e-12)
    return math.log(p / (1.0 - p))


# ----------------------------------------------------------------------------------------------- dice
def decision_seed(view, seat) -> int:
    """The dice stream of one of our turns: public fields only (no planner RNG, no clock). One stream per turn serves
    every plan and offer decision of the turn (common random numbers, and a world's p2 can be reused in the turn)."""
    key = json.dumps([VERSION, seat, view.turn])
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big')


def sample_rounds(seed: int, samples: int = SAMPLES, rolls: int = ROLLS) -> list[tuple[int, ...]]:
    rng = random.Random(seed)
    return [tuple(rng.randint(1, 6) + rng.randint(1, 6) for _ in range(rolls)) for _ in range(samples)]


def _payouts(world):
    """{roll: [(seat, resource, amount)]} for the world's buildings and robber (fixed through the round)."""
    owner = {}
    for s, p in enumerate(world.players):
        for v in p.settlements:
            owner[v] = (s, 1)
        for v in p.cities:
            owner[v] = (s, 2)
    out = {}
    for i, tile in enumerate(world.board.tiles):
        if tile.number is None or i == world.robber_tile:
            continue
        for v in tile.vertices:
            if v in owner:
                s, k = owner[v]
                out.setdefault(tile.number, []).append((s, tile.resource, k))
    return out


def _discard_half(hand: dict, seat_is_ours: bool):
    from catan_ai.engine import RESOURCES
    total = sum(hand.values())
    if total <= 7:
        return
    k = int(total // 2)
    if seat_is_ours:
        for _ in range(k):
            r = max(RESOURCES, key=lambda x: (hand[x], -RESOURCES.index(x)))
            hand[r] -= 1
    else:
        keep = (total - k) / total
        for r in RESOURCES:
            hand[r] *= keep


def roll_round(world, seat, rolls, payouts=None):
    """``world`` (mutated) after ``rolls``: production, 7s as above; ``turn`` advances one round."""
    payouts = _payouts(world) if payouts is None else payouts
    players = world.players
    for d in rolls:
        if d == 7:
            for s, p in enumerate(players):
                _discard_half(p.resources, s == seat)
            continue
        claims = {}
        for s, r, k in payouts.get(d, ()):
            row = claims.setdefault(r, [0] * len(players))
            row[s] += k
        for r, row in claims.items():
            avail = 19 - sum(p.resources[r] for p in players)
            total = sum(row)
            if total <= avail:
                for s, k in enumerate(row):
                    if k:
                        players[s].resources[r] += k
            elif sum(1 for k in row if k) == 1:
                players[next(s for s, k in enumerate(row) if k)].resources[r] += max(avail, 0)
    world.turn += len(players)
    return world


def _hand_key(world):
    from catan_ai.engine import RESOURCES
    return tuple(round(p.resources[r], 9) for p in world.players for r in RESOURCES)


def round_worlds(world, seat, rounds):
    """[(weight, W_k)] after each sampled round; equal hands merged (weights summed, first sample kept)."""
    payouts = _payouts(world)
    merged, order = {}, []
    w = 1.0 / len(rounds)
    for rolls in rounds:
        child = world.clone()
        child.phase, child.current = 'actions', seat
        roll_round(child, seat, rolls, payouts)
        key = _hand_key(child)
        if key in merged:
            merged[key][0] += w
        else:
            merged[key] = [w, child]
            order.append(key)
    return [tuple(merged[k]) for k in order]


# ----------------------------------------------------------------------------------------------- next-turn builds
def _completions(world, seat, cost):
    """Worlds after one or two bank/port trades of surplus cards that make ``cost`` affordable. Each trade must be in
    the engine's own ``legal_actions`` at that point (rate, our cards, and the bank holding the card: the bank is
    re-projected after every exchange, so two receipts of a resource with one left are refused); applied by the
    engine. Equal resulting hands are merged."""
    from catan_ai.engine import RESOURCES
    hand = world.players[seat].resources
    missing = [r for r in cost for _ in range(max(0, math.ceil(cost[r] - hand[r])))]
    if not 1 <= len(missing) <= 2:
        return []
    out, seen = [], set()

    def rec(w, need):
        h = w.players[seat].resources
        if not need:
            key = tuple(round(h[r], 9) for r in RESOURCES)
            if key not in seen:
                seen.add(key)
                out.append(w)
            return
        want = need[0]
        rates = w.trade_rates(seat)
        legal = w.legal_actions(seat)
        for give in RESOURCES:
            if give == want or h[give] - cost.get(give, 0) < rates[give]:
                continue
            action = {'type': 'bank_trade', 'give': give.value, 'receive': want.value}
            if action not in legal:
                continue
            child = w.clone()
            child.apply_trusted(seat, action)
            rec(child, need[1:])
    rec(world, missing)
    return out


MIXTURE_ENDS = ('buy_development', 'steal')   # plans the served scoring values as a card mixture
COST_KIND = {'build_road': 'road', 'build_settlement': 'settlement', 'build_city': 'city'}


def build_options(world, seat):
    """[(kind, world_after)] of the next turn's single builds from ``world`` (``buy`` handled by the caller)."""
    from catan_ai.engine import COSTS
    me = world.players[seat]
    out = [('none', world)]

    def apply(w, action):
        child = w.clone()
        child.apply_trusted(seat, action)
        return child

    def add(kind, w, action):
        # A counted (fractional) opponent hand can sit a hair under a cost; the engine's own check decides.
        if w.players[seat].can_afford(COST_KIND[action['type']]):
            out.append((kind, apply(w, action)))

    settle_ok = len(me.settlements) < 5
    spots = world._legal_settlements(seat) if settle_ok else []
    if me.can_afford('road') and len(me.roads) < 15:
        both = settle_ok and all(me.resources[r] >= COSTS['settlement'][r] + COSTS['road'].get(r, 0)
                                 for r in COSTS['settlement'])
        for e in world._legal_roads(seat):
            child = apply(world, {'type': 'build_road', 'edge': list(e)})
            out.append(('road', child))
            if both and child.winner is None:
                for v in child._legal_settlements(seat):
                    if v not in spots:
                        add('road_settlement', child, {'type': 'build_settlement', 'vertex': v})
    if spots and me.can_afford('settlement'):
        for v in spots:
            out.append(('settlement', apply(world, {'type': 'build_settlement', 'vertex': v})))
    if me.settlements and len(me.cities) < 4 and me.can_afford('city'):
        for v in sorted(me.settlements):
            out.append(('city', apply(world, {'type': 'build_city', 'vertex': v})))
    for kind, cost, targets in (('settlement_traded', COSTS['settlement'], spots),
                                ('city_traded', COSTS['city'],
                                 sorted(me.settlements) if len(me.cities) < 4 else [])):
        if not targets or me.can_afford('settlement' if kind == 'settlement_traded' else 'city'):
            continue
        for traded in _completions(world, seat, cost):
            for v in targets:
                action = {'type': 'build_settlement' if kind == 'settlement_traded' else 'build_city', 'vertex': v}
                add(kind, traded, action)
    return out


# ----------------------------------------------------------------------------------------------- scoring
def seat_logits(planner, rows, seat, own_seat):
    """The planner's value net on ``rows`` encoded from ``seat`` (v3: under ``seat_rows(seat)`` for an opponent)."""
    if not rows:
        return []
    seat_rows = getattr(getattr(planner, 'net', None), 'seat_rows', None)
    if seat_rows is None or seat == own_seat:
        return list(planner._logits(rows))
    with seat_rows(seat):
        return list(planner._logits(rows))


class TwoTurn:
    """p2 of many worlds from one seat, scored in one value-net batch (``add`` then ``solve``)."""

    def __init__(self, planner, view, seat, own_seat, rounds, prior=None):
        self.planner, self.view, self.seat, self.own = planner, view, seat, own_seat
        self.rounds, self.prior = rounds, prior
        self.rows, self.specs, self.keys = [], [], []
        self.n_options = 0
        self.cache = turn_cache(planner, view, own_seat)

    def add(self, world) -> int:
        """Queue ``world`` (the end of this turn); returns its index into ``solve()``. A world already solved this turn
        from the same seat, with the same own cards and public plays, is not scored again (same dice stream)."""
        from catan_ai.purchase_scoring import deck_prior, purchase_variants
        from catan_ai.turn_encoder import TurnRootEncoder
        seat = self.seat
        key = (seat, _world_key(world, seat), self.cache['context'])
        self.keys.append(key)
        if key in self.cache['p2']:
            self.specs.append(None)
            return len(self.specs) - 1
        sample_specs = []
        for weight, wk in round_worlds(world, seat, self.rounds):
            enc = TurnRootEncoder(wk, seat)
            options = []
            for _kind, child in build_options(wk, seat):
                if child.winner == seat:
                    options.append([(1.0, True, None)])
                else:
                    options.append([(1.0, False, len(self.rows))])
                    self.rows.append(enc.encode_afterstate(child))
            me = wk.players[seat]
            if me.can_afford('development'):
                if self.prior is None:
                    self.prior = deck_prior(self.view, self.own)
                bought = wk.clone()
                bought.players[seat].pay('development')
                spec = []
                for w, won, x in purchase_variants(bought, seat, self.view, prior=self.prior, _root_encoder=enc):
                    if won:
                        spec.append((w, True, None))
                    else:
                        spec.append((w, False, len(self.rows)))
                        self.rows.append(x)
                options.append(spec)
            self.n_options += len(options)
            sample_specs.append((weight, options))
        self.specs.append(sample_specs)
        return len(self.specs) - 1

    def solve(self) -> list[float]:
        logits = seat_logits(self.planner, self.rows, self.seat, self.own)
        out = []
        for key, sample_specs in zip(self.keys, self.specs):
            if sample_specs is None:
                out.append(self.cache['p2'][key])
                continue
            p2 = 0.0
            for weight, options in sample_specs:
                best = 0.0
                for spec in options:
                    p = sum(w * (1.0 if won else _sigmoid(logits[i])) for w, won, i in spec)
                    if p > best:
                        best = p
                p2 += weight * best
            self.cache['p2'][key] = p2
            out.append(p2)
        return out


def turn_cache(planner, view, seat):
    """The planner's p2 memo for this turn (reset at a new turn). ``context`` names what else enters a row: our own
    development cards and every public development play (the v3 context and the deck prior)."""
    turn = (view.turn, seat)
    memo = getattr(planner, '_h2_memo', None)
    if memo is None or memo['turn'] != turn:
        memo = planner._h2_memo = {'turn': turn, 'p2': {}}
    plays = sum(1 for e in view.events if (e.get('action') or {}).get('type') == 'play_development')
    memo['context'] = (tuple(view.players[seat].development or ()), plays)
    return memo


# ----------------------------------------------------------------------------------------------- plan choice
def expansion_decision(world, seat, seqs) -> bool:
    """A road-only plan is a candidate, or an open spot is at most ``REACH`` roads away."""
    from catan_ai.openhex_tuned import open_spots, road_distances
    for seq in seqs:
        kinds = {a['type'] for a in seq}
        if 'build_road' in kinds and 'build_settlement' not in kinds:
            return True
    me = world.players[seat]
    if len(me.settlements) >= 5:
        return False
    dist = road_distances(world, seat, REACH)
    for v in open_spots(world):
        d = dist.get(v)
        if d is None:
            continue
        if d == 0 and not any(v in e for e in me.roads):
            continue
        return True
    return False


def _world_key(world, seat):
    from catan_ai.engine import RESOURCES
    p = [(sorted(map(tuple, q.roads)), sorted(q.settlements), sorted(q.cities),
          [round(q.resources[r], 9) for r in RESOURCES], list(q.development), q.knights, q.longest_road_award,
          q.largest_army) for q in world.players]
    return json.dumps([p, world.longest_road_holder, world.largest_army_holder, world.robber_tile, world.turn,
                       world.played_development, world.free_roads], sort_keys=True, default=str)


def rescore_plans(planner, view, seat, scored, base_world):
    """[(seq, V1 + logit(p2(W)) - V(W), world)] for the served ``_score_sequences`` rows (module docstring)."""
    from catan_ai.turn_encoder import TurnRootEncoder
    rounds = sample_rounds(decision_seed(view, seat))
    two = TwoTurn(planner, view, seat, seat, rounds)
    root = None
    index, needs_v = {}, []
    plan_keys = []
    for _seq, value, world in scored:
        if not math.isfinite(value) or world is None:
            plan_keys.append(None)
            continue
        key = _world_key(world, seat)
        plan_keys.append(key)
        if key in index:
            continue
        index[key] = (two.add(world), len(needs_v))
        if root is None:
            root = TurnRootEncoder(base_world, seat)
        needs_v.append(root.encode_afterstate(world))
    p2 = two.solve()
    v = list(planner._logits(needs_v)) if needs_v else []
    out = []
    for (seq, value, world), key in zip(scored, plan_keys):
        if key is None:
            out.append((seq, value, world))
            continue
        i, j = index[key]
        if seq and seq[-1]['type'] in MIXTURE_ENDS:   # a card mixture: keep it, add the world's next-turn change
            out.append((seq, value + _logit(p2[i]) - v[j], world))
        else:   # V1 is V(W) itself: the value is exactly logit(p2), so equal two-turn values tie in every dtype
            out.append((seq, _logit(p2[i]), world))
    return out, {'worlds': len(index), 'rows': len(two.rows) + len(needs_v)}


# ----------------------------------------------------------------------------------------------- TO offers
def to_ranked_h2(planner, view, seat):
    """[(our_gain, offer)] best first: Release 19's ``to_ranked`` with two-turn gains (module docstring)."""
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
    if not cands:
        return []
    rounds = sample_rounds(decision_seed(view, seat))
    keys, order = [], []
    for give, get, _, _ in cands:
        key = (tuple(sorted((r.value, k) for r, k in give.items())), get.value)
        keys.append(key)
        if key not in order:
            order.append(key)
    # Our two-turn gain depends on our post-trade hand only (one world per shape: the trade applied to our hand,
    # every other hand as counted), so every recipient of a shape shares it.
    ours = TwoTurn(planner, view, seat, seat, rounds)
    base_i = ours.add(game)
    shape_i = {}
    for (give, get, _, _), key in zip(cands, keys):
        if key in shape_i:
            continue
        mine = game.clone()
        me = mine.players[seat].resources
        for r, k in give.items():
            me[r] -= k
        me[get] += 1
        shape_i[key] = ours.add(mine)
    p_ours = ours.solve()
    gains = [p_ours[shape_i[k]] - p_ours[base_i] for k in keys]
    # Recipient gains, best pair first, until OFFERS_PER_TURN shapes qualify; each recipient's base once.
    best, base_rec = {}, {}
    ranked = sorted((i for i in range(len(cands)) if gains[i] > 0), key=lambda i: (-gains[i], i))
    for i in ranked:
        if sum(1 for b in best.values() if b is not None) >= OFFERS_PER_TURN:
            break
        give, get, rec, child = cands[i]
        if keys[i] in best:
            continue
        theirs = TwoTurn(planner, view, rec, seat, rounds)
        if rec not in base_rec:
            j = theirs.add(game)
        k = theirs.add(child)
        p = theirs.solve()
        if rec not in base_rec:
            base_rec[rec] = p[j]
        if p[k] - base_rec[rec] <= gains[i]:
            best[keys[i]] = (gains[i], {'type': 'offer_trade', 'recipient': rec,
                                        'give': {r.value: c for r, c in give.items()}, 'receive': {get.value: 1}})
    out = [best[k] for k in order if best.get(k) is not None]
    out.sort(key=lambda t: -t[0])
    return out


# ----------------------------------------------------------------------------------------------- mixin
class H2Mixin:
    """In front of the Release 19 planner class; ``H2`` False is the base planner action for action."""

    H2 = False

    def _h2_state(self):
        if not hasattr(self, 'h2_stats'):
            self.h2_stats = {'picks': 0, 'h2_picks': 0, 'flips': 0, 'offer_calls': 0, 'rows': 0,
                             'pick_ms': [], 'offer_ms': []}
            self._h2_on = False
            self._h2_view = None
        return self.h2_stats

    def admission_identity(self):
        ident = super().admission_identity()
        ident['horizon'] = RULE if self.H2 else 'off'
        return ident

    def _pick(self, view, seat, fixed=True):
        if not self.H2 or not fixed or view.phase != 'actions':
            return super()._pick(view, seat, fixed)
        self._h2_state()
        self._h2_on, self._h2_view = True, view
        try:
            return super()._pick(view, seat, fixed)
        finally:
            self._h2_on, self._h2_view = False, None

    def _score_sequences(self, view, seat, seqs, base_world=None):
        scored = super()._score_sequences(view, seat, seqs, base_world)
        if not getattr(self, '_h2_on', False) or view is not self._h2_view:
            return scored
        self._h2_on = False   # one rescoring per pick (nested scoring calls stay one-step)
        try:
            stats = self.h2_stats
            stats['picks'] += 1
            world = self._world(view) if base_world is None else base_world
            if not expansion_decision(world, seat, [s for s, _, _ in scored]):
                return scored
            t0 = time.perf_counter()
            out, info = rescore_plans(self, view, seat, scored, world)
            stats['pick_ms'].append(1000 * (time.perf_counter() - t0))
            stats['h2_picks'] += 1
            stats['rows'] += info['rows']
            before = max(range(len(scored)), key=lambda i: scored[i][1]) if scored else None
            after = max(range(len(out)), key=lambda i: out[i][1]) if out else None
            stats['flips'] += before != after
            return out
        finally:
            self._h2_on = True

    def ranked_offers(self, view, seat):
        if not self.H2:
            return super().ranked_offers(view, seat)
        stats = self._h2_state()
        t0 = time.perf_counter()
        out = to_ranked_h2(self, view, seat)
        stats['offer_calls'] += 1
        stats['offer_ms'].append(1000 * (time.perf_counter() - t0))
        return out


_CLASSES: dict = {}


def h2_class(base, on: bool):
    key = (base, on)
    if key not in _CLASSES:
        _CLASSES[key] = type(f'H2_{"on" if on else "off"}_{base.__name__}', (H2Mixin, base), {'H2': on})
    return _CLASSES[key]


ENABLED = True   # tests switch the horizon off to compare with Release 19 move for move


def attach(bot):
    """Recompose a built Release 19 planner in place (constructor, RNG draws and weights untouched)."""
    bot.__class__ = h2_class(type(bot), ENABLED)
    bot._h2_state()
    return bot
