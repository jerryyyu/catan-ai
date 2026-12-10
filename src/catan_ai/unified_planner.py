"""One shared position score for every decision outside the build search.

``planner_unified`` keeps the served planner's fitted weights and its own-turn
build search unchanged. Everything that today falls through to fixed
HeuristicBot rules (robber, steal, discard, development-card play, answering
trade offers) instead picks the legal move whose resulting position scores
highest under one function::

    S = V(me) - LAMBDA * max over opponents V(opponent)

``V`` is the fitted leaf value. For hand-shaping decisions (answering trades,
discarding) my side is the best value my next turn's builds reach from the
resulting hand, so cards held for an affordable build keep their worth. Opponents' hands are public card-counting
estimates (``card_planner.resource_estimates``). Unknown development cards are
scored as non-VP cards. Two scoring changes apply only inside ``S``: production
on the robber's tile is not counted, and knights already played keep the value
they had in hand, so a Knight is played for its board effect and Largest Army
rather than penalised.

``planner_unified`` never offers trades; the version-2 subclasses below can.
Before rolling it plays only a Knight, and
only when the robber blocks one of its own producing tiles and playing scores
higher than holding.
"""
import math

from .card_planner import resource_estimates
from .engine import Resource, award_holder, longest_road
from .parameter_planner import ParameterPlanner
from .planner import WEIGHTS
from .tactical import public_projection

LAMBDA = 0.5
_RESOURCES = list(Resource)


class UnifiedPlanner(ParameterPlanner):
    needs_history = True
    _scoring = False

    # ------------------------------------------------------------ scoring
    def _income_readonly(self, game, seat):
        income = self._income_cached(game, seat)
        if not self._scoring:
            return income
        tile = game.board.tiles[game.robber_tile]
        if tile.number is not None and isinstance(tile.resource, Resource):
            player = game.players[seat]
            blocked = sum((v in player.settlements) + 2 * (v in player.cities) for v in tile.vertices)
            if blocked:
                income = dict(income)
                income[tile.resource] -= blocked * (6 - abs(7 - tile.number))
        return income

    def _income(self, game, seat):
        income = dict(self._income_cached(game, seat))
        if not self._scoring:
            return income
        tile = game.board.tiles[game.robber_tile]
        if tile.number is not None and isinstance(tile.resource, Resource):
            player = game.players[seat]
            blocked = sum((v in player.settlements) + 2 * (v in player.cities) for v in tile.vertices)
            if blocked:
                income[tile.resource] -= blocked * (6 - abs(7 - tile.number))
        return income

    def _seat_value(self, game, seat):
        player = game.players[seat]
        return self._value(game, seat) + self.weights[5] * 3 * player.knights

    def _seat_hand_parts(self, game, seat):
        """Exact left-to-right IEEE-754 components of ``_seat_value`` independent of ``player.resources``."""
        player = game.players[seat]
        w = self.weights
        k_bonus = w[5] * 3 * player.knights
        race_bonus = self._race_value(game, seat) if getattr(self, 'race', False) else 0.0
        if player.points >= 10:
            return None, 100000. + k_bonus + race_bonus
        income = self._income_readonly(game, seat)
        production = sum(WEIGHTS[r] * (n + w[7] * math.sqrt(n)) for r, n in income.items())
        ports = sum((income[r] - 5) * (4 / game.trade_rate(seat, r) - 1) for r in _RESOURCES if income[r] > 5)
        development = sum(6 if card == 'victory_point' else 3 for card, _ in player.development)
        p01 = w[0] * player.points + w[1] * production
        t3 = w[3] * self._geometry(game, seat)
        t4 = w[4] * ports
        t5 = w[5] * development
        return (p01, t3, t4, t5, k_bonus, race_bonus), None

    def _eval_hand_parts(self, parts, const_val, resources):
        if parts is None:
            return const_val
        p01, t3, t4, t5, k_bonus, race_bonus = parts
        w2 = self.weights[2]
        hand = sum(WEIGHTS[r] * (1.6 * min(n, 3) + .45 * max(n - 3, 0)) for r, n in resources.items())
        discard = .5 * max(sum(resources.values()) - 7, 0)
        val = (p01 + w2 * hand - discard + t3 + t4 + t5) + k_bonus
        return val + race_bonus if race_bonus else val

    def _score(self, game, seat):
        self._scoring = True
        try:
            mine = self._seat_value(game, seat)
            threat = max(self._seat_value(game, s) for s in range(len(game.players)) if s != seat)
        finally:
            self._scoring = False
        return mine - LAMBDA * threat

    def _world(self, view):
        """Public projection with opponents' estimated hands and the real robber."""
        game = public_projection(view)
        game.robber_tile = view.robber_tile
        estimates = resource_estimates(view.events)
        for s, player in enumerate(game.players):
            if s == view.seat:
                continue
            player.resources = {r: estimates[s][r] for r in _RESOURCES}
            player.development = [('knight', -1)] * view.players[s].development_count
        return game

    def _plan_value(self, game, seat):
        """My best fitted value over at most two builds or a card purchase, as on my next turn.

        Used for hand-shaping decisions (trade answers, discards) so that keeping
        the cards for an affordable build counts, not just their resource weights.
        """
        best = self._seat_value(game, seat)
        if game.winner is not None:
            return best
        p0 = game.players[seat]
        if not (p0.can_afford('road') or p0.can_afford('settlement')
                or (p0.can_afford('city') and len(p0.cities) < 4 and p0.settlements)
                or (game.deck and p0.can_afford('development'))):
            return best
        start = self._copy(game)
        start.phase, start.current, start.rolled = 'actions', seat, 6
        frontier = [start]
        for depth in range(2):
            successors = []
            for state in frontier:
                if state.winner is not None:
                    continue
                p = state.players[seat]
                if state.deck and p.can_afford('development'):
                    child = state.clone(copy_seats=(seat,))
                    child.players[seat].pay('development')
                    best = max(best, self._seat_value(child, seat) + self.purchase_value)
                if p.can_afford('road'):
                    for edge in state._legal_roads(seat):
                        child = state.clone()
                        child.apply_trusted(seat, {'type': 'build_road', 'edge': list(edge)})
                        best = max(best, self._seat_value(child, seat))
                if p.can_afford('settlement'):
                    for vertex in state._legal_settlements(seat):
                        child = state.clone()
                        child.apply_trusted(seat, {'type': 'build_settlement', 'vertex': vertex})
                        best = max(best, self._seat_value(child, seat))
                        if depth == 0:
                            successors.append(child)
                if p.can_afford('city') and len(p.cities) < 4:
                    for vertex in sorted(p.settlements):
                        child = state.clone()
                        child.apply_trusted(seat, {'type': 'build_city', 'vertex': vertex})
                        best = max(best, self._seat_value(child, seat))
                        if depth == 0:
                            successors.append(child)
            frontier = successors
        return best

    def _hand_score(self, game, seat):
        self._scoring = True
        try:
            mine = self._plan_value(game, seat)
            threat = max(self._seat_value(game, s) for s in range(len(game.players)) if s != seat)
        finally:
            self._scoring = False
        return mine - LAMBDA * threat

    @staticmethod
    def _copy(game):
        return game.clone()

    # --------------------------------------------------- move evaluation
    def _steal_value(self, game, seat, victim, _base_vals=None, _parts=None):
        hand = game.players[victim].resources
        total = sum(hand.values())
        if total <= 0:
            if _base_vals is not None:
                mine = _base_vals[seat]
                threat = max(_base_vals[s] for s in range(len(_base_vals)) if s != seat)
                return mine - LAMBDA * threat
            return self._score(game, seat)
        was_scoring = self._scoring
        self._scoring = True
        try:
            n_players = len(game.players)
            if _base_vals is None:
                _base_vals = [self._seat_value(game, s) for s in range(n_players)]
            if _parts is None:
                seat_parts, seat_const = self._seat_hand_parts(game, seat)
                vic_parts, vic_const = self._seat_hand_parts(game, victim)
            else:
                seat_parts, seat_const = _parts[seat]
                vic_parts, vic_const = _parts[victim]
            other_max = max((_base_vals[s] for s in range(n_players) if s != seat and s != victim), default=-math.inf)
            seat_hand = game.players[seat].resources
            expected = 0.0
            for r in _RESOURCES:
                hv = hand[r]
                if hv <= 0:
                    continue
                hs = seat_hand[r]
                hand[r] = hv - 1
                seat_hand[r] = hs + 1
                try:
                    mine = self._eval_hand_parts(seat_parts, seat_const, seat_hand)
                    vic_val = self._eval_hand_parts(vic_parts, vic_const, hand)
                finally:
                    hand[r] = hv
                    seat_hand[r] = hs
                threat = vic_val if vic_val >= other_max else other_max
                expected += hv / total * (mine - LAMBDA * threat)
            return expected
        finally:
            self._scoring = was_scoring

    def _victims(self, game, seat, tile_index):
        occupied = game.occupied()
        return sorted({occupied[v] for v in game.board.tiles[tile_index].vertices
                       if v in occupied and occupied[v] != seat
                       and sum(game.players[occupied[v]].resources.values()) > 0})

    def _robber_value(self, game, seat, tile_index):
        old_robber = game.robber_tile
        game.robber_tile = tile_index
        was_scoring = self._scoring
        self._scoring = True
        try:
            victims = self._victims(game, seat, tile_index)
            n_players = len(game.players)
            if not victims:
                mine = self._seat_value(game, seat)
                threat = max(self._seat_value(game, s) for s in range(n_players) if s != seat)
                return mine - LAMBDA * threat
            parts = [self._seat_hand_parts(game, s) for s in range(n_players)]
            base_vals = [
                self._eval_hand_parts(parts[s][0], parts[s][1], game.players[s].resources)
                for s in range(n_players)
            ]
            return max(self._steal_value(game, seat, v, _base_vals=base_vals, _parts=parts) for v in victims)
        finally:
            game.robber_tile = old_robber
            self._scoring = was_scoring

    def _best_robber(self, game, seat, tiles):
        return max(tiles, key=lambda t: self._robber_value(game, seat, t))

    def _knight_value(self, game, seat):
        child = self._copy(game)
        player = child.players[seat]
        player.development.remove(next(c for c in player.development if c[0] == 'knight'))
        player.knights += 1
        child.largest_army_holder = award_holder([p.knights for p in child.players], 3, child.largest_army_holder)
        for i, p in enumerate(child.players):
            p.largest_army = i == child.largest_army_holder
        tiles = [i for i in range(len(child.board.tiles)) if i != child.robber_tile]
        return max(self._robber_value(child, seat, t) for t in tiles)

    def _monopoly_value(self, game, seat, resource):
        child = self._copy(game)
        for s, p in enumerate(child.players):
            if s != seat:
                child.players[seat].resources[resource] += p.resources[resource]
                p.resources[resource] = 0
        return self._score(child, seat)

    def _plenty_value(self, game, seat, resources):
        child = self._copy(game)
        for r in resources:
            child.players[seat].resources[Resource(r)] += 1
        return self._score(child, seat)

    def _development_value(self, game, seat, action):
        card = action['card']
        child = self._copy(game)
        owned = child.players[seat].development
        held = next((c for c in owned if c[0] == card), None)
        if held is not None:
            owned.remove(held)
        if card == 'knight':
            child.players[seat].development.append(held)  # _knight_value removes it
            return self._knight_value(child, seat)
        if card == 'monopoly':
            return self._monopoly_value(child, seat, Resource(action['resource']))
        if card == 'year_of_plenty':
            return self._plenty_value(child, seat, action['resources'])
        return None  # Road Building stays with the build search

    def _trade_value(self, game, seat, offer):
        child = self._copy(game)
        me, owner = child.players[seat], child.players[offer['owner']]
        for r, n in offer['give'].items():
            owner.resources[Resource(r)] -= n
            me.resources[Resource(r)] += n
        for r, n in offer['receive'].items():
            me.resources[Resource(r)] -= n
            owner.resources[Resource(r)] += n
        return self._hand_score(child, seat)

    # ------------------------------------------------------------ choice
    def choose(self, view, seat):
        actions = list(view.actions)
        kinds = {a['type'] for a in actions}
        if view.phase in ('setup_settlement', 'setup_road', 'free_roads', 'actions', 'roll'):
            return super().choose(view, seat)  # build search; non-build moves reach _fallback
        game = self._world(view)
        if 'reject_trade' in kinds:
            accept = next((a for a in actions if a['type'] == 'accept_trade'), None)
            reject = next(a for a in actions if a['type'] == 'reject_trade')
            if accept is not None and self._trade_value(game, seat, view.trade_offer) > self._hand_score(game, seat):
                return accept
            return reject
        if 'discard' in kinds:
            def kept(action):
                child = self._copy(game)
                child.players[seat].resources[Resource(action['resource'])] -= 1
                return self._hand_score(child, seat)
            return max((a for a in actions if a['type'] == 'discard'), key=kept)
        if 'move_robber' in kinds:
            tiles = [a['tile'] for a in actions if a['type'] == 'move_robber']
            return {'type': 'move_robber', 'tile': self._best_robber(game, seat, tiles)}
        if 'steal' in kinds:
            return max((a for a in actions if a['type'] == 'steal'),
                       key=lambda a: self._steal_value(game, seat, a['victim']))
        return super().choose(view, seat)

    def _fallback(self, view, seat):
        actions = list(view.actions)
        if view.phase == 'roll':
            roll = next(a for a in actions if a['type'] == 'roll')
            knight = next((a for a in actions if a['type'] == 'play_development' and a['card'] == 'knight'), None)
            if knight is None:
                return roll
            tile = view.board.tiles[view.robber_tile]
            mine = view.players[seat]
            blocked = tile.number is not None and any(v in mine.settlements or v in mine.cities for v in tile.vertices)
            game = self._world(view)
            if blocked and self._knight_value(game, seat) > self._score(game, seat):
                return knight
            return roll
        if view.phase == 'actions':
            # The turn search found nothing better than ending the turn. Score
            # each development play by the position it leads to instead of the
            # inherited random choice.
            game = self._world(view)
            best, best_value = None, self._score(game, seat)
            for candidate in actions:
                if candidate['type'] != 'play_development':
                    continue
                value = self._development_value(game, seat, candidate)
                if value is not None and value > best_value:
                    best, best_value = candidate, value
            if best is not None:
                return best
            end = next((a for a in actions if a['type'] == 'end_turn'), None)
            if end is not None:
                return end
        return super()._fallback(view, seat)


# ---------------------------------------------------------------- version 2
# Three additions to the same shared score, each switchable so a screen can
# attribute its effect. All constants were fixed before any game.
RACE_DISCOUNT = .5   # value of an award reached in k more steps: 2 points * RACE_DISCOUNT**k
OFFER_MARGIN = .25   # minimum expected score gain before an offer is sent


class SharedScorePlanner(UnifiedPlanner):
    """``planner_unified`` plus award races, opponent-aware builds and trade offers.

    - ``race``: every seat's value counts progress toward Longest Road and
      Largest Army it does not hold, so building toward an award, and an
      opponent closing in on one, both move the score.
    - ``block``: the turn search ranks builds by the shared score
      ``V(me) - LAMBDA * max V(opponent)`` instead of ``V(me)``, so a road or
      settlement that takes a leader's best site counts.
    - ``offers``: when the turn would otherwise end, propose the one-card or
      two-for-one exchange with the highest expected score gain, weighting
      each by the card-counted chance the recipient holds the requested card.
      At most one offer per turn.
    """

    race = block = offers = True
    offer_margin = OFFER_MARGIN

    # ------------------------------------------------------------ scoring
    def _road_lengths(self, game):
        occupied = game.occupied()
        return [longest_road(p.roads, {v for v, owner in occupied.items() if owner != s})
                for s, p in enumerate(game.players)]

    def _race_value(self, game, seat):
        player, points = game.players[seat], self.weights[0]
        bonus = 0.
        if game.longest_road_holder != seat and len(player.roads) < 15:
            lengths = self._road_lengths(game)
            holder = game.longest_road_holder
            gap = (5 if holder is None else lengths[holder] + 1) - lengths[seat]
            if 1 <= gap <= 3:
                bonus += 2 * points * RACE_DISCOUNT ** gap
        if game.largest_army_holder != seat:
            holder = game.largest_army_holder
            gap = (3 if holder is None else game.players[holder].knights + 1) - player.knights
            # Only known cards count: estimated opponent cards are placeholders (turn -1).
            held = sum(card == 'knight' and turn >= 0 for card, turn in player.development)
            if 1 <= gap <= 3:
                bonus += 2 * points * RACE_DISCOUNT ** max(gap - held, 0) * .75
        return bonus

    def _seat_value(self, game, seat):
        value = super()._seat_value(game, seat)
        return value + self._race_value(game, seat) if self.race else value

    def _leaf(self, game, seat):
        if self.block:
            mine = self._seat_value(game, seat)
            threat = max(self._seat_value(game, s) for s in range(len(game.players)) if s != seat)
            return mine - LAMBDA * threat
        if self.race:
            return self._value(game, seat) + self._race_value(game, seat)
        return self._value(game, seat)

    # ------------------------------------------------------------- offers
    def _offer_allowed(self, game, seat, recipient):
        return True

    def _offer_gain(self, game, child, seat, recipient, gain, chance):
        return gain

    def _best_offer(self, view, seat):
        game = self._world(view)
        n_players = len(game.players)
        self._scoring = True
        try:
            mine_base = self._plan_value(game, seat)
            opp_parts = {s: self._seat_hand_parts(game, s) for s in range(n_players) if s != seat}
            opp_base = {
                s: self._eval_hand_parts(opp_parts[s][0], opp_parts[s][1], game.players[s].resources)
                for s in opp_parts
            }
        finally:
            self._scoring = False
        base = mine_base - LAMBDA * max(opp_base.values())
        hand = game.players[seat].resources
        best, best_gain = None, self.offer_margin
        # Performance only: the offerer's own next-turn plan value depends on its own
        # hand and the board, not on which opponent supplies the card, so it is
        # computed once per (give, receive, count) and reused across recipients.
        plans = {}
        self._offer_base_plans = {}
        try:
            for receive in _RESOURCES:
                for give in _RESOURCES:
                    if give == receive:
                        continue
                    for count in (1, 2):
                        if hand[give] < count:
                            continue
                        for recipient in range(n_players):
                            if recipient == seat or not self._offer_allowed(game, seat, recipient):
                                continue
                            held = game.players[recipient].resources[receive]
                            chance = min(1., held)
                            if chance <= 0:
                                continue
                            offer = {'owner': seat, 'give': {give.value: count}, 'receive': {receive.value: 1}}
                            key = (give, receive, count)
                            rec_hand = game.players[recipient].resources
                            old_rec_r, old_rec_g = rec_hand[receive], rec_hand[give]
                            rec_hand[receive] = max(held - 1, 0)
                            rec_hand[give] = old_rec_g + count
                            try:
                                rec_val = self._eval_hand_parts(opp_parts[recipient][0], opp_parts[recipient][1], rec_hand)
                            finally:
                                rec_hand[receive] = old_rec_r
                                rec_hand[give] = old_rec_g
                            other_max = max((opp_base[s] for s in opp_base if s != recipient), default=-math.inf)
                            threat = rec_val if rec_val >= other_max else other_max
                            child = None
                            if key not in plans:
                                child = game.clone(copy_seats=(seat, recipient))
                                child.players[recipient].resources[receive] = max(held - 1, 0)
                                child.players[recipient].resources[give] += count
                                child.players[seat].resources[receive] += 1
                                child.players[seat].resources[give] -= count
                                self._scoring = True
                                try:
                                    plans[key] = self._plan_value(child, seat)
                                finally:
                                    self._scoring = False
                            gain = chance * ((plans[key] - LAMBDA * threat) - base)
                            if gain > best_gain:
                                if child is None:
                                    child = game.clone(copy_seats=(seat, recipient))
                                    child.players[recipient].resources[receive] = max(held - 1, 0)
                                    child.players[recipient].resources[give] += count
                                    child.players[seat].resources[receive] += 1
                                    child.players[seat].resources[give] -= count
                                gain = self._offer_gain(game, child, seat, recipient, gain, chance)
                            if gain > best_gain:
                                best, best_gain = (recipient, offer), gain
        finally:
            self._offer_base_plans = None
        if best is None:
            return None
        recipient, offer = best
        return {'type': 'offer_trade', 'recipient': recipient, 'give': offer['give'], 'receive': offer['receive']}

    offer_every = 1   # own turns between offers (turn numbers advance once per player turn)

    def choose(self, view, seat):
        return self._end_of_turn_offer(view, seat, super().choose(view, seat))

    def _end_of_turn_offer(self, view, seat, action):
        """The served offer step: when ``action`` ends the turn, propose the best offer instead."""
        recent = self.last_offer_turn is not None and view.turn - self.last_offer_turn < 4 * self.offer_every
        if (self.offers and view.phase == 'actions' and action.get('type') == 'end_turn'
                and self.last_offer_turn != view.turn and not (self.offer_every > 1 and recent)):
            offer = self._best_offer(view, seat)
            if offer is not None:
                self.last_offer_turn = view.turn
                return offer
        return action


class RacePlanner(SharedScorePlanner):
    block = offers = False


class BlockPlanner(SharedScorePlanner):
    race = offers = False


class OfferingPlanner(SharedScorePlanner):
    race = block = False


# ------------------------------------------------------- offer red-team fixes
# Predeclared 2026-11-02 after the red team of planner_unified_offer, before any game.
LEADER_POINTS = 8     # never offer to a seat showing this many public points
HELP_WEIGHT = LAMBDA  # weight on the recipient's own next-turn build gain
SPARSE_MARGIN = .5    # sparse arm: minimum expected gain
SPARSE_EVERY = 3      # sparse arm: at most one offer per three own turns


class GuardedOfferPlanner(OfferingPlanner):
    """Offers that do not feed a near-winner and are priced net of the recipient's gain.

    A recipient showing ``LEADER_POINTS`` or more public points is never offered
    a trade, and an offer's gain is the offerer's hand-score gain minus
    ``HELP_WEIGHT`` times the recipient's own next-turn build gain (its plan
    value on its card-counted hand).
    """

    def _offer_allowed(self, game, seat, recipient):
        return game.players[recipient].public_points < LEADER_POINTS

    def _offer_gain(self, game, child, seat, recipient, gain, chance):
        self._scoring = True
        try:
            cache = getattr(self, '_offer_base_plans', None)
            if cache is not None:
                if recipient not in cache:
                    cache[recipient] = self._plan_value(game, recipient)
                base_rec = cache[recipient]
            else:
                base_rec = self._plan_value(game, recipient)
            help_ = self._plan_value(child, recipient) - base_rec
        finally:
            self._scoring = False
        return gain - chance * HELP_WEIGHT * max(help_, 0.)


class SparseOfferPlanner(GuardedOfferPlanner):
    """The guarded offers, sent only for a clear gain and at most every third own turn."""

    offer_every = SPARSE_EVERY
    offer_margin = SPARSE_MARGIN


# Predeclared 2026-11-03 before any game (board row 6, acceptance model).
ACCEPT_PRIOR = 2.     # virtual accepted offers per recipient before any public answer


class AcceptanceOfferPlanner(GuardedOfferPlanner):
    """Guarded offers weighted by each recipient's public answer record.

    Every offer and its answer are public events. A recipient's acceptance rate is
    ``(accepted + ACCEPT_PRIOR) / (answered + ACCEPT_PRIOR)`` over the answers it
    has given to any seat this game, and an offer's gain and help penalty are scaled
    by that rate. With no answers seen it offers exactly like ``planner_offer_guard``;
    a seat that keeps refusing stops being chosen when another seat can supply the card.
    """

    _accept_rate = None

    @staticmethod
    def acceptance_rates(view):
        accepted, answered = [0] * len(view.players), [0] * len(view.players)
        for event in view.events:
            kind = event['action']['type']
            if kind in ('accept_trade', 'reject_trade'):
                answered[event['seat']] += 1
                accepted[event['seat']] += kind == 'accept_trade'
        return [(a + ACCEPT_PRIOR) / (n + ACCEPT_PRIOR) for a, n in zip(accepted, answered)]

    def _best_offer(self, view, seat):
        self._accept_rate = self.acceptance_rates(view)
        return super()._best_offer(view, seat)

    def _offer_gain(self, game, child, seat, recipient, gain, chance):
        rate = self._accept_rate[recipient]
        return super()._offer_gain(game, child, seat, recipient, gain * rate, chance * rate)


class StrictAcceptorPlanner(UnifiedPlanner):
    """Test opponent: ``planner_unified`` that accepts a trade only for a clear gain
    (hand score up by ``STRICT_ACCEPT``) and never from a seat at or above its own
    public points. A harder trading partner for screens; not a served candidate."""

    def choose(self, view, seat):
        if view.phase == 'trade_response' and view.trade_offer is not None:
            actions = list(view.actions)
            accept = next((a for a in actions if a['type'] == 'accept_trade'), None)
            reject = next((a for a in actions if a['type'] == 'reject_trade'), None)
            if reject is not None:
                game = self._world(view)
                owner = view.trade_offer['owner']
                if (accept is not None
                        and game.players[owner].public_points < game.players[seat].public_points
                        and self._trade_value(game, seat, view.trade_offer)
                        >= self._hand_score(game, seat) + STRICT_ACCEPT):
                    return accept
                return reject
        return super().choose(view, seat)


STRICT_ACCEPT = .5
