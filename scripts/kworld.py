"""K-world planning (test-time scaling) for the Release 19 seat. Opt-in arena candidates only; never served.

Release 19 is ``value_swap_seat.make_r16_vp_to_v3_seat`` on t16v3: R16-VP + value-net trade offers (TO) on the
encoder-v3 value net. Every value-net decision it makes is scored on ONE world, the card-counted estimate
(``UnifiedPlanner._world``): the public board, our exact hand, each opponent's hand as the fractional expected count
per resource from the public-history fold (``card_planner.resource_estimates``: exact public deltas; an unseen steal
between two other seats or another seat's discard moves one card's worth proportionally), each opponent's
development cards as ``('knight', -1)`` placeholders (count public) and no deck. The value net reads that world's
opponent hand slots (fractional) and, on v3, public development-card belief columns (``encoding_v3``).

``KWorldMixin`` (composed in front of the built Release 19 planner, ``attach``) replaces that one world, at the
decisions listed below, by ``K`` determinizations sampled from the same public information, scores every candidate in
every world with the planner's own unchanged scoring, and chooses by the mean P(win) across worlds.

Worlds (``sample_worlds``), from our seat's view only:

* opponent hands, dealt jointly for all opponents from one bank (``deal_hands``): each opponent's target per
  resource is the cards public information says it holds (at a trade response, the proposer's offered cards) plus
  its estimate net of those cards, rescaled to its public card count; targets are fitted to the bank (19 minus our
  hand) and the opponents x resources matrix with a bank slack row is rounded by dependent rounding. Every opponent
  gets exactly its count and its public cards, every resource the floor or the ceiling of its target (so every card
  the estimate is certain of, in any seat order), the expected count equals the target, and the bank is never
  exceeded. When every opponent's estimate is integral the posterior is a point mass: no sampling, the decision is
  today's (``point_mass``);
* opponent development cards and the deck: the unseen pool (25-card deck minus our cards minus every card played in
  public) dealt to each opponent's public count with the deck as the rest, jointly weighted so no opponent reaches 10
  points (``puct_search._allocate_unseen_dev_cards``). Opponents' card types enter the rows TO and TA encode from an
  opponent's perspective, so worlds are merged (weights summed) only when equal in every opponent's hand AND
  development cards; the merged set scores exactly as the K unmerged samples of weight 1/K (tested);
* the RNG: ``sha256(salt, seat, turn, phase, len(events))``, where ``salt`` is the per-game planner RNG's state at
  construction (the arena's derived seed). Games stay reproducible, and a decision's worlds are a function of public
  information and our own cards only.

Decisions with K-world treatment (all others are Release 19's, unchanged):

* actions-phase plan choice: every ``_score_sequences`` call (the served/union plans, E settlement and road plans,
  D1 purchases, D2 dev-card plays and knight steals, the pre-roll knight test). Candidates are generated on the
  estimated world as today; each is replayed and scored in every world (illegal in a world: that world is left out
  of its mean); value = logit(mean P(win)) (or mean - ``pen`` x SD), so every downstream margin, prior penalty and
  road bias keeps its units;
* TO offers (``ranked_offers``): each (shape, recipient) scored in every world, an offer the recipient cannot accept
  there contributing zero gain for both sides; our and the recipient's gains are averaged before Release 19's
  qualification rule (our gain > 0, recipient gain <= our gain);
* TA answers (value arm): our and the proposer's gains averaged over the worlds before the release's rule.

Not changed: setup (value placement rollouts, N=6), robber, steals outside a D2 plan, discards, monopoly choice.

Second scaling axis: ``width`` x ``depth`` of the joint-policy beam that adds candidate plans (``hybrid_serving.PICKER``
4 x 5, set on the instance's ``cfg`` copy only).

K=1 with beam 4 x 5 is Release 19 move for move (``tests/test_kworld_seat.py``); no pinned file is edited.
"""
from __future__ import annotations

import hashlib
import json
import math
import random

VERSION = 'kworld-v4'   # v2: HOLD #537 @84423770; v3: @b3d956b6 (joint rounding); v4: @5cbc28ec (two-way balanced grid)
BEAM = (4, 5)          # hybrid_serving.PICKER width x depth (Release 19)
EPS = 1e-9


def _sigmoid(x: float) -> float:
    if x == math.inf:
        return 1.0
    if x == -math.inf:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def _logit(p: float) -> float:
    return math.log(max(p, 1e-12) / max(1.0 - p, 1e-12))


# ----------------------------------------------------------------------------------------------- sampling
def point_mass(world, seat) -> bool:
    """True when every opponent's estimated hand is integral (the hand posterior is a single world)."""
    return all(abs(n - round(n)) <= EPS for s, p in enumerate(world.players) if s != seat for n in p.resources.values())


def _targets(estimate, total, known):
    """Float targets per resource: ``known`` plus the estimate net of it, rescaled to the remaining slots."""
    from catan_ai.engine import RESOURCES
    base = [float(known.get(r, 0)) for r in RESOURCES]
    if sum(base) > total:
        raise ValueError('public cards exceed the public hand size')
    slots = total - sum(base)
    rest = [max(float(estimate.get(r, 0.0)) - b, 0.0) for r, b in zip(RESOURCES, base)]
    mass = sum(rest)
    if mass <= EPS:
        rest, mass = [1.0] * len(RESOURCES), float(len(RESOURCES))
    return [b + x * slots / mass for b, x in zip(base, rest)], base


def _fit_bank(targets, publics, totals, supply):
    """Shrink, per resource, the seats' targets above their public cards so their sum fits the bank, and move the
    removed mass within each seat to resources with bank room (only for an estimate inconsistent with the bank)."""
    n_res = len(supply)
    for _ in range(8):
        over = False
        for j in range(n_res):
            need = sum(t[j] for t in targets)
            free = sum(t[j] - k[j] for t, k in zip(targets, publics))
            if need > supply[j] + EPS and free > EPS:
                over = True
                cut = min(need - supply[j], free)
                for t, k in zip(targets, publics):
                    t[j] -= cut * (t[j] - k[j]) / free
        if not over:
            return targets
        for t, total in zip(targets, totals):
            missing = total - sum(t)
            room = [max(supply[j] - sum(u[j] for u in targets), 0.0) for j in range(n_res)]
            if missing > EPS and sum(room) > EPS:
                for j in range(n_res):
                    t[j] += missing * room[j] / sum(room)
    return targets


def _round_matrix(rng, m, unit=1):
    """Dependent rounding of a nonnegative integer matrix in units of 1/``unit`` whose row and column sums are whole
    cards: every entry ends at
    its floor or ceiling, every row and column sum is kept, and every entry's expectation is its value (cycle
    rounding on the bipartite graph of fractional entries, Gandhi et al. 2006)."""
    rows, cols = len(m), len(m[0])

    def frac(i, j):
        return m[i][j] % unit != 0
    while True:
        start = next(((i, j) for i in range(rows) for j in range(cols) if frac(i, j)), None)
        if start is None:
            return m
        path, seen = [('r', start[0])], {('r', start[0]): 0}
        prev = None
        node = ('r', start[0])
        while True:
            if node[0] == 'r':
                i = node[1]
                j = next(j for j in range(cols) if frac(i, j) and (i, j) != prev)
                edge, nxt = (i, j), ('c', j)
            else:
                j = node[1]
                i = next(i for i in range(rows) if frac(i, j) and (i, j) != prev)
                edge, nxt = (i, j), ('r', i)
            path.append(edge)
            prev = edge
            if nxt in seen:
                cycle = path[2 * seen[nxt] + 1::2]   # the edges since nxt (nodes sit at even positions)
                break
            seen[nxt] = len(path) // 2
            path.append(nxt)
            node = nxt
        plus, minus = cycle[0::2], cycle[1::2]

        def up(e):
            return unit - m[e[0]][e[1]] % unit

        def down(e):
            return m[e[0]][e[1]] % unit
        alpha = min([up(e) for e in plus] + [down(e) for e in minus])
        beta = min([down(e) for e in plus] + [up(e) for e in minus])
        step = alpha if rng.random() < beta / (alpha + beta) else -beta
        for e in plus:
            m[e[0]][e[1]] += step
        for e in minus:
            m[e[0]][e[1]] -= step


GRID = 1 << 20   # rational targets are balanced on a 1/GRID grid before rounding


def _balanced(targets, publics, totals, bank):
    """The float targets as an exact integer matrix on a 1/GRID grid, balanced in both dimensions: every row sums to
    its hand count, no entry falls below its public cards, every column sums to at most its bank count, and the bank
    slack row (appended) is nonnegative with every column summing to its (integer) bank count. Floors on the grid,
    then each row's missing units go to columns with bank room (largest remainder first); a column over its bank gives
    units back from the rows with most above their public cards first. A feasible table (hands fit the bank) is
    always balanced."""
    rows, cols = len(targets), len(bank)
    lo = [[int(k) * GRID for k in pub] for pub in publics]
    def grid(x):   # float noise around a grid point (an integral target computed as 5.9999999...) snaps to it
        v = max(x, 0.0) * GRID
        return int(round(v)) if abs(v - round(v)) < 1e-3 else int(math.floor(v))
    units = [[max(grid(x), lo[i][j]) for j, x in enumerate(t)] for i, t in enumerate(targets)]
    rem = [[max(x, 0.0) * GRID - units[i][j] for j, x in enumerate(t)] for i, t in enumerate(targets)]
    cap = [int(round(b)) * GRID for b in bank]
    totals = [int(round(t)) for t in totals]
    for j in range(cols):   # columns over the bank give units back
        over = sum(units[i][j] for i in range(rows)) - cap[j]
        while over > 0:
            i = max(range(rows), key=lambda i: (units[i][j] - lo[i][j], -i))
            if units[i][j] <= lo[i][j]:
                raise ValueError('public cards exceed the bank')
            take = min(over, units[i][j] - lo[i][j])
            units[i][j] -= take
            over -= take
    for i in range(rows):   # rows short of their count take units where the bank has room
        short = totals[i] * GRID - sum(units[i])
        while short > 0:
            room = [cap[j] - sum(units[r][j] for r in range(rows)) for j in range(cols)]
            open_cols = [j for j in range(cols) if room[j] > 0]
            if not open_cols:
                raise ValueError('hands exceed the bank')
            j = max(open_cols, key=lambda j: (rem[i][j], -j))
            give = min(short, room[j])
            units[i][j] += give
            rem[i][j] = -1.0
            short -= give
        while short < 0:   # a row over its count (public cards dominate): drop units above its public cards
            j = max(range(cols), key=lambda j: (units[i][j] - lo[i][j], -j))
            drop = min(-short, units[i][j] - lo[i][j])
            if drop <= 0:
                raise ValueError('public cards exceed the public hand size')
            units[i][j] -= drop
            short += drop
    units.append([cap[j] - sum(units[i][j] for i in range(rows)) for j in range(cols)])
    return units


def deal_hands(rng, estimates, totals, supply, known=None):
    """Hands for several seats from one shared bank, jointly: each seat's targets (``_targets``: public cards plus
    its estimate rescaled to its public count), fitted to the bank, are rounded by dependent rounding of the
    seats x resources matrix with a bank slack row. Every seat gets exactly its count and at least its public cards,
    each resource the floor or the ceiling of its target (so every card the estimate is certain of), the expected
    count equals the target, and no resource exceeds the bank. ``supply`` (bank after our hand) is not modified."""
    from catan_ai.engine import RESOURCES
    known = known or [{} for _ in estimates]
    targets, publics = [], []
    for est, total, kn in zip(estimates, totals, known):
        t, b = _targets(est, total, kn)
        targets.append(t)
        publics.append(b)
    bank = [supply[r] for r in RESOURCES]
    targets = _fit_bank(targets, publics, list(totals), bank)
    matrix = _balanced(targets, publics, list(totals), bank)
    _round_matrix(rng, matrix, GRID)
    hands = [{r: row[j] // GRID for j, r in enumerate(RESOURCES)} for row in matrix[:-1]]
    for h, total, kn in zip(hands, totals, known):
        if sum(h.values()) != total or any(h[r] < c for r, c in kn.items()):
            raise AssertionError('dependent rounding broke a count or a public card')
    return hands


def sample_hand(rng, estimate, total, supply, known=None):
    """One seat's hand (``deal_hands`` with a single seat); ``supply`` is updated in place."""
    (hand,) = deal_hands(rng, [estimate], [total], supply, [known or {}])
    for r, c in hand.items():
        supply[r] -= c
    return hand


def decision_seed(salt: str, view, seat) -> int:
    key = json.dumps([VERSION, salt, seat, view.turn, view.phase, len(view.events)])
    return int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)


def sample_worlds(base_world, view, seat, k: int, salt: str, merge: bool = True):
    """[(weight, world)]: ``k`` determinizations of ``base_world`` (the estimated world of ``view``), each of weight
    1/k, merged (weights summed) when equal in every opponent's hand and development cards (``merge``). Reads ``view`` (public fields and our own cards) and ``base_world`` only."""
    from catan_ai.belief import BeliefFailure
    from catan_ai.engine import RESOURCES, Resource
    from catan_ai.puct_search import _allocate_unseen_dev_cards, _own_turn_public_points, unseen_cards
    rng = random.Random(decision_seed(salt, view, seat))
    n = len(base_world.players)
    known = {}
    offer = getattr(view, 'trade_offer', None)
    if view.phase == 'trade_response' and offer is not None and offer.get('owner') not in (None, seat):
        known[offer['owner']] = {Resource(r): c for r, c in offer['give'].items()}
    unseen = unseen_cards(view, seat)
    points = _own_turn_public_points(view)
    specs = []
    for s in range(n):
        if s != seat:
            d = view.players[s].development_count
            specs.append((s, d, d if points[s] is None else min(d, max(0, 9 - points[s]))))
    merged = {}
    for _ in range(k):
        world = base_world.clone()
        supply = {r: 19 - world.players[seat].resources[r] for r in RESOURCES}
        opps = [s for s in range(n) if s != seat]
        dealt = deal_hands(rng, [base_world.players[s].resources for s in opps],
                           [view.players[s].resource_count for s in opps], supply, [known.get(s, {}) for s in opps])
        for s, hand in zip(opps, dealt):
            world.players[s].resources = hand
        try:
            hands, deck = _allocate_unseen_dev_cards(rng, unseen, specs)
        except BeliefFailure:
            hands, deck = {}, None
        for s, held in hands.items():
            world.players[s].development = held
        if deck is not None and base_world.deck:
            world.deck = deck or list(base_world.deck)
        # Merged only when equal in everything a score can read: every opponent's hand and development cards (TO and
        # TA encode rows from an opponent's perspective, where its own card types enter). The deck enters no score.
        key = tuple((tuple(world.players[s].resources[r] for r in RESOURCES), tuple(sorted(world.players[s].development)))
                    for s in range(n) if s != seat)
        if not merge:
            key = len(merged)
        if key in merged:
            merged[key][0] += 1
        else:
            merged[key] = [1, world]
    return [(w / k, world) for w, world in merged.values()]


# ----------------------------------------------------------------------------------------------- planner
class KWorldMixin:
    """In front of the built Release 19 planner class; ``KW`` None (or K=1) is Release 19 action for action."""

    KW: dict | None = None
    KW_MERGE = True   # tests compare with the unmerged oracle

    def _kw_state(self):
        if not hasattr(self, 'kw_stats'):
            self.kw_stats = {'plan_calls': 0, 'plan_sampled': 0, 'offer_calls': 0, 'offer_sampled': 0,
                             'answer_calls': 0, 'answer_sampled': 0, 'answer_flips': 0, 'point_mass': 0,
                             'worlds_distinct': 0, 'foreign_base': 0}
            self._kw_cache = None
        return self.kw_stats

    def admission_identity(self):
        ident = super().admission_identity()
        kw = self.KW or {}
        ident['kworld'] = (f"{VERSION}: K={kw.get('k', 1)} beam={self.cfg['width']}x{self.cfg['depth']} "
                           f"agg=mean-{kw.get('pen', 0.0)}sd")
        return ident

    def _kw_k(self) -> int:
        return int((self.KW or {}).get('k', 1))

    def _kw_worlds(self, view, seat):
        """(estimated world, [(weight, world)] or None for a point mass) of this decision, cached per decision."""
        self._kw_state()
        # The cache holds the view itself (a strong reference: its id cannot be reused while cached) and is hit only by
        # that same object at the same coordinates.
        key = (seat, view.turn, view.phase, len(view.events))
        cache = self._kw_cache
        if cache is not None and cache[0] is view and cache[1] == key:
            return cache[2], cache[3]
        base = self._world(view)
        if point_mass(base, seat):
            self.kw_stats['point_mass'] += 1
            worlds = None
        else:
            worlds = sample_worlds(base, view, seat, self._kw_k(), self.kw_salt, self.KW_MERGE)
            self.kw_stats['worlds_distinct'] += len(worlds)
        self._kw_cache = (view, key, base, worlds)
        return base, worlds

    # -------------------------------------------------------------------------------- plan scoring
    def _score_sequences(self, view, seat, seqs, base_world=None):
        if self._kw_k() <= 1:
            return super()._score_sequences(view, seat, seqs, base_world)
        stats = self._kw_state()
        stats['plan_calls'] += 1
        base, worlds = self._kw_worlds(view, seat)
        if base_world is not None and any(base_world.players[s].resources != base.players[s].resources
                                          for s in range(len(base.players))):
            stats['foreign_base'] += 1   # a caller's modified world: score it as today
            return super()._score_sequences(view, seat, seqs, base_world)
        if worlds is None:
            return super()._score_sequences(view, seat, seqs, base_world)
        stats['plan_sampled'] += 1
        pen = float((self.KW or {}).get('pen', 0.0))
        acc = {}
        for weight, world in worlds:
            for seq, value, after in super()._score_sequences(view, seat, seqs, world):
                row = acc.setdefault(id(seq), [seq, [], after])
                row[1].append((weight, _sigmoid(value)))
        out = []
        for seq in seqs:
            row = acc.get(id(seq))
            if row is None:
                continue
            total = sum(w for w, _ in row[1])
            mean = sum(w * p for w, p in row[1]) / total
            if mean >= 1.0:
                value = math.inf
            else:
                if pen:
                    sd = math.sqrt(max(sum(w * (p - mean) ** 2 for w, p in row[1]) / total, 0.0))
                    mean = mean - pen * sd
                value = _logit(mean)
            out.append((seq, value, row[2]))
        return out

    # -------------------------------------------------------------------------------- TO offers
    def ranked_offers(self, view, seat):
        if self._kw_k() <= 1 or getattr(self, 'VH', None) != 'to':
            return super().ranked_offers(view, seat)
        stats = self._kw_state()
        stats['offer_calls'] += 1
        base, worlds = self._kw_worlds(view, seat)
        if worlds is None:
            return super().ranked_offers(view, seat)
        stats['offer_sampled'] += 1
        return to_ranked_worlds(self, base, worlds, seat)

    # -------------------------------------------------------------------------------- TA answers
    def choose(self, view, seat):
        served = super().choose(view, seat)
        if self._kw_k() <= 1 or getattr(self, 'TA', None) != 'value':
            return served
        from scripts import trade_answers_r15 as ta
        options = ta.answer_options(view)
        if options is None:
            return served
        stats = self._kw_state()
        stats['answer_calls'] += 1
        _, worlds = self._kw_worlds(view, seat)
        if worlds is None:
            return served
        stats['answer_sampled'] += 1
        ours = owners = 0.0
        try:
            for weight, world in worlds:
                self._world = lambda _view, w=world: w.clone()
                got = ta.value_answer(self, view, seat)
                ours += weight * got['our_gain']
                owners += weight * got['owner_gain']
        finally:
            del self._world
        answer = options[0] if ours > 0 and owners <= ours + ta.VALUE_MARGIN else options[1]
        stats['answer_flips'] += answer != served
        return answer


def to_ranked_worlds(planner, base, worlds, seat):
    """``value_heuristics_r16.to_ranked`` over weighted worlds: per (shape, recipient) the gains are averaged over the
    worlds (zero where the recipient lacks the requested card), then Release 19's rule and ranking apply."""
    from catan_ai.engine import RESOURCES
    from scripts.value_heuristics_r16 import TO_MARGIN, probs
    n = len(base.players)
    hand = base.players[seat].resources
    shapes = []
    for give in planner._gives(hand):
        for get in RESOURCES:
            if get not in give:
                shapes.append((give, get))
    pairs, plan = [], []
    for wi, (_, world) in enumerate(worlds):
        recs = [r for r in range(n) if r != seat]
        start = len(pairs)
        pairs += [(world, seat)] + [(world, r) for r in recs]
        base_idx = (start, {r: start + 1 + i for i, r in enumerate(recs)})
        for give, get in shapes:
            for rec in recs:
                if world.players[rec].resources[get] < 1:
                    continue
                child = world.clone()
                me, other = child.players[seat].resources, child.players[rec].resources
                for r, k in give.items():
                    me[r] -= k
                    other[r] += k
                me[get] += 1
                other[get] -= 1
                plan.append((wi, give, get, rec, base_idx, len(pairs)))
                pairs += [(child, seat), (child, rec)]
    p = probs(planner, pairs)
    gains = {}
    for wi, give, get, rec, (us0, rec0), i in plan:
        w = worlds[wi][0]
        key = (tuple(sorted((r.value, k) for r, k in give.items())), get.value)
        g = gains.setdefault((key, rec), [0.0, 0.0, give])
        g[0] += w * (p[i] - p[us0])
        g[1] += w * (p[i + 1] - p[rec0[rec]])
    order, best = [], {}
    for give, get in shapes:
        key = (tuple(sorted((r.value, k) for r, k in give.items())), get.value)
        if key in best:
            continue
        order.append(key)
        best[key] = None
        for rec in range(n):
            g = gains.get((key, rec))
            if g is None:
                continue
            ours, theirs = g[0], g[1]
            if ours > TO_MARGIN and theirs <= ours and (best[key] is None or ours > best[key][0]):
                best[key] = (ours, {'type': 'offer_trade', 'recipient': rec,
                                    'give': {r.value: k for r, k in give.items()}, 'receive': {get.value: 1}})
    out = [best[k] for k in order if best[k] is not None]
    out.sort(key=lambda t: -t[0])
    return out


# ----------------------------------------------------------------------------------------------- composition
_CLASSES: dict = {}


def parse(spec: str) -> dict:
    """'kw4b8x5' (optionally 'p0.5' for the SD penalty) -> {'k': 4, 'width': 8, 'depth': 5, 'pen': 0.0}."""
    import re
    m = re.fullmatch(r'kw(\d+)b(\d+)x(\d+)(?:p([0-9.]+))?', spec)
    if not m:
        raise ValueError(f'bad k-world spec {spec!r}')
    k, width, depth = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not (1 <= k <= 64 and 1 <= width <= 32 and 1 <= depth <= 12):
        raise ValueError(f'k-world spec out of range {spec!r}')
    return {'k': k, 'width': width, 'depth': depth, 'pen': float(m.group(4) or 0.0)}


def label(cfg: dict) -> str:
    pen = f"p{cfg['pen']:g}" if cfg.get('pen') else ''
    return f"kw{cfg['k']}b{cfg['width']}x{cfg['depth']}{pen}"


def attach(bot, cfg: dict, rng):
    """Recompose a built Release 19 planner in place (constructor, RNG draws and weights untouched). ``rng`` is the
    planner's per-game RNG; its state (read, never drawn from) salts every decision's worlds."""
    key = (type(bot), label(cfg))
    if key not in _CLASSES:
        _CLASSES[key] = type(f'KWorld_{label(cfg)}_{type(bot).__name__}', (KWorldMixin, type(bot)), {'KW': dict(cfg)})
    bot.__class__ = _CLASSES[key]
    bot.kw_salt = hashlib.sha256(repr(rng.getstate()).encode()).hexdigest()[:32]
    bot.cfg = dict(bot.cfg, width=cfg['width'], depth=cfg['depth'])
    bot._kw_state()
    return bot
