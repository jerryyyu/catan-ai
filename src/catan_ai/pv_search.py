"""PV search v2: the served search proposes, a learned afterstate value decides.

Shared by the data generator (``scripts/pv2_data.py``) and the bot, so training
and play see the same candidates and the same features (model audit fix 1/4):

- ``candidate_sequences``: "end the turn now" plus, for each first move the served
  turn search tried, its best continuation by the served score; the ``k`` best by
  that score are kept. Sequences are built on the public projection exactly as
  the served search does.
- ``afterstate_encoding``: replays a sequence on the card-counted world built from
  the chooser's view and encodes the resulting position with encoder v2. A
  development purchase is averaged over the standard deck prior (14/5/2/2/2), so
  it cannot reveal the hidden deck.

``PVSearchPlanner`` (``planner_pv2``) plays the candidate whose afterstate the
frozen value MLP rates highest; every other decision is served. It is registered
only once a model passes its predeclared within-decision gate.
"""
import json
import math

from .encoding import encode_world, encode_world_purchase_variants
from .tactical import public_projection
from .turn_encoder import TurnRootEncoder
from .unified_planner import AcceptanceOfferPlanner

DECK_PRIOR = (('knight', 14), ('victory_point', 5), ('road_building', 2), ('year_of_plenty', 2), ('monopoly', 2))
REPLACEABLE = ('build_city', 'build_settlement', 'build_road', 'bank_trade', 'buy_development', 'end_turn')


def served_sequences(planner, view, seat):
    """The served turn search, keeping the best-scoring sequence for each first move.

    When the served ``choose`` has just searched this same view, its tree is reused (it records the
    best sequence per first move with identical root, cap, order and tie-breaking)."""
    memo = getattr(planner, '_served_tree', None)
    if memo is not None and memo[0] == id(view) and memo[1] == seat:
        planner._served_tree = None
        return sorted(memo[2].values(), key=lambda t: -t[0])
    legal = view.legal_actions(seat)
    root = public_projection(view)
    best = {}
    frontier = [(root, [], legal)]
    nodes = 0
    for depth in range(3):
        successors = []
        for game, path, actions in frontier:
            for action in actions:
                kind = action['type']
                build = kind in {'build_city', 'build_settlement', 'build_road'}
                acquire = kind == 'bank_trade' or kind == 'play_development' and action['card'] in {'year_of_plenty', 'road_building'}
                buy = kind == 'buy_development'
                if not (build or depth == 0 and (buy or acquire)):
                    continue
                if nodes >= 128:
                    break
                nodes += 1
                child = game.clone(copy_seats=(seat,)) if buy else game.clone()
                if buy:
                    child.players[seat].pay('development')
                else:
                    child.apply_trusted(seat, action)  # action is from this state's legal set
                score = planner._leaf(child, seat) + (planner.purchase_value if buy else 0) - .01 * (depth + 1)
                seq = path + [action]
                key = json.dumps(seq[0], sort_keys=True)
                if key not in best or score > best[key][0]:
                    best[key] = (score, seq)
                if not buy and child.winner is None:
                    successors.append((score, child, seq))
        successors.sort(key=lambda row: row[0], reverse=True)
        frontier = [(game, seq, game.legal_actions(seat)) for _, game, seq in successors[:8]]
    return sorted(best.values(), key=lambda t: -t[0])


def candidate_sequences(planner, view, seat, k):
    """[] (end the turn now) followed by the ``k`` best served sequences by first move."""
    return [[]] + [seq for _, seq in served_sequences(planner, view, seat)[:k]]


def _replay(world, seat, seq):
    for action in seq:
        if action['type'] == 'buy_development':
            # The card-counted world keeps no deck (its contents are hidden), so the
            # engine's legality check would refuse every purchase; check what the
            # chooser can know: phase and affordability.
            if world.phase != 'actions' or not world.players[seat].can_afford('development'):
                return None
            world.players[seat].pay('development')
            return world, True  # the purchase ends the sequence (served search never continues past it)
        if action not in world.legal_actions(seat):
            return None
        world.apply_trusted(seat, action)  # membership just checked on this state
    return world, False


def afterstate_encoding(planner, view, seat, seq, _root_world=None, _root_encoder=None):
    """Encoder-v2 features of the position after ``seq``, from the chooser's information only.

    Returns ``None`` if the sequence is not legal on the card-counted world, and
    ``(features, won)`` otherwise, where ``won`` marks an immediate win.
    """
    if _root_world is None:
        world = planner._world(view)
    elif not seq:
        world = _root_world
    else:
        world = _root_world.clone()
    replayed = _replay(world, seat, seq) if seq else (world, False)
    if replayed is None:
        return None
    return encode_afterstate(replayed[0], replayed[1], view, seat, _root_encoder=_root_encoder)


def encode_afterstate(world, bought, view, seat, _root_encoder=None):
    """``afterstate_encoding`` of an already replayed world: ``(features, won)``."""
    if world.winner == seat:
        return None, True
    if not bought:
        if _root_encoder is not None:
            return _root_encoder.encode_afterstate(world), False
        return encode_world(world, seat), False
    total = sum(n for _, n in DECK_PRIOR)
    mixed = None
    cards = [card for card, _ in DECK_PRIOR]
    rows = (_root_encoder.encode_purchase_variants(world, cards)
            if _root_encoder is not None
            else encode_world_purchase_variants(world, seat, cards))
    for (_, n), x in zip(DECK_PRIOR, rows):
        mixed = [n / total * v for v in x] if mixed is None else [m + n / total * v for m, v in zip(mixed, x)]
    return mixed, False


class PVSearchTilesPlanner(AcceptanceOfferPlanner):
    """``planner_offer_accept`` whose own-turn builds, bank trades, purchases and ends of turn are chosen by a value net.

    The net (``tiles_value.TilesValueNet``, NumPy) scores the position after each candidate sequence. A served offer or
    development-card play is kept; when the net ends the turn, the served end-of-turn path runs (development-card
    fallback when a card is playable, then the offer step).
    """

    K = 4

    def __init__(self, rng=None):
        from .tiles_value import TILES_V1, load_tiles_value_net
        super().__init__(rng)
        self.net = load_tiles_value_net(TILES_V1)

    def _logits(self, rows):
        return [float(v) for v in self.net.logits(rows)] if rows else []

    def _pick(self, view, seat):
        """The candidate sequence with the best value: ``[]`` ends the turn, None means no candidate replayed."""
        root_world = self._world(view)
        root_enc = TurnRootEncoder(root_world, seat)
        scored = []
        for seq in candidate_sequences(self, view, seat, self.K):
            encoded = afterstate_encoding(self, view, seat, seq, _root_world=root_world, _root_encoder=root_enc)
            if encoded is not None:
                scored.append((seq, *encoded))
        logits = iter(self._logits([x for _, x, won in scored if not won]))
        best, pick = -math.inf, None
        for seq, _, won in scored:
            value = math.inf if won else next(logits)
            if value > best:
                best, pick = value, seq
        return pick

    def choose(self, view, seat):
        before = self.last_offer_turn
        served = AcceptanceOfferPlanner.choose(self, view, seat)
        if (view.phase != 'actions' or served['type'] not in REPLACEABLE
                or not any(a['type'] == 'end_turn' for a in view.actions)):
            return served
        pick = self._pick(view, seat)
        self.last_offer_turn = before
        if pick:
            return pick[0]
        if pick is None or served['type'] == 'end_turn':
            return served
        playable = any(a['type'] == 'play_development' for a in view.legal_actions(seat))
        return self._end_of_turn_offer(view, seat, self._fallback(view, seat) if playable else {'type': 'end_turn'})
