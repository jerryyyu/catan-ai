from __future__ import annotations

import random
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Literal, Protocol, assert_never, cast, get_args

from .engine import COSTS, Resource
from .observation import Observation as Game

if TYPE_CHECKING:
    from .actions import Action, BankTrade, OfferTrade
    from ._engine_py import Piece


PolicyName = Literal[
    'random', 'heuristic', 'tactical',
    # The solo server's fallback chain, weakest to strongest (``serving.LADDER``).
    'planner_parameter', 'planner_offer_accept', 'planner_pv2_tiles', 'planner_pv2_tiles_va_t9',
    'planner_pv2_tiles_va_p1', 'planner_pv2_tiles_va_p1_oh_et', 'planner_pv2_tiles_va_p1_oh_et_t12s',
    'planner_hybrid_205', 'planner_hybrid_158k',
    # Release 14, the default ladder seat, and the base of every later release.
    'planner_hybrid_158k_d12',
]
POLICY_NAMES: frozenset[str] = frozenset(get_args(PolicyName))


def own_hand(game: Game, seat: int) -> dict[Resource, int]:
    hand = game.players[seat].resources
    if hand is None:
        raise ValueError(f"seat {seat}'s hand is hidden from this observer")
    return hand


class Policy(Protocol):
    def choose(self, game: Game, seat: int) -> Action: ...


@dataclass
class RandomBot:
    needs_history: ClassVar[bool] = False
    rng: random.Random

    def choose(self, game: Game, seat: int) -> Action:
        legal = game.legal_actions(seat)
        if not legal:
            raise RuntimeError(f"no legal action for seat {seat}")
        return self.rng.choice(legal)


@dataclass
class HeuristicBot:
    needs_history: ClassVar[bool] = False
    rng: random.Random
    last_offer_turn: int = -1

    def choose(self, game: Game, seat: int) -> Action:
        legal = game.legal_actions(seat)
        if not legal:
            raise RuntimeError(f"no legal action for seat {seat}")
        by_type: dict[str, list[Action]] = {}
        for action in legal:
            by_type.setdefault(action["type"], []).append(action)

        def best(kind: str) -> Action:
            return max(by_type[kind], key=lambda a: self._rank(game, seat, a))

        if game.trade_offer is not None and "reject_trade" in by_type:
            fair = sum(game.trade_offer["give"].values()) >= sum(game.trade_offer["receive"].values())
            return by_type["accept_trade" if fair and "accept_trade" in by_type else "reject_trade"][0]
        if "play_development" in by_type:
            return self.rng.choice(by_type["play_development"])
        for kind in ("roll", "discard", "steal", "move_robber", "build_city", "build_settlement"):
            if kind in by_type:
                return best(kind)
        if "build_road" in by_type and ("end_turn" not in by_type or (
                len(game.players[seat].roads) < 8 and self.rng.random() < 0.6)):
            return best("build_road")
        trade = self._useful_trade(game, seat, legal)
        if trade is not None:
            return trade
        if "buy_development" in by_type:
            return by_type["buy_development"][0]
        if game.phase == "actions" and self.last_offer_turn != game.turn:
            offer = self._offer(game, seat)
            if offer is not None:
                self.last_offer_turn = game.turn
                return offer
        return by_type["end_turn"][0]

    def _rank(self, game: Game, seat: int, action: Action) -> float:
        """How good one action is among others of its type."""
        match action["type"]:
            case "discard":
                return own_hand(game, seat)[Resource(action["resource"])]
            case "steal":
                return game.players[action["victim"]].public_points
            case "move_robber":
                return self._robber_score(game, seat, action["tile"])
            case "build_city" | "build_settlement":
                return self._vertex_score(game, action["vertex"])
            case "build_road":
                return self._road_score(game, action["edge"])
            case _:
                return 0.0

    def _offer(self, game: Game, seat: int) -> OfferTrade | None:
        hand = own_hand(game, seat)
        targets: tuple[Piece, ...] = ("city", "settlement", "development")
        for target in targets:
            cost = COSTS[target]
            missing = [r for r, n in cost.items() if hand[r] < n]
            surplus = [r for r in Resource if hand[r] > cost.get(r, 0)]
            if missing and surplus:
                recipient = self.rng.choice([s for s in range(4) if s != seat])
                return {"type": "offer_trade", "recipient": recipient,
                        "give": {surplus[0].value: 1}, "receive": {missing[0].value: 1}}
        return None

    @staticmethod
    def _useful_trade(game: Game, seat: int, legal: list[Action]) -> BankTrade | None:
        hand = own_hand(game, seat)
        targets: tuple[Piece, ...] = ("city", "settlement", "road")
        for target in targets:
            if target == "city" and not game.players[seat].settlements:
                continue
            missing = [resource for resource, amount in COSTS[target].items() if hand[resource] < amount]
            for action in legal:
                if action["type"] != "bank_trade":
                    continue
                give, receive = Resource(action["give"]), Resource(action["receive"])
                if receive in missing and hand[give] - COSTS[target].get(give, 0) >= game.trade_rate(seat, give):
                    return action
        return None

    @staticmethod
    def _vertex_score(game: Game, vertex: int) -> float:
        weights = {2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 5, 9: 4, 10: 3, 11: 2, 12: 1, None: 0}
        adjacent = [tile for tile in game.board.tiles if vertex in tile.vertices]
        production = sum(weights[t.number] for t in adjacent)
        diversity = len({t.resource for t in adjacent if isinstance(t.resource, Resource)})
        return production + diversity * 1.5

    @classmethod
    def _road_score(cls, game: Game, edge: list[int]) -> float:
        occupied = game.occupied()
        return max(
            cls._vertex_score(game, vertex) if vertex not in occupied else 0
            for vertex in edge
        )

    @staticmethod
    def _robber_score(game: Game, seat: int, tile_index: int) -> float:
        owners = game.occupied()
        score = 0.0
        for vertex in game.board.tiles[tile_index].vertices:
            owner = owners.get(vertex)
            if owner is not None and owner != seat:
                score += game.players[owner].public_points + 0.1 * game.players[owner].resource_count
        return score


def make_policy(name: str, seed: int) -> Policy:
    """The named policy; under a declared arena dtype (``catan_ai.arena_tiles``) built float32 and attested."""
    from .arena_tiles import attest, bound_dtype
    dtype = bound_dtype()
    if dtype is None:
        return _make_policy(parse_policy(name), seed)
    from .tiles_value import use_tiles_dtype
    with use_tiles_dtype(dtype):
        return attest(_make_policy(parse_policy(name), seed))


def parse_policy(name: str) -> PolicyName:
    """The one place an outside string becomes a ``PolicyName``."""
    if name not in POLICY_NAMES:
        raise ValueError(f'unknown policy {name!r}; choose one of {", ".join(sorted(POLICY_NAMES))}')
    return cast(PolicyName, name)


def _make_policy(name: PolicyName, seed: int) -> Policy:  # noqa: PLR0912  (one arm per name)
    from .local_checkpoint import select_parameter_checkpoint
    select_parameter_checkpoint()  # Cython runs load the local Cython-bound checkpoint (no-op under Python)
    rng = random.Random(seed)
    match name:
        case 'random':
            return RandomBot(rng)
        case 'heuristic':
            return HeuristicBot(rng)
        case 'tactical':
            from .tactical import TacticalBot
            return TacticalBot(rng)
        case 'planner_parameter':
            from .parameter_planner import ParameterPlanner
            return ParameterPlanner(rng)
        case 'planner_offer_accept':
            from .unified_planner import AcceptanceOfferPlanner
            return AcceptanceOfferPlanner(rng)
        case 'planner_pv2_tiles':
            from .pv_search import PVSearchTilesPlanner
            return PVSearchTilesPlanner(rng)
        case 'planner_pv2_tiles_va_t9':
            from .value_arms_serving import ValueArmPlanner
            return ValueArmPlanner(rng)
        case 'planner_pv2_tiles_va_p1':
            from .value_arms_serving import PlacementValuePlanner
            return PlacementValuePlanner(rng)
        case 'planner_pv2_tiles_va_p1_oh_et':
            from .openhex_tuned import OpenHexTunedP1Planner
            return OpenHexTunedP1Planner(rng)
        case 'planner_pv2_tiles_va_p1_oh_et_t12s':
            from .openhex_tuned import OpenHexTunedP1T12sPlanner
            return OpenHexTunedP1T12sPlanner(rng)
        case 'planner_hybrid_158k' | 'planner_hybrid_205':
            from .hybrid_serving import make_hybrid
            return make_hybrid(name, rng)
        case 'planner_hybrid_158k_d12':
            from .devcard_planner import make
            return make(rng)
        case _:
            assert_never(name)
