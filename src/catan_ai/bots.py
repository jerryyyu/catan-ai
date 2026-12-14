from __future__ import annotations

import random
from dataclasses import dataclass
from typing import ClassVar, Protocol

from .engine import COSTS, Resource
from .observation import Observation as Game


# OpenHex-tuned T9 (src/catan_ai/openhex_tuned.py, experiments/openhex-tuned-dev.json): name -> switches on
OPENHEX_TUNED = {
    'planner_pv2_tiles_va_t9_oh': 'ETA',
    'planner_pv2_tiles_va_t9_oh_e': 'E',
    'planner_pv2_tiles_va_t9_oh_t': 'T',
    'planner_pv2_tiles_va_t9_oh_a': 'A',
}
# The same switches on the served P1 (experiments/openhex-p1-et-dev.json): name -> switches on
OPENHEX_TUNED_P1 = {
    'planner_pv2_tiles_va_p1_oh_et': 'ET',
    'planner_pv2_tiles_va_p1_oh_e': 'E',
    'planner_pv2_tiles_va_p1_oh_t': 'T',
}
# P1+E+T scored by the released t12s value net (served since release row 12; the arena's
# planner_pv2_tiles_p1et_t12dev with arm t12s, experiments/openhex-p1et-t12-dev.json): name -> switches on
OPENHEX_TUNED_P1_T12S = {
    'planner_pv2_tiles_va_p1_oh_et_t12s': 'ET',
}
# The served P1+E+T+t12s with critic-driven trade switches (src/catan_ai/critic_trades.py,
# experiments/openhex-critic-trades-*.json): name -> switches on. Arena candidates only; never served.
CRITIC_TRADES = {
    'planner_pv2_tiles_va_p1_oh_et_t12s_ctp': 'P',
    'planner_pv2_tiles_va_p1_oh_et_t12s_cta1': 'A1',
    'planner_pv2_tiles_va_p1_oh_et_t12s_cta2': 'A2',
    'planner_pv2_tiles_va_p1_oh_et_t12s_ctp_a2': 'P+A2',
}
# Release 13 with opt-in development-card switches (src/catan_ai/devcard_planner.py, experiments/devcard-*.json):
# name -> switches on. Arena candidates only; never served.
DEVCARD = {
    'planner_hybrid_158k_d1': 'D1',
    'planner_hybrid_158k_d2': 'D2',
    'planner_hybrid_158k_d12': 'D1+D2',
}
# Release 14 (D1+D2) plus D3 card -> trade -> build plans (src/catan_ai/devcard_trades.py,
# experiments/d3-card-trade-dev.json). Arena candidate only; never served.
DEVCARD_TRADES = {
    'planner_hybrid_158k_d123': 'D1+D2+D3',
}

# Release 13 without proactive player-trade offers (src/catan_ai/no_offer.py, experiments/no-offer-dev.json).
# Arena candidate only; never served.
NO_OFFER = ('planner_hybrid_158k_no_offer',)


class Policy(Protocol):
    def choose(self, game: Game, seat: int) -> dict: ...


@dataclass
class RandomBot:
    needs_history: ClassVar[bool] = False
    rng: random.Random

    def choose(self, game: Game, seat: int) -> dict:
        legal = game.legal_actions(seat)
        if not legal:
            raise RuntimeError(f"no legal action for seat {seat}")
        return self.rng.choice(legal)


@dataclass
class HeuristicBot:
    needs_history: ClassVar[bool] = False
    rng: random.Random
    last_offer_turn: int = -1

    def choose(self, game: Game, seat: int) -> dict:
        legal = game.legal_actions(seat)
        if not legal:
            raise RuntimeError(f"no legal action for seat {seat}")
        by_type: dict[str, list[dict]] = {}
        for action in legal:
            by_type.setdefault(action["type"], []).append(action)
        if "reject_trade" in by_type:
            offer = game.trade_offer
            if "accept_trade" in by_type and sum(offer["give"].values()) >= sum(offer["receive"].values()):
                return by_type["accept_trade"][0]
            return by_type["reject_trade"][0]

        if "play_development" in by_type:
            return self.rng.choice(by_type["play_development"])

        if "roll" in by_type:
            return by_type["roll"][0]
        if "discard" in by_type:
            return max(by_type["discard"], key=lambda a: game.players[seat].resources[Resource(a["resource"])])
        if "steal" in by_type:
            return max(by_type["steal"], key=lambda a: game.players[a["victim"]].public_points)
        if "move_robber" in by_type:
            return max(by_type["move_robber"], key=lambda a: self._robber_score(game, seat, a["tile"]))
        if "build_city" in by_type:
            return max(by_type["build_city"], key=lambda a: self._vertex_score(game, a["vertex"]))
        if "build_settlement" in by_type:
            return max(by_type["build_settlement"], key=lambda a: self._vertex_score(game, a["vertex"]))
        if "build_road" in by_type and "end_turn" not in by_type:
            return max(by_type["build_road"], key=lambda a: self._road_score(game, seat, a["edge"]))
        if "build_road" in by_type and len(game.players[seat].roads) < 8 and self.rng.random() < 0.6:
            return max(by_type["build_road"], key=lambda a: self._road_score(game, seat, a["edge"]))
        if "bank_trade" in by_type:
            trade = self._useful_trade(game, seat, by_type["bank_trade"])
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

    def _offer(self, game: Game, seat: int) -> dict | None:
        hand = game.players[seat].resources
        for target in ("city", "settlement", "development"):
            cost = COSTS[target]
            missing = [r for r, n in cost.items() if hand[r] < n]
            surplus = [r for r in Resource if hand[r] > cost.get(r, 0)]
            if missing and surplus:
                recipient = self.rng.choice([s for s in range(4) if s != seat])
                return {"type": "offer_trade", "recipient": recipient,
                        "give": {surplus[0].value: 1}, "receive": {missing[0].value: 1}}
        return None

    @staticmethod
    def _useful_trade(game: Game, seat: int, trades: list[dict]) -> dict | None:
        player = game.players[seat]
        targets = ["city", "settlement", "road"]
        for target in targets:
            if target == "city" and not player.settlements:
                continue
            missing = [resource for resource, amount in COSTS[target].items() if player.resources[resource] < amount]
            if not missing:
                continue
            for action in trades:
                give, receive = Resource(action["give"]), Resource(action["receive"])
                if receive in missing and player.resources[give] - COSTS[target].get(give, 0) >= game.trade_rate(seat, give):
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
    def _road_score(cls, game: Game, seat: int, edge: list[int]) -> float:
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
        return _make_policy(name, seed)
    from .tiles_value import use_tiles_dtype
    with use_tiles_dtype(dtype):
        return attest(_make_policy(name, seed))


def _make_policy(name: str, seed: int) -> Policy:
    from .local_checkpoint import select_parameter_checkpoint
    select_parameter_checkpoint()  # Cython runs load the local Cython-bound checkpoint (no-op under Python)
    rng = random.Random(seed)
    if name == 'planner_parameter':
        from .parameter_planner import ParameterPlanner
        return ParameterPlanner(rng)
    if name == 'planner_devfix':
        from .improved_planners import DevelopmentFixPlanner
        return DevelopmentFixPlanner(rng)
    if name == 'planner_unified':
        from .unified_planner import UnifiedPlanner
        return UnifiedPlanner(rng)
    # The v2 receipts (planner-{offer,race,shared}-dev-v1, planner-offer-heldout-v1,
    # snapshot 14e7ab3) registered OfferingPlanner as 'planner_offer', shadowing the
    # older OfferPlanner below; it is 'planner_unified_offer' from here on.
    if name in ('planner_shared', 'planner_race', 'planner_block', 'planner_unified_offer',
                'planner_offer_guard', 'planner_offer_sparse', 'planner_strict_acceptor',
                'planner_offer_accept'):
        from . import unified_planner as u
        return {'planner_shared': u.SharedScorePlanner, 'planner_race': u.RacePlanner,
                'planner_block': u.BlockPlanner, 'planner_unified_offer': u.OfferingPlanner,
                'planner_offer_guard': u.GuardedOfferPlanner, 'planner_offer_sparse': u.SparseOfferPlanner,
                'planner_strict_acceptor': u.StrictAcceptorPlanner,
                'planner_offer_accept': u.AcceptanceOfferPlanner}[name](rng)
    if name == 'planner_handwritten_leaf':
        from .handwritten_leaf import HandWrittenLeafPlanner
        return HandWrittenLeafPlanner(rng)
    if name == 'planner_finish_next':
        from .finish_search import NextTurnFinishPlanner
        return NextTurnFinishPlanner(rng)
    if name == 'planner_value_leaf':
        from .value_leaf import ValueLeafPlanner
        return ValueLeafPlanner(rng)
    if name == 'planner_value_leaf_scaled':
        from .value_leaf import ScaledValueLeafPlanner
        return ScaledValueLeafPlanner(rng)
    if name == 'planner_value_leaf_end':
        from .value_leaf import EndTurnValueLeafPlanner
        return EndTurnValueLeafPlanner(rng)
    if name == 'planner_pv2_b':
        from .pv_search import PVSearchV2BPlanner
        return PVSearchV2BPlanner(rng)
    if name == 'planner_pv2_b_fix':
        from .pv_search import PVSearchV2BFixPlanner
        return PVSearchV2BFixPlanner(rng)
    if name == 'planner_pv2_tiles':
        from .pv_search import PVSearchTilesPlanner
        return PVSearchTilesPlanner(rng)
    if name == 'planner_pv2_exact':
        from .exact_search import TurnExactPlanner
        return TurnExactPlanner(rng)
    if name == 'planner_pv2_tiles_t9_fix':
        from .candidate_fixes import StrategyFixValueArmT9Planner
        return StrategyFixValueArmT9Planner(rng)
    if name == 'planner_pv2_tiles_va_t9_os':
        from .opening_search import OpeningSearchPlanner
        return OpeningSearchPlanner(rng)
    if name.endswith('_explore'):
        from .value_arms_serving import EXPLORE_POLICIES, compose_explore
        if name in EXPLORE_POLICIES:  # T14 data: seeded end-turn exploration on a named base policy
            return compose_explore(make_policy(EXPLORE_POLICIES[name], seed))
    if name in OPENHEX_TUNED:
        from .openhex_tuned import make as make_openhex_tuned
        return make_openhex_tuned(OPENHEX_TUNED[name], rng)
    if name in OPENHEX_TUNED_P1:
        from .openhex_tuned import make as make_openhex_tuned
        return make_openhex_tuned(OPENHEX_TUNED_P1[name], rng, base='p1')
    if name in ('planner_hybrid_158k', 'planner_hybrid_205'):
        from .hybrid_serving import make_hybrid
        return make_hybrid(name, rng)
    if name in OPENHEX_TUNED_P1_T12S:
        from .openhex_tuned import make as make_openhex_tuned
        return make_openhex_tuned(OPENHEX_TUNED_P1_T12S[name], rng, base='p1_t12s')
    if name in DEVCARD:
        from .devcard_planner import make as make_devcard
        return make_devcard(DEVCARD[name], rng)
    if name in DEVCARD_TRADES:
        from .devcard_trades import make as make_devcard_trades
        return make_devcard_trades(DEVCARD_TRADES[name], rng)
    if name in NO_OFFER:
        from .no_offer import make as make_no_offer
        return make_no_offer(rng)
    if name in CRITIC_TRADES:
        from .critic_trades import make as make_critic_trades
        return make_critic_trades(CRITIC_TRADES[name], rng)
    if name in ('planner_pv2_tiles_p1et_t12dev', 'planner_pv2_tiles_p1et_oh1dev', 'planner_pv2_tiles_t9_oh1dev'):
        # P1+E+T or T9 on the DEV net selected by its OpenHex arena declaration (openhex_p1et_t12); never served
        from .openhex_p1et_t12 import make as make_p1et_t12
        return make_p1et_t12(rng, policy=name)
    if name.startswith('planner_pv2_tiles_t12dev_'):  # T12 DEV candidates (experiments/t12-dev.json); never served
        from .dev_value_arms import make as make_dev_arm
        return make_dev_arm(name[len('planner_pv2_tiles_t12dev_'):], rng)
    if name.startswith('planner_pv2_tiles_va_'):
        from .value_arms_serving import make
        return make(name[len('planner_pv2_tiles_va_'):], rng)
    if name in ('planner_unified_readout_4', 'planner_unified_readout_8'):
        from .unified_readout_policy import UnifiedReadoutPlanner
        return UnifiedReadoutPlanner(name, rng)
    if name in ('planner_unified_t13_flat', 'planner_unified_t13_graph'):
        from .unified_t13_policy import PREFIX, UnifiedT13Planner
        return UnifiedT13Planner(name[len(PREFIX):], rng)
    if name in ('planner_t13_shortlist_incumbent', 'planner_t13_shortlist_graph'):
        from .t13_shortlist import T13ShortlistPlanner
        return T13ShortlistPlanner(name == 'planner_t13_shortlist_graph', rng)
    if name == 'planner_pv2_tiles_buyfix':
        from .purchase_scoring import PVSearchTilesBuyFixPlanner
        return PVSearchTilesBuyFixPlanner(rng)
    if name == 'planner_pv2_puct':
        from .puct_search import PUCTSearchPlanner
        return PUCTSearchPlanner(rng)
    if name == 'planner_pv2_tiles_margin':
        from .pv_search import PVSearchTilesMarginPlanner
        return PVSearchTilesMarginPlanner(rng)
    if name == 'planner_pv2_s1':
        from .pv_search import PVSearchS1Planner
        return PVSearchS1Planner(rng)
    if name == 'planner_pv2_s1_m1':
        from .pv_search import PVSearchS1M1Planner
        return PVSearchS1M1Planner(rng)
    if name == 'planner_discard':
        from .improved_planners import DiscardAwarePlanner
        return DiscardAwarePlanner(rng)
    if name in ('planner_tactical_opening', 'tactical_planner_opening'):
        from .components import ComponentPolicy
        opening, turn = (('tactical', 'planner_robber') if name == 'planner_tactical_opening'
                         else ('planner_robber', 'tactical'))
        return ComponentPolicy(opening, turn, seed)
    if name == 'tactical_external_opening':
        from .components import ExternalOpeningTactical
        return ExternalOpeningTactical(rng, seed)
    if name == 'planner_external_opening':
        from .external_opening import ExternalOpeningPlanner
        return ExternalOpeningPlanner(rng, seed)
    if name == 'planner_finish':
        from .finish import FinishPlanner
        return FinishPlanner(rng)
    if name == 'planner_value_draw':
        from .learned_planner import ValueDrawPlanner
        return ValueDrawPlanner(rng)
    if name == 'planner_value':
        from .learned_planner import ValuePlanner
        return ValuePlanner(rng)
    if name == 'planner_chain':
        from .chain_planner import ChainPlanner
        return ChainPlanner(rng)
    if name == 'planner_cards':
        from .card_planner import CardPlanner
        return CardPlanner(rng)
    if name == 'planner_purchase_opening':
        from .opening import PurchaseOpeningPlanner
        return PurchaseOpeningPlanner(rng)
    if name == 'planner_opening':
        from .opening import OpeningPlanner
        return OpeningPlanner(rng)
    if name == 'planner':
        from .planner import EconomicPlanner
        return EconomicPlanner(rng)
    if name == 'planner_development':
        from .planner import DevelopmentPlanner
        return DevelopmentPlanner(rng)
    if name == 'planner_coverage':
        from .planner import CoveragePlanner
        return CoveragePlanner(rng)
    if name == 'planner_robber':
        from .planner import ProductionRobberPlanner
        return ProductionRobberPlanner(rng)
    if name == 'planner_offer':
        from .planner import OfferPlanner
        return OfferPlanner(rng)
    if name == 'planner_dev_sequence':
        from .planner import DevelopmentSequencePlanner
        return DevelopmentSequencePlanner(rng)
    if name == 'planner_card_timing':
        from .card_timing import CardTimingPlanner
        return CardTimingPlanner(rng)
    if name == 'external':
        from .external_policy import ExternalSearchBot
        return ExternalSearchBot(seed)
    if name == 'learned':
        import os
        from .learning import LearnedBot
        return LearnedBot(seed, os.environ.get('CATAN_MODEL_PATH'))
    if name in {'builder', 'expander'}:
        from .styles import StyleBot
        return StyleBot(name)
    if name in {'search_fast', 'search_sequence', 'search_alloc'}:
        from .search import MonteCarloBot, SearchConfig
        return MonteCarloBot(seed, SearchConfig(
            candidates=3, selection_samples=4 if name == 'search_alloc' else 2,
            confirmation_samples=5 if name == 'search_alloc' else 8,
            selection_rule='mean', root_tactical=True,
            sequence_candidates=name == 'search_sequence'))
    if name == "random":
        return RandomBot(rng)
    if name == "heuristic":
        return HeuristicBot(rng)
    if name == "strategic":
        from .strategic import StrategicBot
        return StrategicBot(rng)
    if name == "mc":
        from .search import MonteCarloBot
        return MonteCarloBot(seed)
    if name == 'tactical':
        from .tactical import TacticalBot
        return TacticalBot(rng)
    if name in {'mc_mean', 'mc_tactical'}:
        from .search import MonteCarloBot, SearchConfig
        return MonteCarloBot(seed, SearchConfig(selection_rule='mean',
                                              tactical=name == 'mc_tactical'))
    raise ValueError(f"unknown policy {name!r}; choose random, heuristic, strategic, or mc")
