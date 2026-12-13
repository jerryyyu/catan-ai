"""Opt-in Release 13 variant that never makes a proactive player-trade offer. Arena candidate only; never served.

Release 13 (``planner_hybrid_158k``) is ``scripts.joint_rank.ServingPlanner`` (hash-pinned by
``hybrid_serving.DEPENDENCIES``) over the T12s planner. Its proactive offers never enter the candidate plan menu:
plans are builds, bank/port trades, purchases and road-building / Year of Plenty lines, and an empty plan means end the
turn. An offer is made only by the end-of-turn offer step, ``_end_of_turn_offer`` (``OpenHexTunedPlanner``'s T
switch, ranked OpenHex-acceptance offers), which replaces an ``end_turn`` by an ``offer_trade``. It is reached twice:

1. inside the served heuristic choice (``SharedScorePlanner.choose``); ``PVSearchTilesBuyFixPlanner.choose`` returns a
   served offer directly, without running the value-net plan pick;
2. when the plan pick (T12s scoring plus the policy-prior rerank) picks the empty plan, the end path offers instead
   of ending the turn.

``NoOfferMixin`` makes that step the identity. At (1) the served choice is then the action it would have replaced
(``end_turn``), so the plan pick runs over the unchanged menu and its best plan is played: the best plan without an
offer. At (2) the turn ends. Responses to opponents' offers (``trade_response``), bank and port trades and every other
decision are the release's code path, with the same pins, weights and picker (``make`` mirrors
``hybrid_serving.make_hybrid``). A defensive check refuses any ``offer_trade`` that still reaches ``choose``.
"""
from __future__ import annotations

NAMES = {'planner_hybrid_158k_no_offer': 'no-offer'}
IDENTITY = 'no-offer-v1'


class NoOfferMixin:
    """Put in front of a T12s-family planner (``ServingPlanner`` in production): no proactive offers."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.no_offer_stats = {'end_of_turn_steps': 0}

    def admission_identity(self):
        ident = super().admission_identity()
        ident['proactive_offers'] = IDENTITY
        return ident

    def _end_of_turn_offer(self, view, seat, action):
        self.no_offer_stats['end_of_turn_steps'] += 1
        return action

    def choose(self, view, seat):
        action = super().choose(view, seat)
        if action.get('type') == 'offer_trade':
            raise ValueError('no-offer variant produced a proactive offer')
        return action


def compose(base):
    return type('NoOffer_' + base.__name__, (NoOfferMixin, base), {})


def make(rng=None, read_history=None):
    """Release 13 (same pins, weights and picker as ``hybrid_serving.make_hybrid``) without proactive offers."""
    from .hybrid_serving import PICKER, PRIMARY, resolve
    base, model, digest = resolve(PRIMARY)
    bot = compose(base)(rng, model, PICKER.copy(), read_history)
    bot.joint_sha256 = digest
    return bot
