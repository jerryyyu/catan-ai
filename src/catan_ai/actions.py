"""The closed set of moves. ``type`` is the tag: checking it narrows the union, and ``assert_never`` proves that every
move is handled. At run time an action is the plain JSON object that clients, records and policies already exchange."""
from __future__ import annotations

from typing import Literal, NotRequired, TypedDict

ResourceName = Literal['brick', 'lumber', 'wool', 'grain', 'ore']
Bundle = dict[ResourceName, int]
Card = Literal['knight', 'road_building', 'year_of_plenty', 'monopoly']


class Plain(TypedDict):
    type: Literal['roll', 'end_turn', 'buy_development', 'accept_trade', 'reject_trade']


class Build(TypedDict):
    type: Literal['build_settlement', 'build_city']
    vertex: int


class BuildRoad(TypedDict):
    type: Literal['build_road']
    edge: list[int]


class MoveRobber(TypedDict):
    type: Literal['move_robber']
    tile: int


class Discard(TypedDict):
    type: Literal['discard']
    resource: ResourceName


class Steal(TypedDict):
    type: Literal['steal']
    victim: int


class BankTrade(TypedDict):
    type: Literal['bank_trade']
    give: ResourceName
    receive: ResourceName


class OfferTrade(TypedDict):
    type: Literal['offer_trade']
    recipient: int
    give: Bundle
    receive: Bundle


class PlayDevelopment(TypedDict):
    type: Literal['play_development']
    card: Card
    resource: NotRequired[ResourceName]          # monopoly
    resources: NotRequired[list[ResourceName]]   # year of plenty


Action = Plain | Build | BuildRoad | MoveRobber | Discard | Steal | BankTrade | OfferTrade | PlayDevelopment


class Offer(TypedDict):
    """A trade waiting for the recipient's answer."""
    owner: int
    recipient: int
    give: Bundle
    receive: Bundle
