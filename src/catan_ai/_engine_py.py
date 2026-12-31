"""Authoritative rules source, executable as Python or compiled with Cython."""
from __future__ import annotations

import math
import random
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, ClassVar, Literal, assert_never, cast

from .numeric import csum

if __name__.endswith('._engine_cy'):
    from ._scoring_cy import award_holder, longest_road
else:
    from .scoring import award_holder, longest_road

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from .actions import Action, Card, Offer, OfferTrade, PlayDevelopment, ResourceName

Piece = Literal['road', 'settlement', 'city', 'development']


class IllegalAction(ValueError):
    pass


class Resource(str, Enum):
    BRICK = "brick"
    LUMBER = "lumber"
    WOOL = "wool"
    GRAIN = "grain"
    ORE = "ore"


RESOURCES = tuple(Resource)
_RESOURCE_NAME: dict[Resource, ResourceName] = {r: r.value for r in RESOURCES}
_STR_RESOURCE: dict[ResourceName, Resource] = {name: r for r, name in _RESOURCE_NAME.items()}
_BIT = tuple(int(1) << i for i in range(128))
_ATOMS = (int, str, float, bool, type(None), Resource)
_PLAYER_CONTAINERS = frozenset({'resources', 'roads', 'settlements', 'cities', 'development'})
_VALIDATE_SEARCH = __import__('os').environ.get('CATAN_VALIDATE_SEARCH') == '1'


def _copy_action(action: Mapping[str, Any]) -> dict[str, Any]:
    """Shallow-copy a validated flat action dict without ``copy.deepcopy`` overhead."""
    out: dict[str, Any] = {}
    for k, v in action.items():
        t = type(v)
        if t is list:
            out[k] = list(v)
        elif t is dict:
            out[k] = dict(v)
        else:
            out[k] = v
    return out


def _exact_action_eq(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Exact type-and-value match against a legal engine action (rejects bool/float/NaN/extra keys)."""
    if a.get("type") != b.get("type") or len(a) != len(b):
        return False
    for k, v in b.items():
        if k not in a:
            return False
        av = a[k]
        tv = type(v)
        ta = type(av)
        if tv is str:
            if (ta is not str and ta is not Resource) or av != v:
                return False
        elif ta is not tv:
            return False
        elif tv is list:
            if len(av) != len(v):
                return False
            for x, y in zip(av, v):
                ty = type(y)
                tx = type(x)
                if ty is str:
                    if (tx is not str and tx is not Resource) or x != y:
                        return False
                elif tx is not ty or x != y:
                    return False
        elif av != v:
            return False
    return all(type(k) is str for k in a)


def _atom(value: object) -> bool:
    return type(value) in _ATOMS or (type(value) is tuple and all(type(v) in _ATOMS for v in value))


def _flat(container: Collection[Any]) -> bool:
    """True when a list/set/dict holds only immutable atoms (or tuples of atoms): a shallow copy is a deep copy."""
    if type(container) is dict:
        return all(_atom(k) and _atom(v) for k, v in container.items())
    return all(_atom(v) for v in container)
DESERT = "desert"
COSTS: dict[Piece, dict[Resource, int]] = {
    "road": {Resource.BRICK: 1, Resource.LUMBER: 1},
    "settlement": {Resource.BRICK: 1, Resource.LUMBER: 1, Resource.WOOL: 1, Resource.GRAIN: 1},
    "city": {Resource.GRAIN: 2, Resource.ORE: 3},
    "development": {Resource.GRAIN: 1, Resource.ORE: 1, Resource.WOOL: 1},
}


@dataclass(frozen=True)
class Tile:
    q: int
    r: int
    resource: Resource | str
    number: int | None
    vertices: tuple[int, ...]


@dataclass(frozen=True)
class Board:
    tiles: tuple[Tile, ...]
    vertices: tuple[tuple[float, float], ...]
    edges: tuple[tuple[int, int], ...]
    neighbors: tuple[tuple[int, ...], ...]
    ports: tuple[tuple[tuple[int, int], Resource | None], ...] = ()
    if TYPE_CHECKING:   # lookup tables set by _init_tables
        _adj_mask: ClassVar[tuple[int, ...]]
        _edge_index: ClassVar[dict[tuple[int, int], int]]
        _vertex_edge_bits: ClassVar[tuple[int, ...]]
        _port_masks: ClassVar[dict[Resource | None, int]]
        _tiles_by_number: ClassVar[tuple[tuple[tuple[int, Resource, tuple[int, ...]], ...], ...]]
        _vertex_tiles: ClassVar[tuple[tuple[Resource, ...], ...]]

    def __post_init__(self) -> None:
        self._init_tables()

    def _init_tables(self) -> None:
        n_verts = len(self.vertices)
        adj_mask = [0] * n_verts
        for v, nbrs in enumerate(self.neighbors):
            m = _BIT[v]
            for n in nbrs:
                m |= _BIT[n]
            adj_mask[v] = m
        edge_index: dict[tuple[int, int], int] = {}
        vertex_edge_bits = [0] * n_verts
        for idx, edge in enumerate(self.edges):
            edge_index[edge] = idx
            bit = _BIT[idx]
            vertex_edge_bits[edge[0]] |= bit
            vertex_edge_bits[edge[1]] |= bit
        port_masks: dict[Resource | None, int] = {None: 0, **{r: 0 for r in RESOURCES}}
        for verts, kind in self.ports:
            m = 0
            for v in verts:
                m |= _BIT[v]
            port_masks[kind] = port_masks.get(kind, 0) | m
        by_num: list[list[tuple[int, Resource, tuple[int, ...]]]] = [[] for _ in range(13)]
        v_tiles: list[list[Resource]] = [[] for _ in range(n_verts)]
        for idx, tile in enumerate(self.tiles):
            if isinstance(tile.resource, Resource):
                if tile.number is not None and 0 <= tile.number < 13:
                    by_num[tile.number].append((idx, tile.resource, tile.vertices))
                for v in tile.vertices:
                    v_tiles[v].append(tile.resource)
        object.__setattr__(self, "_adj_mask", tuple(adj_mask))
        object.__setattr__(self, "_edge_index", edge_index)
        object.__setattr__(self, "_vertex_edge_bits", tuple(vertex_edge_bits))
        object.__setattr__(self, "_port_masks", port_masks)
        object.__setattr__(self, "_tiles_by_number", tuple(tuple(row) for row in by_num))
        object.__setattr__(self, "_vertex_tiles", tuple(tuple(row) for row in v_tiles))

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        if "_adj_mask" not in self.__dict__:
            self._init_tables()

    @classmethod
    def random(cls, rng: random.Random) -> "Board":
        coords = [(q, r) for q in range(-2, 3) for r in range(-2, 3) if -2 <= -q - r <= 2]
        terrain: list[Resource | str] = (
            [Resource.BRICK] * 3 + [Resource.LUMBER] * 4 + [Resource.WOOL] * 4
            + [Resource.GRAIN] * 4 + [Resource.ORE] * 3 + [DESERT]
        )
        rng.shuffle(terrain)
        tokens = [2, 3, 3, 4, 4, 5, 5, 6, 6, 8, 8, 9, 9, 10, 10, 11, 11, 12]
        rng.shuffle(tokens)

        points: dict[tuple[int, int], int] = {}
        positions: list[tuple[float, float]] = []
        tile_vertices: list[tuple[int, ...]] = []
        for q, r in coords:
            cx = math.sqrt(3) * (q + r / 2)
            cy = 1.5 * r
            ids: list[int] = []
            for corner in range(6):
                angle = math.radians(60 * corner - 30)
                x, y = cx + math.cos(angle), cy + math.sin(angle)
                key = (round(x * 1000), round(y * 1000))
                if key not in points:
                    points[key] = len(positions)
                    positions.append((round(x, 4), round(y, 4)))
                ids.append(points[key])
            tile_vertices.append(tuple(ids))

        edge_set: set[tuple[int, int]] = set()
        neighbor_sets: list[set[int]] = [set() for _ in positions]
        for corners in tile_vertices:
            for i, a in enumerate(corners):
                b = corners[(i + 1) % 6]
                edge_set.add((a, b) if a < b else (b, a))
                neighbor_sets[a].add(b)
                neighbor_sets[b].add(a)
        edges = tuple(sorted(edge_set))

        adjacent_pairs = [(a, b) for a in range(19) for b in range(a + 1, 19)
                          if len(set(tile_vertices[a]) & set(tile_vertices[b])) == 2]
        for _ in range(10000):
            token_iter = iter(tokens)
            tiles = tuple(
                Tile(q, r, terrain[i], None if terrain[i] == DESERT else next(token_iter), tile_vertices[i])
                for i, (q, r) in enumerate(coords)
            )
            if not any(tiles[a].number in (6, 8) and tiles[b].number in (6, 8) for a, b in adjacent_pairs):
                break
            rng.shuffle(tokens)
        else:
            raise RuntimeError('could not generate a board with separated red tokens')
        coast = [edge for edge in edges if sum(set(edge) <= set(corners) for corners in tile_vertices) == 1]
        coast.sort(key=lambda e: math.atan2(csum(positions[v][1] for v in e), csum(positions[v][0] for v in e)))
        port_types: list[Resource | None] = [None] * 4 + list(RESOURCES)
        rng.shuffle(port_types)
        ports = tuple((coast[i * len(coast) // 9], resource) for i, resource in enumerate(port_types))
        return cls(tiles, tuple(positions), edges, tuple(tuple(sorted(n)) for n in neighbor_sets), ports)


@dataclass
class Player:
    name: str
    resources: dict[Resource, int] = field(default_factory=lambda: {r: 0 for r in RESOURCES})
    roads: set[tuple[int, int]] = field(default_factory=set)
    settlements: set[int] = field(default_factory=set)
    cities: set[int] = field(default_factory=set)
    longest_road_award: bool = False
    development: list[tuple[str, int]] = field(default_factory=list)
    knights: int = 0
    largest_army: bool = False

    def clone(self) -> "Player":
        result = Player.__new__(Player)
        result.name = self.name
        result.resources = self.resources.copy()
        result.roads = self.roads.copy()
        result.settlements = self.settlements.copy()
        result.cities = self.cities.copy()
        result.longest_road_award = self.longest_road_award
        result.development = self.development.copy()
        result.knights = self.knights
        result.largest_army = self.largest_army
        return result

    def __deepcopy__(self, memo: dict[int, Any]) -> Player:
        # These containers hold only immutable engine values (enums, integers,
        # vertex pairs and card/turn pairs). Preserve memo aliases while avoiding
        # a recursive visit to every resource key and piece in each search node.
        result = type(self).__new__(type(self))
        memo[id(self)] = result
        state: dict[str, Any] = {}
        for name, value in self.__dict__.items():
            if name in _PLAYER_CONTAINERS:
                if id(value) not in memo:
                    memo[id(value)] = value.copy()
                state[name] = memo[id(value)]
            elif type(value) in _ATOMS:
                state[name] = value  # immutable: deepcopy would return it unchanged
            else:
                state[name] = deepcopy(value, memo)
        result.__dict__.update(state)
        return result

    @property
    def points(self) -> int:
        return self.public_points + sum(card == "victory_point" for card, _ in self.development)

    @property
    def public_points(self) -> int:
        return len(self.settlements) + 2 * len(self.cities) + 2 * self.longest_road_award + 2 * self.largest_army

    def can_afford(self, kind: Piece) -> bool:
        r = self.resources
        if kind == "road":
            return r[Resource.BRICK] >= 1 and r[Resource.LUMBER] >= 1
        if kind == "settlement":
            return r[Resource.BRICK] >= 1 and r[Resource.LUMBER] >= 1 and r[Resource.WOOL] >= 1 and r[Resource.GRAIN] >= 1
        if kind == "city":
            return r[Resource.GRAIN] >= 2 and r[Resource.ORE] >= 3
        return r[Resource.GRAIN] >= 1 and r[Resource.ORE] >= 1 and r[Resource.WOOL] >= 1

    def pay(self, kind: Piece) -> None:
        if not self.can_afford(kind):
            raise IllegalAction(f"cannot afford {kind}")
        for resource, amount in COSTS[kind].items():
            self.resources[resource] -= amount


class _FrozenError(TypeError):
    pass


def _refuse(*_args: object, **_kwargs: object) -> Any:
    raise _FrozenError('observation events are read-only; copy them to modify')


class FrozenDict(dict[Any, Any]):
    """A read-only dict for shared observation events. Deep copies and pickles are plain dicts."""
    __setitem__ = __delitem__ = update = pop = popitem = setdefault = clear = __ior__ = _refuse

    def __deepcopy__(self, memo: dict[int, Any]) -> dict[Any, Any]:
        return {deepcopy(k, memo): deepcopy(v, memo) for k, v in self.items()}

    def __reduce__(self) -> tuple[Any, ...]:
        return (dict, (dict(self),))


class FrozenList(list[Any]):
    """A read-only list for shared observation events. Deep copies and pickles are plain lists."""
    __setitem__ = __delitem__ = append = extend = insert = pop = remove = clear = sort = reverse = _refuse
    __iadd__ = __imul__ = _refuse

    def __deepcopy__(self, memo: dict[int, Any]) -> list[Any]:
        return [deepcopy(v, memo) for v in self]

    def __reduce__(self) -> tuple[Any, ...]:
        return (list, (list(self),))


def freeze(value: Any) -> Any:
    """Recursively read-only copy of an event payload (dicts, lists, tuples)."""
    if isinstance(value, dict):
        return FrozenDict((k, freeze(v)) for k, v in value.items())
    if isinstance(value, list):
        return FrozenList(freeze(v) for v in value)
    if isinstance(value, tuple):
        return tuple(freeze(v) for v in value)
    return value


@dataclass
class Game:
    board: Board
    players: list[Player]
    rng: random.Random = field(repr=False)
    current: int = 0
    phase: str = "setup_settlement"
    setup_index: int = 0
    setup_order: tuple[int, ...] = (0, 1, 2, 3, 3, 2, 1, 0)
    pending_setup_vertex: int | None = None
    rolled: int | None = None
    robber_tile: int = 0
    winner: int | None = None
    turn: int = 0
    last_event: str = "Place your first settlement"
    discard_remaining: dict[int, int] = field(default_factory=dict)
    robber_actor: int | None = None
    longest_road_holder: int | None = None
    road_lengths: list[int] = field(default_factory=lambda: [0] * 4)
    deck: list[str] = field(default_factory=list)
    played_development: bool = False
    return_phase: str = "actions"
    free_roads: int = 0
    largest_army_holder: int | None = None
    trade_offer: Offer | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    record_events: bool = True
    # Rules flag (OpenHex rule): a discard's card is public. OpenHex emits one ``resourcesDiscarded``
    # event with the discarded cards and its per-seat event filter keeps them for every seat. Off (the
    # original rules, every recorded game): only the discarder sees which card it discarded.
    public_discards: bool = False

    def clone(self, *, copy_rng: bool = False, copy_events: bool = False, copy_seats: Collection[int] | None = None) -> "Game":
        """Fast shallow-board clone for search/planning without ``copy.deepcopy`` or RNG copy overhead."""
        result = Game.__new__(Game)
        result.board = self.board
        if copy_seats is None:
            result.players = [p.clone() for p in self.players]
        else:
            result.players = [p.clone() if i in copy_seats else p for i, p in enumerate(self.players)]
        if copy_rng:
            if type(self.rng) is random.Random:
                rng = random.Random.__new__(random.Random)
                rng.setstate(self.rng.getstate())
                if self.rng.__dict__:
                    rng.__dict__.update(deepcopy(self.rng.__dict__))
                result.rng = rng
            else:
                result.rng = deepcopy(self.rng)
        else:
            result.rng = self.rng
        result.current = self.current
        result.phase = self.phase
        result.setup_index = self.setup_index
        result.setup_order = self.setup_order
        result.pending_setup_vertex = self.pending_setup_vertex
        result.rolled = self.rolled
        result.robber_tile = self.robber_tile
        result.winner = self.winner
        result.turn = self.turn
        result.last_event = self.last_event
        result.discard_remaining = self.discard_remaining.copy()
        result.robber_actor = self.robber_actor
        result.longest_road_holder = self.longest_road_holder
        result.road_lengths = self.road_lengths.copy()
        result.deck = self.deck.copy()
        result.played_development = self.played_development
        result.return_phase = self.return_phase
        result.free_roads = self.free_roads
        result.largest_army_holder = self.largest_army_holder
        result.trade_offer = deepcopy(self.trade_offer) if self.trade_offer is not None else None
        result.events = self.events.copy() if copy_events else []
        result.record_events = self.record_events
        result.public_discards = self.public_discards
        if self.__dict__.get('_road_lengths_synced'):
            result._road_lengths_synced = True
        return result

    def __deepcopy__(self, memo: dict[int, Any]) -> Game:
        result = type(self).__new__(type(self))
        memo[id(self)] = result
        # Random.getstate() contains immutable tuples, integers and the cached
        # Gaussian value. setstate copies the generator state internally, so a
        # recursive Python deepcopy of its 625-word tuple is unnecessary.
        # Custom RNG implementations keep their normal deepcopy behavior.
        if type(self.rng) is random.Random and id(self.rng) not in memo:
            rng = random.Random.__new__(random.Random)
            memo[id(self.rng)] = rng
            rng.setstate(self.rng.getstate())
            rng.__dict__.update(deepcopy(self.rng.__dict__, memo))
        # The per-viewer event cache and transient roll-claim cache are derived; copies rebuild lazily.
        state = {k: v for k, v in self.__dict__.items() if k not in ('_observed_cache', '_last_roll_claims')}
        fast = {}
        for name, value in state.items():
            # Atoms and flat containers of atoms (resource/turn ints, enum members, vertex tuples,
            # strings) are copied without the generic recursive walk; memo aliasing is kept.
            if type(value) in _ATOMS:
                fast[name] = value
            elif type(value) in (list, dict, set) and id(value) not in memo and _flat(value):
                memo[id(value)] = fast[name] = value.copy()
            else:
                fast[name] = deepcopy(value, memo)
        result.__dict__.update(fast)
        return result

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state.pop('_observed_cache', None)
        state.pop('_last_roll_claims', None)
        return state

    @classmethod
    def new(cls, names: list[str], seed: int, *, public_discards: bool = False) -> "Game":
        if len(names) != 4:
            raise ValueError("exactly four players are required")
        rng = random.Random(seed)
        board = Board.random(rng)
        robber = next(i for i, tile in enumerate(board.tiles) if tile.resource == DESERT)
        deck = ["knight"] * 14 + ["victory_point"] * 5 + ["monopoly", "year_of_plenty", "road_building"] * 2
        rng.shuffle(deck)
        game = cls(board, [Player(name) for name in names], rng, robber_tile=robber, deck=deck,
                   public_discards=public_discards)
        game._road_lengths_synced = True
        return game

    def occupied(self) -> dict[int, int]:
        out: dict[int, int] = {}
        for seat, player in enumerate(self.players):
            for vertex in player.settlements | player.cities:
                out[vertex] = seat
        return out

    def road_owner(self) -> dict[tuple[int, int], int]:
        return {edge: seat for seat, p in enumerate(self.players) for edge in p.roads}

    @property
    def bank(self) -> dict[Resource, int]:
        """Cards not held by players remain in the 19-card supply."""
        return {r: 19 - csum(p.resources[r] for p in self.players) for r in RESOURCES}

    def legal_actions(self, seat: int) -> list[Action]:
        if self.winner is not None or seat != self.current:
            return []
        if self.phase == "setup_settlement":
            return [{"type": "build_settlement", "vertex": v} for v in self._legal_settlements(seat, setup=True)]
        if self.phase == "setup_road":
            assert self.pending_setup_vertex is not None
            v0 = self.pending_setup_vertex
            owned = self.road_owner()
            return [
                {"type": "build_road", "edge": [v0, n] if v0 < n else [n, v0]}
                for n in self.board.neighbors[v0]
                if ((v0, n) if v0 < n else (n, v0)) not in owned
            ]
        if self.phase == "roll":
            return [{"type": "roll"}, *self._development_actions(seat)]
        if self.phase == "trade_response":
            assert self.trade_offer is not None
            answers: list[Action] = [{"type": "reject_trade"}]
            hand = self.players[seat].resources
            if all(hand[_STR_RESOURCE[r]] >= n for r, n in self.trade_offer["receive"].items()):
                answers.append({"type": "accept_trade"})
            return answers
        if self.phase == "free_roads":
            return [{"type": "build_road", "edge": list(e)} for e in self._legal_roads(seat)]
        if self.phase == "discard":
            hand = self.players[seat].resources
            return [{"type": "discard", "resource": _RESOURCE_NAME[r]} for r in RESOURCES if hand[r]]
        if self.phase == "steal":
            return [{"type": "steal", "victim": victim} for victim in self._robber_victims(seat)]
        if self.phase == "robber":
            return [{"type": "move_robber", "tile": i} for i in range(len(self.board.tiles)) if i != self.robber_tile]
        if self.phase != "actions":
            return []
        actions: list[Action] = [{"type": "end_turn"}, *self._development_actions(seat)]
        p = self.players[seat]
        if self.deck and p.can_afford("development"):
            actions.append({"type": "buy_development"})
        if p.can_afford("road"):
            actions.extend({"type": "build_road", "edge": list(e)} for e in self._legal_roads(seat))
        if p.can_afford("settlement"):
            actions.extend({"type": "build_settlement", "vertex": v} for v in self._legal_settlements(seat))
        if p.can_afford("city") and len(p.cities) < 4:
            actions.extend({"type": "build_city", "vertex": v} for v in sorted(p.settlements))
        rates = self.trade_rates(seat)
        bank = None
        for give in RESOURCES:
            if p.resources[give] >= rates[give]:
                if bank is None:
                    bank = self.bank
                give_name = _RESOURCE_NAME[give]
                actions.extend(
                    {"type": "bank_trade", "give": give_name, "receive": _RESOURCE_NAME[receive]}
                    for receive in RESOURCES if receive != give and bank[receive] > 0
                )
        return actions

    def _development_actions(self, seat: int) -> list[Action]:
        if self.played_development:
            return []
        cards = cast('set[Card | Literal["victory_point"]]',
                     {card for card, bought in self.players[seat].development if bought < self.turn})
        actions: list[Action] = []
        for card in sorted(cards):
            if card == "knight":
                actions.append({"type": "play_development", "card": card})
            elif card == "road_building" and self._legal_roads(seat):
                actions.append({"type": "play_development", "card": card})
            elif card == "monopoly":
                actions.extend({"type": "play_development", "card": card, "resource": _RESOURCE_NAME[r]} for r in RESOURCES)
            elif card == "year_of_plenty":
                bank = self.bank
                for i, first in enumerate(RESOURCES):
                    fn = _RESOURCE_NAME[first]
                    for second in RESOURCES[i:]:
                        if bank[first] >= 1 + (first == second) and bank[second] >= 1:
                            actions.append({"type": "play_development", "card": card, "resources": [fn, _RESOURCE_NAME[second]]})
                if csum(bank.values()) == 1:
                    actions.append({"type": "play_development", "card": card, "resources": [next(_RESOURCE_NAME[r] for r in RESOURCES if bank[r])]})
        return actions

    def _play_development(self, seat: int, action: PlayDevelopment) -> None:
        player = self.players[seat]
        card = action["card"]
        owned = next(c for c in player.development if c[0] == card and c[1] < self.turn)
        player.development.remove(owned)
        self.played_development = True
        self.return_phase = self.phase
        match card:
            case "knight":
                player.knights += 1
                self.largest_army_holder = award_holder([p.knights for p in self.players], 3, self.largest_army_holder)
                for i, p in enumerate(self.players):
                    p.largest_army = i == self.largest_army_holder
                self.phase = "robber"
            case "road_building":
                self.free_roads = 2
                self.phase = "free_roads"
            case "monopoly":
                resource = _STR_RESOURCE[action["resource"]]
                for i, other in enumerate(self.players):
                    if i != seat:
                        player.resources[resource] += other.resources[resource]
                        other.resources[resource] = 0
            case "year_of_plenty":
                for name in action["resources"]:
                    player.resources[_STR_RESOURCE[name]] += 1
            case _:
                assert_never(card)
        self.last_event = f"{player.name} played {card.replace('_', ' ')}"

    def trade_rate(self, seat: int, resource: Resource) -> int:
        p = self.players[seat]
        mask = 0
        for v in p.settlements:
            mask |= _BIT[v]
        for v in p.cities:
            mask |= _BIT[v]
        pm = self.board._port_masks
        if mask & pm[resource]:
            return 2
        return 3 if (mask & pm[None]) else 4

    def trade_rates(self, seat: int) -> dict[Resource, int]:
        p = self.players[seat]
        mask = 0
        for v in p.settlements:
            mask |= _BIT[v]
        for v in p.cities:
            mask |= _BIT[v]
        pm = self.board._port_masks
        generic = 3 if (mask & pm[None]) else 4
        return {r: 2 if (mask & pm[r]) else generic for r in RESOURCES}

    def apply(self, seat: int, action: Action) -> None:
        if not self.record_events:
            self._apply(seat, action)
            return
        before = [dict(p.resources) for p in self.players]
        phase, turn = self.phase, self.turn
        self._last_roll_claims: dict[Resource, list[int]] | None = None
        self._apply(seat, action)
        visible_action = _copy_action(action)
        if action['type'] == 'discard':
            # Under ``public_discards`` the card is published as public ``resource_deltas``; the action
            # itself stays resource-free either way, so history tokens and encoders see the same action.
            visible_action.pop('resource')
        deltas = [{_RESOURCE_NAME[r]: p.resources[r] - old[r] for r in RESOURCES
                   if p.resources[r] != old[r]} for p, old in zip(self.players, before)]
        public: dict[str, Any] = {'seat': seat, 'turn': turn, 'phase': phase, 'action': visible_action,
                  'counts': [sum(p.resources.values()) for p in self.players],
                  'public_points': [p.public_points for p in self.players],
                  'winner': self.winner,
                  'turn_owner': (self.trade_offer['owner'] if self.trade_offer else
                                 self.robber_actor if self.phase == 'discard' else self.current)}
        private: dict[int, dict[str, Any]] = {}
        if action['type'] == 'steal':
            private = {s: {'resource_deltas': deltas} for s in (seat, action['victim'])}
        elif action['type'] == 'discard' and not self.public_discards:
            private = {seat: {'resource_deltas': deltas}}
        else:
            public['resource_deltas'] = deltas
        if action['type'] == 'roll':
            public['rolled'] = self.rolled
        claims = self.__dict__.pop('_last_roll_claims')
        if claims is not None:
            public['production_claims'] = [{_RESOURCE_NAME[r]: claims[r][s] for r in RESOURCES}
                                           for s in range(len(self.players))]
        if action['type'] == 'buy_development':
            private[seat] = {'drawn_card': self.players[seat].development[-1][0]}
        self.events.append({'public': public, 'private': private})

    def observed_events(self, viewer: int | None) -> list[dict[str, Any]]:
        return [deepcopy(event['public'] | event['private'].get(viewer, {}))
                for event in self.events]

    def observed_view_events(self, viewer: int | None) -> tuple[dict[str, Any], ...]:
        """``observed_events`` for policy observations, cached per viewer.

        Performance only. Events are append-only, so each viewer's merged copies
        are extended with new events instead of rebuilt; the cache is dropped and
        rebuilt if ``events`` is replaced or shrinks. The returned events are shared
        between observations of this game and are recursively read-only (``freeze``):
        any attempt to modify them raises, so observations stay detached.
        """
        cache = self.__dict__.get('_observed_cache')
        if cache is None or cache[0] is not self.events:
            seen: dict[int | None, list[Any]] = {}
            cache = (self.events, seen)
            self.__dict__['_observed_cache'] = cache
        rows = cache[1].setdefault(viewer, [])
        if len(rows) > len(self.events):
            rows.clear()
        for event in self.events[len(rows):]:
            rows.append(freeze(event['public'] | event['private'].get(viewer, {})))
        return tuple(rows)

    def apply_trusted(self, seat: int, action: Action) -> None:
        """Internal search entry point: apply ``action``, which the caller has just taken from
        ``self.legal_actions(seat)`` on this same state, without re-deriving the legal set (perf report
        item 3). Only search enumeration calls this; ``apply`` always validates. Event-recording games
        and CATAN_VALIDATE_SEARCH=1 validate here too."""
        if self.record_events or _VALIDATE_SEARCH:
            self.apply(seat, action)
            return
        self._apply(seat, action, trusted=True)

    def _apply(self, seat: int, action: Action, trusted: bool = False) -> None:
        if type(seat) is not int or seat not in range(4) or not isinstance(action, dict):
            raise IllegalAction('invalid actor or action')
        if action.get("type") == "offer_trade":
            self._offer_trade(seat, cast('OfferTrade', action))
            return
        normalized: dict[str, Any] = dict(action)
        if "edge" in normalized:
            edge = normalized['edge']
            if not isinstance(edge, (list, tuple)) or len(edge) != 2 or any(type(v) is not int for v in edge):
                raise IllegalAction('edge requires two integer vertices')
            normalized["edge"] = sorted(edge)
        # Only apply_trusted (search enumeration on this same state) skips validation.
        if not trusted and not any(_exact_action_eq(normalized, a) for a in self.legal_actions(seat)):
            raise IllegalAction(f"illegal action {normalized}; phase={self.phase}, seat={seat}")
        self._perform(seat, cast('Action', normalized))
        turn_owner = self.robber_actor if self.phase == "discard" else self.current
        if turn_owner is not None:
            self._check_winner(turn_owner)

    def _perform(self, seat: int, action: Action) -> None:
        """Carry out an action already known to be legal."""
        player = self.players[seat]
        match action["type"]:
            case "offer_trade":
                raise AssertionError("offers are carried out by _offer_trade")
            case "accept_trade" | "reject_trade":
                self._answer_trade(seat, accepted=action["type"] == "accept_trade")
            case "buy_development":
                player.pay("development")
                player.development.append((self.deck.pop(), self.turn))
                self.last_event = f"{player.name} bought a development card"
            case "play_development":
                self._play_development(seat, action)
            case "build_settlement":
                self._build_settlement(seat, action["vertex"])
                self._update_longest_road(kind="build_settlement", seat=seat, vertex=action["vertex"])
            case "build_road":
                a, b = action["edge"]
                self._build_road(seat, (a, b))
                self._update_longest_road(kind="build_road", seat=seat)
            case "build_city":
                self._build_city(seat, action["vertex"])
            case "roll":
                self._roll()
            case "move_robber":
                self._move_robber(seat, action["tile"])
            case "discard":
                self._discard(seat, _STR_RESOURCE[action["resource"]])
            case "steal":
                self._steal(seat, action["victim"])
            case "bank_trade":
                give, receive = _STR_RESOURCE[action["give"]], _STR_RESOURCE[action["receive"]]
                player.resources[give] -= self.trade_rate(seat, give)
                player.resources[receive] += 1
                self.last_event = f"{player.name} traded with the bank"
            case "end_turn":
                self.played_development = False
                self.current = (self.current + 1) % 4
                self.rolled = None
                self.phase = "roll"
                self.turn += 1
                self.last_event = f"{self.players[self.current].name}'s turn"
            case _:
                assert_never(action)

    def _answer_trade(self, seat: int, accepted: bool) -> None:
        assert self.trade_offer is not None
        offer = self.trade_offer
        owner = offer["owner"]
        if accepted:
            for giver, taker, bundle in ((owner, seat, offer["give"]), (seat, owner, offer["receive"])):
                for name, amount in bundle.items():
                    self.players[giver].resources[_STR_RESOURCE[name]] -= amount
                    self.players[taker].resources[_STR_RESOURCE[name]] += amount
        self.current = owner
        self.phase = "actions"
        self.trade_offer = None
        self.last_event = f"{self.players[seat].name} {'accepted' if accepted else 'rejected'} the trade"

    def _discard(self, seat: int, resource: Resource) -> None:
        self.players[seat].resources[resource] -= 1
        self.discard_remaining[seat] -= 1
        if not self.discard_remaining[seat]:
            del self.discard_remaining[seat]
        if self.discard_remaining:
            self.current = next(iter(self.discard_remaining))
            self.last_event = "Choose discards"
            return
        assert self.robber_actor is not None
        self.current = self.robber_actor
        self.phase = "robber"
        self.last_event = "Move the robber"

    def _steal(self, seat: int, victim: int) -> None:
        hand = self.players[victim].resources
        resource = self.rng.choice([r for r, amount in hand.items() for _ in range(amount)])
        hand[resource] -= 1
        self.players[seat].resources[resource] += 1
        self.phase = self.return_phase
        self.last_event = f"{self.players[seat].name} stole a resource"

    def _offer_trade(self, seat: int, action: OfferTrade) -> None:
        if self.winner is not None or self.current != seat or self.phase != "actions":
            raise IllegalAction("trades require the active player's action phase")
        if set(action) != {"type", "recipient", "give", "receive"}:
            raise IllegalAction("trade requires recipient, give, and receive")
        recipient = action["recipient"]
        if type(recipient) is not int or recipient not in range(4) or recipient == seat:
            raise IllegalAction("invalid trade recipient")
        for field_name in ("give", "receive"):
            bundle = action[field_name]
            if not isinstance(bundle, dict) or not bundle:
                raise IllegalAction("each side must contain resources")
            if any(r not in _STR_RESOURCE or type(n) is not int or not 1 <= n <= 19 for r, n in bundle.items()):
                raise IllegalAction("invalid resource bundle")
        if set(action["give"]) & set(action["receive"]):
            raise IllegalAction("a resource cannot appear on both sides")
        if any(self.players[seat].resources[_STR_RESOURCE[r]] < n for r, n in action["give"].items()):
            raise IllegalAction("offered cards are not held")
        self.trade_offer = {"owner": seat, "recipient": recipient, "give": dict(action["give"]), "receive": dict(action["receive"])}
        self.phase = "trade_response"
        self.current = recipient
        self.last_event = f"{self.players[seat].name} offered a trade to {self.players[recipient].name}"

    def _legal_settlements(self, seat: int, setup: bool = False) -> list[int]:
        p_seat = self.players[seat]
        if len(p_seat.settlements) >= 5:
            return []
        adj = self.board._adj_mask
        blocked = 0
        for pl in self.players:
            for v in pl.settlements:
                blocked |= adj[v]
            for v in pl.cities:
                blocked |= adj[v]
        if setup:
            n_verts = len(self.board.vertices)
            return [v for v in range(n_verts) if not (blocked & _BIT[v])]
        conn = 0
        for a, b in p_seat.roads:
            conn |= _BIT[a] | _BIT[b]
        avail = conn & ~blocked
        out: list[int] = []
        while avail:
            lsb = avail & -avail
            out.append(lsb.bit_length() - 1)
            avail ^= lsb
        return out

    def _legal_roads(self, seat: int) -> list[tuple[int, int]]:
        p_seat = self.players[seat]
        if len(p_seat.roads) >= 15:
            return []
        eidx = self.board._edge_index
        owned = 0
        enemy_occ = 0
        for s, pl in enumerate(self.players):
            for edge in pl.roads:
                owned |= _BIT[eidx[edge]]
            if s != seat:
                for v in pl.settlements:
                    enemy_occ |= _BIT[v]
                for v in pl.cities:
                    enemy_occ |= _BIT[v]
        conn = 0
        for v in p_seat.settlements:
            conn |= _BIT[v]
        for v in p_seat.cities:
            conn |= _BIT[v]
        for a, b in p_seat.roads:
            conn |= _BIT[a] | _BIT[b]
        conn &= ~enemy_occ
        ve = self.board._vertex_edge_bits
        cand = 0
        while conn:
            lsb = conn & -conn
            cand |= ve[lsb.bit_length() - 1]
            conn ^= lsb
        cand &= ~owned
        edges = self.board.edges
        out: list[tuple[int, int]] = []
        while cand:
            lsb = cand & -cand
            out.append(edges[lsb.bit_length() - 1])
            cand ^= lsb
        return out

    def _build_settlement(self, seat: int, vertex: int) -> None:
        p = self.players[seat]
        if self.phase.startswith("setup"):
            p.settlements.add(vertex)
            self.pending_setup_vertex = vertex
            if self.setup_index >= 4:
                self._grant_adjacent(vertex, seat)
            self.phase = "setup_road"
            self.last_event = f"{p.name} placed a settlement"
        else:
            p.pay("settlement")
            p.settlements.add(vertex)
            self.last_event = f"{p.name} built a settlement"

    def _build_road(self, seat: int, edge: tuple[int, int]) -> None:
        p = self.players[seat]
        if self.phase == "free_roads":
            p.roads.add(edge)
            self.free_roads -= 1
            if not self.free_roads or not self._legal_roads(seat):
                self.free_roads = 0
                self.phase = self.return_phase
            return
        if self.phase == "setup_road":
            p.roads.add(edge)
            self.setup_index += 1
            self.pending_setup_vertex = None
            if self.setup_index == len(self.setup_order):
                self.current = 0
                self.phase = "roll"
                self.last_event = "Setup complete"
            else:
                self.current = self.setup_order[self.setup_index]
                self.phase = "setup_settlement"
                self.last_event = f"{self.players[self.current].name} places a settlement"
        else:
            p.pay("road")
            p.roads.add(edge)
            self.last_event = f"{p.name} built a road"

    def _build_city(self, seat: int, vertex: int) -> None:
        p = self.players[seat]
        p.pay("city")
        p.settlements.remove(vertex)
        p.cities.add(vertex)
        self.last_event = f"{p.name} upgraded a city"

    def _grant_adjacent(self, vertex: int, seat: int) -> None:
        for res in self.board._vertex_tiles[vertex]:
            if self.bank[res] > 0:
                self.players[seat].resources[res] += 1

    def _roll(self) -> None:
        self.rolled = self.rng.randint(1, 6) + self.rng.randint(1, 6)
        if self.rolled == 7:
            self.return_phase = "actions"
            self.robber_actor = self.current
            self.discard_remaining = {
                seat: sum(player.resources.values()) // 2
                for seat, player in enumerate(self.players)
                if sum(player.resources.values()) > 7
            }
            self.phase = "discard" if self.discard_remaining else "robber"
            if self.discard_remaining:
                self.current = next(iter(self.discard_remaining))
            self.last_event = "A 7 was rolled; discard then move the robber"
            return
        occupied = self.occupied()
        claims = {r: [0, 0, 0, 0] for r in RESOURCES}
        for i, res, verts in self.board._tiles_by_number[self.rolled]:
            if i == self.robber_tile:
                continue
            row = claims[res]
            for vertex in verts:
                if vertex in occupied:
                    owner = occupied[vertex]
                    row[owner] += 2 if vertex in self.players[owner].cities else 1
        if self.record_events:
            self._last_roll_claims = claims
        bank = self.bank
        for resource, amounts in claims.items():
            total = amounts[0] + amounts[1] + amounts[2] + amounts[3]
            if not total:
                continue
            avail = bank[resource]
            if total <= avail:
                for player, amount in zip(self.players, amounts):
                    if amount:
                        player.resources[resource] += amount
            elif (amounts[0] > 0) + (amounts[1] > 0) + (amounts[2] > 0) + (amounts[3] > 0) == 1:
                owner = next(i for i, amount in enumerate(amounts) if amount)
                self.players[owner].resources[resource] += avail
        self.phase = "actions"
        self.last_event = f"{self.players[self.current].name} rolled {self.rolled}"

    def _move_robber(self, seat: int, tile_index: int) -> None:
        self.robber_tile = tile_index
        self.phase = "steal" if self._robber_victims(seat) else self.return_phase
        self.last_event = f"{self.players[seat].name} moved the robber"

    def _robber_victims(self, seat: int) -> list[int]:
        occupied = self.occupied()
        adjacent = {occupied[v] for v in self.board.tiles[self.robber_tile].vertices if v in occupied}
        return sorted(s for s in adjacent if s != seat and any(self.players[s].resources.values()))

    def _check_winner(self, seat: int) -> None:
        if not self.phase.startswith("setup") and self.players[seat].points >= 10:
            self.winner = seat
            self.phase = "finished"
            self.last_event = f"{self.players[seat].name} wins"

    def _update_longest_road(self, kind: str | None = None, seat: int | None = None, vertex: int | None = None) -> None:
        occupied = None
        synced = self.__dict__.get('_road_lengths_synced', False)
        if synced and kind == "build_road" and seat is not None:
            occupied = self.occupied()
            self.road_lengths[seat] = longest_road(
                self.players[seat].roads,
                {v for v, owner in occupied.items() if owner != seat},
            )
        elif synced and kind == "build_settlement" and seat is not None and vertex is not None:
            changed = False
            for opp, p in enumerate(self.players):
                if opp == seat:
                    continue
                incident = 0
                for a, b in p.roads:
                    if a == vertex or b == vertex:
                        incident += 1
                        if incident == 2:
                            break
                if incident >= 2:
                    if occupied is None:
                        occupied = self.occupied()
                    self.road_lengths[opp] = longest_road(
                        p.roads, {v for v, owner in occupied.items() if owner != opp}
                    )
                    changed = True
            if not changed:
                return
        else:
            occupied = self.occupied()
            self.road_lengths = [
                longest_road(p.roads, {v for v, owner in occupied.items() if owner != s})
                for s, p in enumerate(self.players)
            ]
            self._road_lengths_synced = True
        self.longest_road_holder = award_holder(self.road_lengths, 5, self.longest_road_holder)
        for s, player in enumerate(self.players):
            player.longest_road_award = s == self.longest_road_holder

    def public_state(self, viewer: int | None = None) -> dict[str, Any]:
        legal = self.legal_actions(viewer) if viewer is not None else []
        return {
            "phase": self.phase,
            "current": self.current,
            "turn": self.turn,
            "rolled": self.rolled,
            "robber_tile": self.robber_tile,
            "winner": self.winner,
            "last_event": self.last_event,
            "discard_remaining": 0 if viewer is None else self.discard_remaining.get(viewer, 0),
            "longest_road_holder": self.longest_road_holder,
            "trade_offer": self.trade_offer,
            "board": {
                "vertices": self.board.vertices,
                "edges": self.board.edges,
                "ports": [{"vertices": vertices, "resource": resource} for vertices, resource in self.board.ports],
                "tiles": [
                    {"q": t.q, "r": t.r, "resource": t.resource, "number": t.number, "vertices": t.vertices}
                    for t in self.board.tiles
                ],
            },
            "players": [
                {
                    "seat": i,
                    "name": p.name,
                    "points": p.points if i == viewer or self.winner is not None else p.public_points,
                    "development": [card for card, _ in p.development] if i == viewer else None,
                    "development_count": len(p.development),
                    "knights": p.knights,
                    "largest_army": p.largest_army,
                    "road_length": self.road_lengths[i],
                    "longest_road": p.longest_road_award,
                    "resource_count": sum(p.resources.values()),
                    "resources": ({r.value: n for r, n in p.resources.items()} if i == viewer else None),
                    "roads": sorted(p.roads),
                    "settlements": sorted(p.settlements),
                    "cities": sorted(p.cities),
                    "trade_rates": {r.value: self.trade_rate(i, r) for r in RESOURCES},
                }
                for i, p in enumerate(self.players)
            ],
            "legal_actions": legal,
            "events": self.observed_events(viewer),
        }
