"""Every seat of ours, as one closed union. A seat is data; the functions below are the only code that branches on it.

``parse`` reads an arena spec once, at the boundary. ``build`` makes the planner of one game, ``traces`` hashes seeded
self-play (the float64/float32 qualification), ``drive`` makes the arena participant. A new kind of seat is a new
dataclass: the type checker then names every ``match`` that must handle it.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import random
from typing import TYPE_CHECKING, Any, assert_never

from scripts.compose import play_digest
from scripts.value_swap_seat import (PINS_V3, RELEASE_14, RELEASE_16, RELEASE_16_VP, RELEASE_17, RELEASE_18, Dtype,
                                     Layer)

if TYPE_CHECKING:
    from catan_ai.bots import Policy, PolicyName
    from tools.openhex.client import SeatDriver

C01VM, C02V = 'checkpoints/value-c01vm', 'checkpoints/value-c02v'
COUNTED: PolicyName = 'planner_hybrid_158k_d12'   # Release 14's policy: the name every counted seat's bridge carries


@dataclass(frozen=True, slots=True)
class Stock:
    """A ``bots.make_policy`` policy."""
    policy: PolicyName


@dataclass(frozen=True, slots=True)
class Swap:
    """Release 14 plus ``layers`` with the actions-phase value net ``stem`` (Releases 15 to 19)."""
    stem: str
    layers: tuple[Layer, ...]


@dataclass(frozen=True, slots=True)
class Fast:
    """Release 18's layers on an encoder-v3 net, built for speed with the same decisions. ``full_prior`` keeps the
    policy prior of every pick for search recording."""
    stem: str
    full_prior: bool = False


@dataclass(frozen=True, slots=True)
class Closer:
    """Releases 21 and 22: ``Fast`` plus the endgame layer. ``turn_net`` adds Release 23's second net."""
    stem: str
    turn_net: bool = False


@dataclass(frozen=True, slots=True)
class Look:
    """``Closer`` with look-ahead on its close plans; with ``turn_net``, Release 24."""
    stem: str
    turn_net: bool = False


Seat = Stock | Swap | Fast | Closer | Look


def _on(stems: tuple[str, ...], make: Callable[[str], Seat]) -> Callable[[str], Seat]:
    def checked(stem: str) -> Seat:
        if stem not in stems:
            raise ValueError(f'this seat serves {", ".join(stems)} only, not {stem!r}')
        return make(stem)
    return checked


def _counted(stems: Mapping[str, PolicyName]) -> Callable[[str], Seat]:
    return _on(tuple(stems), lambda stem: Stock(stems[stem]))


V3 = tuple(PINS_V3)
# The names are those the committed declarations use: ``plugin:<module>:<factory>:<stem>``.
FACTORIES: dict[str, Callable[[str], Seat]] = {
    'tools.openhex.decide_counted:make_seat': _counted({
        'checkpoints/value_tiles_va_t9': 'planner_pv2_tiles_va_t9', 'checkpoints/u158': 'planner_hybrid_158k'}),
    'tools.openhex.decide_counted:make_r14_seat': _counted({'checkpoints/u158': COUNTED}),
    'scripts.value_swap_seat:make_r15_seat': lambda stem: Swap(stem, RELEASE_14),
    'scripts.value_swap_seat:make_r15_ta_value_seat': lambda stem: Swap(stem, RELEASE_16),
    'scripts.value_swap_seat:make_r16_vplace_seat': lambda stem: Swap(stem, RELEASE_16_VP),
    'scripts.value_swap_seat:make_r16_vh_to_seat': lambda stem: Swap(stem, RELEASE_17),
    'scripts.value_swap_seat:make_r16_vp_to_seat': lambda stem: Swap(stem, RELEASE_18),
    'scripts.value_swap_seat:make_r16_vp_to_v3_seat': _on(V3, lambda stem: Swap(stem, RELEASE_18)),
    'scripts.vpto_perf_v3:make_r16_vp_to_v3_fast_seat': _on(V3, Fast),
    'scripts.vpto_perf_record_priors:make_r16_vp_to_v3_record_seat': _on(V3, lambda stem: Fast(stem, full_prior=True)),
    'scripts.r20_closer_dc:make_r20_closer_dc_seat': _on((C01VM, C02V), Closer),
    'scripts.r20_closer_dc:make_r23_seat': _on((C02V,), lambda stem: Closer(stem, turn_net=True)),
    'scripts.lookahead:make_r22_look_seat': _on((C02V,), Look),
    'scripts.lookahead:make_r23_look_seat': _on((C02V,), lambda stem: Look(stem, turn_net=True)),
}


def parse(spec: str) -> Seat | None:
    """The seat of an arena spec; None when it is somebody else's bot. Raises on one of our factories misused."""
    from catan_ai.bots import parse_policy
    kind, _, rest = spec.partition(':')
    if kind == 'ours':
        return Stock(parse_policy(rest))
    module, _, tail = rest.partition(':')
    factory, _, stem = tail.partition(':')
    make = FACTORIES.get(f'{module}:{factory}') if kind == 'plugin' else None
    if make is None:
        return None
    if not stem:
        raise ValueError(f'{spec}: name the value-net stem')
    return make(stem)


def build(seat: Seat, seed: int, dtype: Dtype | None = None) -> Policy:
    """The planner of one game. ``dtype`` None follows the declared arena dtype and attests it; an explicit one builds
    at that precision without attesting (qualification traces, the ladder)."""
    rng = random.Random(seed)
    match seat:
        case Stock(policy=policy):
            from catan_ai.bots import make_policy
            from catan_ai.tiles_value import current_tiles_dtype, use_tiles_dtype
            with use_tiles_dtype(dtype or current_tiles_dtype()):
                return make_policy(policy, seed)
        case Swap(stem=stem, layers=layers):
            from scripts.value_swap_seat import make_planner
            return make_planner(stem, rng, dtype, layers)
        case Fast(stem=stem, full_prior=False):
            from scripts.vpto_perf_v3 import make_fast_planner
            return make_fast_planner(stem, rng, dtype)
        case Fast(stem=stem):
            from scripts import vpto_perf_v3   # read at call time: onpolicy_rows patches it per game
            return vpto_perf_v3.make_record_planner(stem, rng, dtype)
        case Closer(stem=stem, turn_net=turn_net):
            from scripts.r20_closer_dc import make_closer_planner
            return make_closer_planner(stem, rng, dtype, turn_net=turn_net)
        case Look(stem=stem, turn_net=turn_net):
            from scripts.lookahead import make_look_planner
            return make_look_planner(stem, rng, dtype, turn_net=turn_net)
        case _:
            assert_never(seat)


def encoder_v3(seat: Seat) -> bool:
    return not isinstance(seat, Stock) and seat.stem in PINS_V3


def traces(seat: Seat, seed: int, games: int, dtype: Dtype) -> list[str]:
    """Per-game action-trace SHA-256 of seeded self-play of four such seats at ``dtype``."""
    name = seat.policy if isinstance(seat, Stock) else 'value-swap'
    names = [f'{name}-{i}' for i in range(4)]
    return [play_digest(names, [build(seat, s * 17 + i + 1, dtype) for i in range(4)], s)
            for s in range(seed, seed + games)]


def _diagnostics(seat: Seat, bot: Any) -> list[dict[str, Any]]:
    """Descriptive per-game counters for the receipt row; never gating."""
    match seat:
        case Look():
            return [{'decision': 'lookahead', 'lookahead': dict(bot.look_stats)},
                    {'decision': 'closer_dc', 'closer_dc': bot.cd_diagnostics()}]
        case Closer(turn_net=turn_net):
            return [{'decision': 'closer_dc',
                     'closer_dc': {'arm': 'R23' if turn_net else 'C', **bot.cd_diagnostics()}}]
        case Stock() | Swap() | Fast():
            return []
        case _:
            assert_never(seat)


def drive(seat: Seat, *, client: Any, color: str, seed: int) -> SeatDriver:
    """The arena participant: our planner behind the strict card-counting bridge."""
    from tools.openhex.decide_counted import policy_seat
    build(seat, 0)   # fail closed at seat construction
    made: list[Policy] = []

    def factory(derived_seed: int) -> Policy:
        made.append(build(seat, derived_seed))
        return made[-1]

    policy = seat.policy if isinstance(seat, Stock) else COUNTED
    driver = policy_seat(policy, client=client, color=color, seed=seed, factory=factory)
    bridge, end = driver.bridge, driver.bridge.end_game

    def end_game(game_id: str) -> Any:
        bridge.diagnostics += [entry for bot in made for entry in _diagnostics(seat, bot)]
        made.clear()
        return end(game_id)

    bridge.end_game = end_game
    return driver
