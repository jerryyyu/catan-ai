"""Opt-in Release 20 seat with the P1 placement net removed ("vpure"; experiments/r20-vpure-gs.json).

Release 20's fast seat (``vpto_perf_v3.make_fast_planner`` on the pinned encoder-v3 stem c01vm, the decision-identical
fast build of ``value_swap_seat.make_r16_vp_to_v3_seat``) places by ``value_placement.ValuePlacementMixin``: a P1
shortlist of K=8 settlement spots, then rollouts whose opponents are sampled from softmax(P1 / 0.2), scored at the end
of setup by the c01vm value net. This seat is the same build constructed without P1 (``value_placement_pure.no_p1``:
the pinned P1 export is never opened, ``setup_net`` is None) with ``value_placement_pure.PureValuePlacementMixin``
composed in front of its class (#474's P1-free placement, ported):

* settlements: every legal vertex is scored one step ahead by c01vm from our seat, the top ``M`` (16) go to the
  lookahead (the value prefilter replaces the P1 shortlist); roads: every legal setup road;
* rollouts: the rest of setup is played once in snake order with one deterministic rule for every later placement,
  ours and theirs: argmax one-step c01vm value from the placing seat (rows from another seat scored in that seat's v3
  context, ``V3ServingNet.seat_rows``);
* score: the end-of-setup position from our seat by c01vm; the best candidate is played.

Every decision after setup is Release 20's (the mixin returns ``super().choose``; Release 20's own vplace mixin stays
in the class and passes non-setup decisions through, as in the stock seat). With ``ENABLED`` False the mixin is
composed with ``VPURE`` False on the stock build (P1 loaded): Release 20 move for move. Under the declared float32
arena dtype the stock attestation (T12s-era identity: value net AND P1 float32 Accelerate) is swapped, for this build
only, for ``value_placement_pure.attest`` (value net float32 Accelerate AND no setup net).

    plugin:scripts.r20_vpure:make_r20_vpure_seat:checkpoints/value-c01vm
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache

STEM = 'checkpoints/value-c01vm'   # Release 20's value net (openhex_daemon.LADDER_VALUE_SWAP['r20'])
FACTORY = 'make_r20_vpure_seat'
IDENTITY = 'r20-vpure-v1'
ENABLED = True   # tests switch the arm off to compare with Release 20 move for move


@contextmanager
def _attest_without_p1():
    """Inside the block ``catan_ai.arena_tiles.attest`` is ``value_placement_pure.attest`` (value net float32
    Accelerate, no setup net). ``value_swap_seat.make_planner`` and ``vpto_perf_v3.make_fast_planner`` import
    ``attest`` at call time, so only the build inside the block sees it; the pinned module file is unchanged."""
    from catan_ai import arena_tiles
    from scripts import value_placement_pure as vpp
    real = arena_tiles.attest
    arena_tiles.attest = vpp.attest
    try:
        yield
    finally:
        arena_tiles.attest = real


@lru_cache(maxsize=8)
def vpure_class(base, on: bool):
    from scripts.value_placement import ValuePlacementMixin
    from scripts.value_placement_pure import PureValuePlacementMixin
    from scripts.vpto_perf_picker import LazyPicker
    if not (issubclass(base, LazyPicker) and issubclass(base, ValuePlacementMixin)):
        raise TypeError('vpure wraps the fast (lazy picker) Release 20 planner with its vplace mixin')
    return type(f'R20VPure_{"on" if on else "off"}', (PureValuePlacementMixin, base),
                {'VPURE': on, 'vpure_identity': IDENTITY})


def make_vpure_planner(arg, rng, dtype=None, on: bool | None = None):
    """``vpto_perf_v3.make_fast_planner(arg, rng, dtype)`` (same constructor, RNG draws, weights, global kernel) built
    without P1 when ``on`` (default ``ENABLED``), with the vpure mixin in front. Off: the stock build, mixin inert."""
    from scripts import value_placement_pure as vpp
    from scripts.vpto_perf_v3 import make_fast_planner
    from scripts.vpto_trade_rules import rebind_choose
    on = ENABLED if on is None else on
    if arg != STEM:
        raise ValueError(f'the vpure seat serves Release 20 ({STEM}) only, not {arg!r}')

    def build():
        return make_fast_planner(arg, rng) if dtype is None else make_fast_planner(arg, rng, dtype)

    if on:
        with vpp.no_p1(), _attest_without_p1():
            bot = build()
        if getattr(bot, 'setup_net', None) is not None:
            raise ValueError('P1 loaded in the vpure seat')
    else:
        bot = build()
    bot.__class__ = vpure_class(type(bot), on)
    rebind_choose(bot)
    bot._vpure_state()
    return bot


def play(stem: str, seed: int, dtype: str, on: bool = True, seats=None, record=None):
    """One seeded native self-play game (vpure ``on`` at ``seats``, default all four; the others the stock fast seat
    through the same builder with ``on`` False): (action-trace sha256, bots). Every move goes through ``Game.apply``.
    ``record(seat, phase, seconds)`` receives each decision's think time."""
    import hashlib
    import json
    import random
    import time

    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    seats = range(4) if seats is None else seats
    game = Game.new([f'value-swap-{i}' for i in range(4)], seed)
    bots = [make_vpure_planner(stem, random.Random(seed * 17 + i + 1), dtype, on and i in seats) for i in range(4)]
    digest = hashlib.sha256()
    while game.winner is None and game.turn < 1000:
        seat = game.current
        phase = game.phase
        obs = Observation.for_policy(game, seat, bots[seat])
        t0 = time.perf_counter()
        action = bots[seat].choose(obs, seat)
        if record is not None:
            record(seat, phase, time.perf_counter() - t0)
        digest.update(json.dumps([seat, action], sort_keys=True).encode())
        game.apply(seat, action)
    digest.update(json.dumps([game.winner, game.turn]).encode())
    return digest.hexdigest(), bots


def traces(stem: str, seed: int, games: int, dtype: str, on: bool | None = None) -> list[str]:
    """``vpto_perf_v3.traces`` for this seat itself (``openhex_arena.bind_tiles`` qualification)."""
    on = ENABLED if on is None else on
    return [play(stem, s, dtype, on)[0] for s in range(seed, seed + games)]


def make_r20_vpure_seat(*, client, color, seed, arg, counting: bool = True):
    """Arena plugin factory: Release 20's fast seat with P1 removed and vpure placement (same counted bridge, seat seed
    and derived seeds as ``vpto_perf_v3.make_r16_vp_to_v3_fast_seat``)."""
    import random

    from tools.openhex.decide_counted import R14_POLICY, policy_seat
    make_vpure_planner(arg, random.Random(0))   # fail closed at seat construction

    def factory(derived_seed):
        return make_vpure_planner(arg, random.Random(derived_seed))

    return policy_seat(R14_POLICY, client=client, color=color, seed=seed, counting=counting, factory=factory)
