"""Opt-in arena seat: Release 14 with a different prior cap (and optionally a different prior; prior-cap screen).

Release 14 (``plugin:tools.openhex.decide_counted:make_r14_seat:checkpoints/u158``) is the strict counted bridge over
``planner_hybrid_158k_d12`` = ``devcard_planner.make('D1+D2', rng)``: ``compose(ServingPlanner, 'D1+D2')(rng, u158,
PICKER.copy(), None)``. The unified-policy prior enters the plan pick in ``joint_rank.RankedPlanner._argmax`` through
``joint_rank.adjust``: each candidate loses ``min(cfg['max_penalty'], cfg['prior_weight'] * (peak - prior))`` with
``hybrid_serving.PICKER`` = {width 4, depth 5, prior_weight .05, max_penalty .15}. ``cfg`` is the picker dict the
planner is constructed with, so this seat builds the identical object with ``max_penalty`` = ``CAP`` (.30) in its own
copy of the picker. No pinned file (``hybrid_serving`` or any ``hybrid_serving.DEPENDENCIES`` entry) is edited and
no production default changes.

    plugin:scripts.prior_cap_seat:make:checkpoints/u158                 (arm a: Release 13's 158k prior, cap .30)
    plugin:scripts.prior_cap_seat:make:checkpoints/prior-policy-only    (arm b: policy-only prior, cap .30)

The argument is the prior's artifact stem: ``checkpoints/u158`` loads through ``hybrid_serving.resolve`` (release
pins), any other stem must be a ``PINS`` key whose npz and meta match (ported from the #443 prior-swap seat) and loads
through ``hybrid_serving._runtime`` (pinned dependencies and torch version re-verified). The arena admits a plugin
seat only when the config declares the same stem and hashes under ``artifacts``. Exports stay local.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]

CAP = .30   # the screened cap; Release 14 serves hybrid_serving.PICKER['max_penalty'] = .15
R13_STEM = 'checkpoints/u158'
# stem -> (npz sha256, meta sha256); from scripts/prior_swap_seat.PINS (#443, claude/prior-swap)
PINS = {
    # policy-only continuation (#172; Ultra policy-only-172-out/policy_only_shuffle/snapshot.pt 3e34fc92...,
    # DONE.json 0239f088...)
    'checkpoints/prior-policy-only': ('37de711b6de843d822b24404e4f3d24f91c51ac229b9b84149ba0ccf40f87a5f',
                                      '3d8420675c2b7615500af4dea658215e0f3c5e1a6b11a4cbbf23b1d7315613c5'),
}


def verified_bytes(stem: str) -> tuple[bytes, str]:
    """The pinned npz bytes of ``stem`` and their sha256; raises before any torch import on any mismatch."""
    if stem not in PINS:
        raise ValueError(f'unpinned prior checkpoint {stem!r}')
    npz_pin, meta_pin = PINS[stem]
    raw = (ROOT / f'{stem}.npz').read_bytes()
    meta = (ROOT / f'{stem}.meta.json').read_bytes()
    if (hashlib.sha256(raw).hexdigest() != npz_pin or hashlib.sha256(meta).hexdigest() != meta_pin
            or json.loads(meta)['npz_sha256'] != npz_pin or json.loads(meta)['width'] != 64):
        raise ValueError(f'{stem}: prior checkpoint hash mismatch')
    return raw, npz_pin


def load(stem: str):
    """(ServingPlanner class, model, npz sha256) through the served runtime checks."""
    from catan_ai import hybrid_serving
    if stem == R13_STEM:
        return hybrid_serving.resolve(hybrid_serving.PRIMARY)
    raw, digest = verified_bytes(stem)
    planner, model = hybrid_serving._runtime(raw)
    return planner, model, digest


def picker(cap: float) -> dict:
    """Release 13's picker with ``max_penalty`` = ``cap`` (a copy; ``hybrid_serving.PICKER`` is never mutated)."""
    from catan_ai.hybrid_serving import PICKER
    return {**PICKER, 'max_penalty': cap}


def _build(stem: str, rng, cap: float):
    from catan_ai.bots import DEVCARD
    from catan_ai.devcard_planner import compose
    from tools.openhex.decide_counted import R14_POLICY
    base, model, digest = load(stem)   # fail closed before construction
    bot = compose(base, DEVCARD[R14_POLICY])(rng, model, picker(cap), None)   # as devcard_planner.make
    bot.joint_sha256 = digest
    return bot


def make_planner(stem: str, rng, cap: float | None = None, dtype: str | None = None):
    """Release 14's policy (D1+D2 on Release 13) with the prior of ``stem`` capped at ``cap`` (default ``CAP``).

    ``dtype`` None follows the declared arena dtype (``catan_ai.arena_tiles``): unset builds float64 as
    ``bots.make_policy`` does; float32 builds inside ``use_tiles_dtype`` and is ``attest``ed (T12s and P1 float32 on
    Accelerate, or construction raises). An explicit ``dtype`` (the float64/float32 trace qualification) builds at
    that dtype, as ``t14_preflight.traces`` builds an ``ours`` policy."""
    from catan_ai.arena_tiles import attest, bound_dtype
    from catan_ai.local_checkpoint import select_parameter_checkpoint
    from catan_ai.tiles_value import use_tiles_dtype
    cap = CAP if cap is None else cap
    select_parameter_checkpoint()   # as catan_ai.bots.make_policy
    if dtype is not None:
        with use_tiles_dtype(dtype):
            return _build(stem, rng, cap)
    bound = bound_dtype()   # refuses a bad declaration before anything loads
    if bound is None:
        return _build(stem, rng, cap)
    with use_tiles_dtype(bound):
        return attest(_build(stem, rng, cap))


def traces(stem: str, seed: int, games: int, dtype: str) -> list[str]:
    """``t14_preflight.traces`` for this seat (cap ``CAP``): per-game action-trace sha256 of seeded self-play at
    ``dtype``, each seat built with ``bots.make_policy``'s derived seed (``s * 17 + i + 1``)."""
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    out = []
    for s in range(seed, seed + games):
        game = Game.new([f'prior-cap-{i}' for i in range(4)], s)
        bots = [make_planner(stem, random.Random(s * 17 + i + 1), dtype=dtype) for i in range(4)]
        digest = hashlib.sha256()
        while game.winner is None and game.turn < 1000:
            seat = game.current
            action = bots[seat].choose(Observation.for_policy(game, seat, bots[seat]), seat)
            digest.update(json.dumps([seat, action], sort_keys=True).encode())
            game.apply(seat, action)
        digest.update(json.dumps([game.winner, game.turn]).encode())
        out.append(digest.hexdigest())
    return out


def make(*, client, color, seed, arg, counting: bool = True):
    """Arena plugin factory: ``decide_counted.policy_seat`` on the Release 14 policy (strict counted bridge), every
    per-game policy built by ``make_planner(arg, ...)`` with the same derived seed and RNG as ``bots.make_policy``.
    ``counting=False`` gives the arena's ``ours`` recording bridge over the same factory (tests only)."""
    from tools.openhex.decide_counted import R14_POLICY, policy_seat
    make_planner(arg, random.Random(0))   # fail closed at seat construction (pins, runtime, float32 attestation)

    def factory(derived_seed):
        return make_planner(arg, random.Random(derived_seed))

    return policy_seat(R14_POLICY, client=client, color=color, seed=seed, counting=counting, factory=factory)
