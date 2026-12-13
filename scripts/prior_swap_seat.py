"""Opt-in arena seat: Release 13 with a different unified policy checkpoint as its prior (prior-swap screens).

Release 13 (``ours:planner_hybrid_158k``) is ``joint_rank.ServingPlanner(rng, u158, PICKER, read_history=None)``
built by ``hybrid_serving.make_hybrid``. This seat builds the identical object with the same picker, the same
read_history and the same per-game RNG derivation (``decide.Bridge`` seeded with the arena participant seed), and
swaps only the model: a pinned local export of a candidate checkpoint. The candidate model feeds the same two calls
the served model feeds (beam continuations added to the menu and the capped re-rank prior); setup placement, T12s
and every other decision are unchanged. No production default, release pin or pinned dependency is touched:
``hybrid_serving._runtime`` re-verifies the hash-pinned dependencies and the torch version before the model loads.

    plugin:scripts.prior_swap_seat:make:checkpoints/prior-d100_300

The argument is the artifact stem; it must be a ``PINS`` key whose npz and meta bytes match, and the arena admits a
plugin seat only when the config declares the same stem and hashes under ``artifacts``. Exports are produced by
``scripts/prior_swap_filter.py export`` and stay local (``checkpoints/*.npz`` is ignored); only hashes are here.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]

# stem -> (npz sha256, meta sha256). Sources and method are recorded in each meta file.
PINS = {
    # #307 dense steps 100k, 200k, 300k: float64 mean of state tensors, cast to float32 (#172 comment 7672633332)
    'checkpoints/prior-d100_300': ('1e2b46639416bbfdbe7476b001ea8ff7af3faf139ecd75e6d54871c498ded8a0',
                                   '2bb155e8b9c0e91736395840c609e1d545747642dc6fee5b5283fac261151a12'),
    # #307 dense step 900k
    'checkpoints/prior-d900': ('a658f3a584d45984210aaf73b7b9058a0ce612f6dc65fbb521c36b18c40b5aa0',
                               'c83a1aebabc84cad3c257c140af57cd741fdcb3d6b33197c2478212376996c1c'),
    # policy-only continuation (#172; Ultra policy-only-172-out/policy_only_shuffle/snapshot.pt 3e34fc92...,
    # DONE.json 0239f088...)
    'checkpoints/prior-policy-only': ('37de711b6de843d822b24404e4f3d24f91c51ac229b9b84149ba0ccf40f87a5f',
                                      '3d8420675c2b7615500af4dea658215e0f3c5e1a6b11a4cbbf23b1d7315613c5'),
    # Full500 (u500 2fa81873..., fit 69df66b5...), already screened as a hybrid in #299; offline reference only
    'checkpoints/prior-full500': ('9eefc89961c5a7192c1de44831e2ae2580ceb3fdf6088bb407fb827a1a7cd12b',
                                  '014e8d275e57f034f729f4bd42ed807fa13b76a76bce44708d4431df9d3cb201'),
}


def verified_bytes(stem: str) -> tuple[bytes, str]:
    """The pinned npz bytes of ``stem`` and their sha256; raises before any torch import on any mismatch."""
    if stem not in PINS:
        raise ValueError(f'unpinned prior checkpoint {stem!r}')
    npz_pin, meta_pin = PINS[stem]
    raw = (ROOT / f'{stem}.npz').read_bytes()
    meta = (ROOT / f'{stem}.meta.json').read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if (digest != npz_pin or hashlib.sha256(meta).hexdigest() != meta_pin
            or json.loads(meta)['npz_sha256'] != npz_pin or json.loads(meta)['width'] != 64):
        raise ValueError(f'{stem}: prior checkpoint hash mismatch')
    return raw, digest


def load(stem: str):
    """(ServingPlanner class, model, npz sha256) through the served runtime checks."""
    from catan_ai import hybrid_serving
    raw, digest = verified_bytes(stem)
    planner, model = hybrid_serving._runtime(raw)
    return planner, model, digest


def make_planner(stem: str, rng):
    """Release 13 with the prior of ``stem``; everything else as ``hybrid_serving.make_hybrid``.

    Under a declared arena dtype (``catan_ai.arena_tiles``, set by ``openhex_arena.bind_tiles``) the planner is built
    exactly as ``catan_ai.bots.make_policy`` builds an ``ours`` seat: inside ``use_tiles_dtype`` and then ``attest``ed,
    so the T12s and P1 nets must run float32 on Accelerate or construction raises. Unset, nothing changes."""
    from catan_ai.arena_tiles import attest, bound_dtype
    from catan_ai.hybrid_serving import PICKER
    from catan_ai.tiles_value import use_tiles_dtype
    dtype = bound_dtype()   # refuses a bad declaration before anything loads
    planner, model, digest = load(stem)
    if dtype is None:
        bot = planner(rng, model, PICKER.copy(), None)
    else:
        with use_tiles_dtype(dtype):
            bot = attest(planner(rng, model, PICKER.copy(), None))
    bot.joint_sha256 = digest
    return bot


def game_id(seed: int, color: str) -> str:
    """Invert ``arena.participant_seed`` (any slot, non-wrapping block) to the arena game id."""
    return f'arena-{seed // 16}-r{seed // 4 % 4}-{color}'


def make(*, client, color, seed, arg):
    """Arena plugin factory: the same ``SeatDriver`` + recording ``Bridge`` an ``ours:`` seat gets."""
    from catan_ai.hybrid_serving import PRIMARY
    from catan_ai.local_checkpoint import select_parameter_checkpoint
    from tools.openhex.arena import _recording_bridge
    from tools.openhex.client import SeatDriver

    select_parameter_checkpoint()
    make_planner(arg, random.Random(0))   # fail closed at seat construction (pins, runtime, float32 attestation)

    def factory(derived_seed):
        select_parameter_checkpoint()   # as catan_ai.bots.make_policy
        return make_planner(arg, random.Random(derived_seed))

    bridge = _recording_bridge()(PRIMARY, seed=seed, factory=factory)
    return SeatDriver(client, bridge, game_id(seed, color))
