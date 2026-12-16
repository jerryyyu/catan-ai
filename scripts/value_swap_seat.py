"""Opt-in arena seat: Release 13 with a different actions-phase value net (value-swap screens).

Release 13 (``ours:planner_hybrid_158k``) is ``hybrid_serving.make_hybrid(PRIMARY, rng)``: a
``joint_rank.ServingPlanner`` whose base, ``openhex_tuned.OpenHexTunedP1T12sPlanner``, scores actions-phase
afterstates with the released T12s tiles net (``self.net``). This seat builds Release 13 through ``make_hybrid``
itself (u158 prior, PICKER, read_history None, P1 setup net, every release pin and pinned dependency re-verified)
and then replaces ``self.net`` with a pinned local export of a candidate tiles net, exactly as the T12 and OH1 DEV
planners replace it (``openhex_p1et_t12``). Nothing else changes; no production default, release pin or pinned
dependency is touched.

    plugin:scripts.value_swap_seat:make:checkpoints/value-t15c

The argument is the export stem; it must be a ``PINS`` key whose npz, meta and source .pt digests match, and the arena
admits a plugin seat only when the config declares the same stem and hashes under ``artifacts``. Exports are produced
by ``scripts/export_tiles_npz.py`` (the method that produced the served T12s bytes, re-checked byte-for-byte) and stay
local (``checkpoints/*.npz`` is ignored); only hashes and the meta are committed.

Under a declared arena dtype (``catan_ai.arena_tiles``) both the release build and the swapped net load inside
``use_tiles_dtype`` and the finished seat is ``attest``ed, so the swapped net (``net``) and the P1 net (``setup_net``)
must run float32 on Accelerate or construction raises. ``scripts/openhex_arena.bind_tiles`` also qualifies this seat
(float64 vs float32 self-play traces, ``traces``) and seals its identity before any game.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]

# A pin whose checkpoint does not exist yet (the arm's offline gate has not passed); never a sha256.
PENDING = 'pending: sha256 to be bound after the offline gate passes'


def pending(pin) -> bool:
    return isinstance(pin, str) and pin.startswith('pending')


# stem -> (value arm, npz sha256, meta sha256, source .pt sha256)
PINS = {
    # T15 arm t15c (experiments/value-t15c.json; Ultra runs/value-t15c-v1/t15c.pt). Export:
    # uv run --with numpy --with torch==2.15.0 python scripts/export_tiles_npz.py --pt t15c.pt
    #   --npz checkpoints/value-t15c.npz --meta checkpoints/value-t15c.meta.json --source-run 'runs/value-t15c-v1 (ultra)'
    'checkpoints/value-t15c': ('t15c', 'e4781540472d6ea5e830e7102cd00ebe7688455c78af0157fd9269680ebee5a9',
                               '745958bcd440dd44420fc6a1c473c6c46c57ec639027918ef41413d1e0a77a96',
                               'dce6ef54d6db923b0b4d42462347261780f0d99cad91f26e2eb754e3e84983aa'),
    # T16 (experiments/value-t16.json; Ultra runs/value-t16-v1/t16.pt; offline gate PASS t16-gate.json d1d13ea6...,
    # t14b point check t16-t14b-check.json b1cbce3a...). Export, as t15c's:
    # uv run --with numpy --with torch==2.15.0 python scripts/export_tiles_npz.py --pt t16.pt
    #   --npz checkpoints/value-t16.npz --meta checkpoints/value-t16.meta.json --source-run 'runs/value-t16-v1 (ultra)'
    'checkpoints/value-t16': ('t16', '2aaae92cbf7c8dab9a47576c964d9e550c573fe68fe2c644d875c2763a5820ad',
                              'ab8e04971294f276fab30e5cddd53db9497cea7efd24166cbfed93dd77d93543',
                              'd342fcafea4768f929dac0eba07bc17c93c3ab1741aa0417490fffda63fcbdd1'),
    # experiments/r16-models-dev.json arms B and C, declared PENDING before training (``verify`` refuses a PENDING pin)
    # and bound after each passed its offline gate.
    # T17 (experiments/value-t17.json, #456 at 5097e74: from scratch with the GoodSettler rows; Ultra
    # runs/value-t17-v1/t17.pt; offline gate PASS t17-gate.json 1afc6e36746eb2e6...). Export, as t15c's:
    # uv run --with numpy --with torch==2.15.0 python scripts/export_tiles_npz.py --pt t17.pt
    #   --npz checkpoints/value-t17.npz --meta checkpoints/value-t17.meta.json --source-run 'runs/value-t17-v1 (ultra)'
    'checkpoints/value-t17': ('t17', 'ed7f507d636d7d63d33cb1d7a1c861c7ce9d91e809fb82db5e27def6614e6f87',
                              'fd63b3cd25ea7a4703ac93e01628f2b1b27bb321a6dddc5750440c4ef5a14805',
                              '607b04fe6545f29a62ef3f9631bb1057b8bf547868db290fbeb1a913106cc536'),
    # T17w (the warm-start variant declared on claude/t17w; Ultra runs/value-t17w-v1/t17w.pt; offline gate PASS
    # t17w-gate.json 97215fcbb3bb89dd...). Export: as t17's, --pt t17w.pt --npz/--meta checkpoints/value-t17w.*
    #   --source-run 'runs/value-t17w-v1 (ultra)'
    'checkpoints/value-t17w': ('t17w', '78b2384e271cf63ee5b73f6f50eeabaf56e2ad78233f68e5b62cc8d05163e752',
                               '27e08a25e8d14ee55369345c8476d083a0f102b81812d47b0e6ca5d95581972e',
                               'fe6641573efe46871bc3721e8af46b950f1832d4469c10eb0871d3fe2c738eb4'),
    # Identity control (tests only, never screened): the released T12s export Release 13 already serves.
    'checkpoints/value_tiles_va_t12s': ('t12s', 'ce4d40a8f3fced3ef6fee01082f67c4a50dfc12e1e3374818588cbcad26a7b3e',
                                        '5257ce389f8709a2a8957f952845ad368958536ed05c6eea68c61fe6cfaa111f',
                                        '570f2b3db7d51c02ab67ecb16c890b06bd8507a0e1f186b05d332f42d89bbb6e'),
}


def verify(stem: str) -> str:
    """The value arm of ``stem`` after its npz and meta bytes match the pins; raises before anything loads."""
    if stem not in PINS:
        raise ValueError(f'unpinned value checkpoint {stem!r}')
    arm, npz_pin, meta_pin, pt_pin = PINS[stem]
    if any(pending(p) for p in (npz_pin, meta_pin, pt_pin)):
        raise ValueError(f'{stem}: {PENDING}')
    raw = (ROOT / f'{stem}.npz').read_bytes()
    meta_raw = (ROOT / f'{stem}.meta.json').read_bytes()
    meta = json.loads(meta_raw)
    if (hashlib.sha256(raw).hexdigest() != npz_pin or hashlib.sha256(meta_raw).hexdigest() != meta_pin
            or meta.get('npz_sha256') != npz_pin or meta.get('pt_sha256') != pt_pin or meta.get('value_arm') != arm):
        raise ValueError(f'{stem}: value checkpoint hash mismatch')
    return arm


def load_net(stem: str):
    """The pinned tiles net of ``stem`` at the current ``use_tiles_dtype`` (the loader re-checks SHA and parity)."""
    from catan_ai.tiles_value import load_tiles_value_net
    verify(stem)
    net = load_tiles_value_net(ROOT / stem)
    if net.meta.get('npz_sha256') != PINS[stem][1]:
        raise ValueError(f'{stem}: loaded other weights')
    return net


# Base policies a swapped seat may build: Release 13 (``make``) and the Release 14 policy, Release 13 + D1+D2
# dev-card play (``make_r15_seat``). Each base is built by the exact constructor ``bots.make_policy`` uses for it.
R13_BASE = 'planner_hybrid_158k'
R14_BASE = 'planner_hybrid_158k_d12'
# Release 15 + leader-aware trade answers (scripts/trade_answers_r15.py, experiments/trade-answers-r15-dev.json): the
# R14_BASE planner with trade_answers_r15.TradeAnswerMixin composed in front after it is built (same constructor, RNG
# draws and weights); one base per arm.
TA_BASES = {'planner_hybrid_158k_d12_ta_rule': 'rule', 'planner_hybrid_158k_d12_ta_value': 'value'}
# Release 16 + value-net placement (scripts/value_placement.py, experiments/value-placement-r16-dev.json): the Release 16
# base (TA=value) with value_placement.ValuePlacementMixin composed in front after it is built (same constructor, RNG
# draws and weights); only the four setup decisions change.
VPLACE_BASES = {'planner_hybrid_158k_d12_ta_value_vplace': 'planner_hybrid_158k_d12_ta_value'}
# Release 16 (R15 + value-net trade answers, the TA_BASES 'value' base) + one value-net heuristic arm
# (scripts/value_heuristics_r16.py, experiments/value-heuristics-r16-dev.json): ValueHeuristicMixin composed in front of
# the built Release 16 planner; one base per arm.
R16_BASE = 'planner_hybrid_158k_d12_ta_value'
VH_BASES = {f'{R16_BASE}_vh_{arm}': arm for arm in ('to', 'rb', 'dc')}
# Stacking check (experiments/vp-to-stack.json): R16-VP + value-net trade offers = the TO base (Release 16 +
# ValueHeuristicMixin arm 'to') with ValuePlacementMixin composed in front, exactly as VPLACE_BASES composes it on
# Release 16. Kept apart from VPLACE_BASES, which openhex_daemon.value_net reads as a trade-answer release base.
STACK_BASES = {f'{R16_BASE}_vh_to_vplace': f'{R16_BASE}_vh_to'}
# Release 16 (= the value arm base) with the t15c arm's plan-ranking head as its re-rank prior
# (scripts/tiles_prior_seat.attach_head; experiments/r16-models-dev.json arm D): one base per pinned head.
HEAD_BASES = {'planner_hybrid_158k_d12_ta_value_head_t15c': 'runs/tiles-policy-head-v1/t15c.pt'}
# Option A (experiments/t15c-frozen-head-dev.json): a base above with u158 replaced in both roles (beam proposals and
# the capped prior) by the frozen-trunk t15c head (scripts/frozen_head_seat.py). The inner base is built without ever
# loading u158 (frozen_head_seat.release14_without_u158), then HeadOnlyMixin + TilesPriorMixin go in front.
FH_BASES = {f'{R16_BASE}_vh_to_vplace_fh': f'{R16_BASE}_vh_to_vplace',
            'planner_hybrid_158k_d12_ta_value_vplace_fh': 'planner_hybrid_158k_d12_ta_value_vplace'}
BASES = (R13_BASE, R14_BASE, *TA_BASES, *VPLACE_BASES, *VH_BASES, *STACK_BASES, *HEAD_BASES, *FH_BASES)


def _base(base: str, rng, joint: bool = True):
    """``joint`` False builds the Release 14 core without u158 (only reachable through ``FH_BASES``)."""
    if base in FH_BASES:
        from scripts.frozen_head_seat import HEAD, attach_head_only
        from scripts.tiles_prior_seat import load_head
        head = load_head(HEAD)   # fail closed (unpinned, pending or mismatched) before the release loads
        return attach_head_only(_base(FH_BASES[base], rng, joint=False), head)
    if base in VPLACE_BASES or base in STACK_BASES:
        from scripts.value_placement import attach as attach_vplace
        return attach_vplace(_base(VPLACE_BASES.get(base) or STACK_BASES[base], rng, joint))
    if not joint and (base == R13_BASE or base in HEAD_BASES):
        raise ValueError(f'{base!r} has no u158-free build')
    if base == R13_BASE:
        from catan_ai.hybrid_serving import make_hybrid
        return make_hybrid(base, rng)
    if base in HEAD_BASES:
        from scripts.tiles_prior_seat import attach_head, load_head
        head = load_head(HEAD_BASES[base])   # fail closed (unpinned, pending or mismatched) before the release loads
        return attach_head(_base('planner_hybrid_158k_d12_ta_value', rng), head)
    if base == R14_BASE or base in TA_BASES or base in VH_BASES:
        from catan_ai.bots import DEVCARD
        from catan_ai.devcard_planner import make as make_devcard
        if joint:
            bot = make_devcard(DEVCARD[R14_BASE], rng)
        else:
            from scripts.frozen_head_seat import release14_without_u158
            bot = release14_without_u158(rng)
        if base in TA_BASES or base in VH_BASES:
            from scripts.trade_answers_r15 import attach
            attach(bot, TA_BASES[R16_BASE if base in VH_BASES else base])
        if base in VH_BASES:
            from scripts.value_heuristics_r16 import attach as attach_vh
            attach_vh(bot, VH_BASES[base])
        return bot
    raise ValueError(f'unknown value-swap base {base!r}')


def _build(stem: str, rng, dtype: str | None, base: str = R13_BASE):
    arm = verify(stem)   # fail closed before the release loads
    bot = _base(base, rng)
    bot.net = load_net(stem)
    bot.VALUE_ARM = arm   # admission_identity reports the swapped arm and its npz
    return bot


def make_planner(stem: str, rng, dtype: str | None = None, base: str = R13_BASE):
    """``base`` (Release 13 by default; ``R14_BASE`` for the Release 15 candidate) with the value net of ``stem``.

    ``dtype`` None follows the declared arena dtype (``arena_tiles.bound_dtype``): unset builds float64 as
    ``make_policy`` does; float32 builds inside ``use_tiles_dtype`` and ``attest``s. An explicit ``dtype`` (the
    float64/float32 qualification traces) builds at that dtype without attesting, as ``t14_preflight.traces`` does."""
    from catan_ai.arena_tiles import attest, bound_dtype
    from catan_ai.local_checkpoint import select_parameter_checkpoint
    from catan_ai.tiles_value import use_tiles_dtype
    select_parameter_checkpoint()   # as catan_ai.bots.make_policy
    if dtype is not None:
        with use_tiles_dtype(dtype):
            return _build(stem, rng, dtype, base)
    bound = bound_dtype()   # refuses a bad declaration before anything loads
    if bound is None:
        return _build(stem, rng, None, base)
    with use_tiles_dtype(bound):
        return attest(_build(stem, rng, bound, base))


def traces(stem: str, seed: int, games: int, dtype: str, base: str = R13_BASE) -> list[str]:
    """``t14_preflight.traces`` for this seat: per-game action-trace sha256 of seeded self-play at ``dtype``."""
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    out = []
    for s in range(seed, seed + games):
        game = Game.new([f'value-swap-{i}' for i in range(4)], s)
        bots = [make_planner(stem, random.Random(s * 17 + i + 1), dtype, base) for i in range(4)]
        digest = hashlib.sha256()
        while game.winner is None and game.turn < 1000:
            seat = game.current
            action = bots[seat].choose(Observation.for_policy(game, seat, bots[seat]), seat)
            digest.update(json.dumps([seat, action], sort_keys=True).encode())
            game.apply(seat, action)
        digest.update(json.dumps([game.winner, game.turn]).encode())
        out.append(digest.hexdigest())
    return out


def game_id(seed: int, color: str) -> str:
    """Invert ``arena.participant_seed`` (any slot, non-wrapping block) to the arena game id."""
    return f'arena-{seed // 16}-r{seed // 4 % 4}-{color}'


def make(*, client, color, seed, arg):
    """Arena plugin factory: the same ``SeatDriver`` + recording ``Bridge`` an ``ours:`` seat gets."""
    from catan_ai.hybrid_serving import PRIMARY
    from tools.openhex.arena import _recording_bridge
    from tools.openhex.client import SeatDriver

    make_planner(arg, random.Random(0))   # fail closed at seat construction (pins, release, float32 attestation)

    def factory(derived_seed):
        return make_planner(arg, random.Random(derived_seed))

    bridge = _recording_bridge()(PRIMARY, seed=seed, factory=factory)
    return SeatDriver(client, bridge, game_id(seed, color))


# Release 15 candidate (experiments/r15-heldout.json): the Release 14 seat (strict counted bridge + D1+D2 dev-card
# play, ``decide_counted.make_r14_seat``) with the swapped value net, built per game by ``make_planner`` on R14_BASE.
FACTORY_BASES = {'make': R13_BASE, 'make_r15_seat': R14_BASE, 'make_r15_ta_rule_seat': 'planner_hybrid_158k_d12_ta_rule',
                 'make_r15_ta_value_seat': 'planner_hybrid_158k_d12_ta_value',
                 'make_r16_vplace_seat': 'planner_hybrid_158k_d12_ta_value_vplace',
                 **{f'make_r16_vh_{arm}_seat': base for base, arm in VH_BASES.items()},
                 'make_r16_vp_to_seat': f'{R16_BASE}_vh_to_vplace',
                 'make_r16_head_seat': 'planner_hybrid_158k_d12_ta_value_head_t15c',
                 'make_r16_vp_to_fh_seat': f'{R16_BASE}_vh_to_vplace_fh',
                 'make_r16_vplace_fh_seat': 'planner_hybrid_158k_d12_ta_value_vplace_fh'}


def make_r15_seat(*, client, color, seed, arg, counting: bool = True, base: str = R14_BASE):
    """Arena plugin factory: ``decide_counted.policy_seat`` on the Release 14 policy, every per-game policy built by
    ``make_planner(arg, ..., base=R14_BASE)`` (same derived seed and RNG as ``bots.make_policy``). ``counting=False``
    gives the arena's ``ours`` recording bridge over the same factory (the equivalence tests' control)."""
    from tools.openhex.decide_counted import R14_POLICY, policy_seat
    if R14_POLICY != R14_BASE:
        raise ValueError('Release 14 policy moved; re-declare the Release 15 seat')
    make_planner(arg, random.Random(0), base=base)   # fail closed at seat construction

    def factory(derived_seed):
        return make_planner(arg, random.Random(derived_seed), base=base)

    return policy_seat(R14_POLICY, client=client, color=color, seed=seed, counting=counting, factory=factory)


def make_r15_ta_rule_seat(*, client, color, seed, arg, counting: bool = True):
    """Arena plugin factory for the trade-answer rule arm (experiments/trade-answers-r15-dev.json): ``make_r15_seat``
    with every per-game policy built on the rule base (Release 15 + ``TradeAnswerMixin``, arm 'rule'). Same counted
    bridge, seat seed, derived seeds and value net as the Release 15 seat."""
    return make_r15_seat(client=client, color=color, seed=seed, arg=arg, counting=counting,
                         base=FACTORY_BASES['make_r15_ta_rule_seat'])


def make_r15_ta_value_seat(*, client, color, seed, arg, counting: bool = True):
    """Arena plugin factory for the trade-answer value arm: as ``make_r15_ta_rule_seat`` with arm 'value'."""
    return make_r15_seat(client=client, color=color, seed=seed, arg=arg, counting=counting,
                         base=FACTORY_BASES['make_r15_ta_value_seat'])


def make_r16_vplace_seat(*, client, color, seed, arg, counting: bool = True):
    """Arena plugin factory for the value-placement arm (experiments/value-placement-r16-dev.json): the Release 16 seat
    (``make_r15_ta_value_seat``) with every per-game policy built on the vplace base (Release 16 +
    ``value_placement.ValuePlacementMixin``). Same counted bridge, seat seed, derived seeds and value net; only the
    setup settlements and roads change."""
    return make_r15_seat(client=client, color=color, seed=seed, arg=arg, counting=counting,
                         base=FACTORY_BASES['make_r16_vplace_seat'])


def make_r16_vh_to_seat(*, client, color, seed, arg, counting: bool = True):
    """Arena plugin factory for the value-heuristic offer arm (experiments/value-heuristics-r16-dev.json): the Release 16
    seat (``make_r15_ta_value_seat``) with ``value_heuristics_r16.ValueHeuristicMixin`` (arm 'to') in front of every
    per-game policy. Same counted bridge, seat seed, derived seeds and value net as the Release 16 seat."""
    return make_r15_seat(client=client, color=color, seed=seed, arg=arg, counting=counting,
                         base=FACTORY_BASES['make_r16_vh_to_seat'])


def make_r16_vh_rb_seat(*, client, color, seed, arg, counting: bool = True):
    """As ``make_r16_vh_to_seat`` with arm 'rb' (robber move and steal)."""
    return make_r15_seat(client=client, color=color, seed=seed, arg=arg, counting=counting,
                         base=FACTORY_BASES['make_r16_vh_rb_seat'])


def make_r16_vh_dc_seat(*, client, color, seed, arg, counting: bool = True):
    """As ``make_r16_vh_to_seat`` with arm 'dc' (discard on a 7)."""
    return make_r15_seat(client=client, color=color, seed=seed, arg=arg, counting=counting,
                         base=FACTORY_BASES['make_r16_vh_dc_seat'])


def make_r16_vp_to_seat(*, client, color, seed, arg, counting: bool = True):
    """Arena plugin factory for the stacking check (experiments/vp-to-stack.json): R16-VP + value-net trade offers. The
    Release 16 seat with ``value_heuristics_r16.ValueHeuristicMixin`` (arm 'to') and ``value_placement.ValuePlacementMixin``
    in front of every per-game policy (base ``..._vh_to_vplace``: the TO planner with vplace placement). In setup it is
    ``make_r16_vplace_seat``; after setup it is ``make_r16_vh_to_seat``. Same counted bridge, seat seed, derived seeds
    and value net."""
    return make_r15_seat(client=client, color=color, seed=seed, arg=arg, counting=counting,
                         base=FACTORY_BASES['make_r16_vp_to_seat'])


# Release 16 = ``make_r15_ta_value_seat`` (experiments/r16-heldout.json). Its value net drives both plan scoring and
# the trade answers: ``_build`` sets ``self.net`` after the mixin is attached and ``value_answer`` scores through
# ``planner._logits`` (``self.net``), so ``make_r15_ta_value_seat:<stem>`` is Release 16 with the net of ``<stem>``
# in both places (experiments/r16-models-dev.json arms A-C; tests/test_r16_models.py).


def make_r16_head_seat(*, client, color, seed, arg, counting: bool = True):
    """Arena plugin factory for experiments/r16-models-dev.json arm D: the Release 16 seat (``make_r15_ta_value_seat``)
    with every per-game policy built on the head base (Release 16 + ``tiles_prior_seat.TilesPriorMixin`` holding the
    pinned t15c plan-ranking head). Same counted bridge, seat seed, derived seeds and value net as Release 16."""
    return make_r15_seat(client=client, color=color, seed=seed, arg=arg, counting=counting,
                         base=FACTORY_BASES['make_r16_head_seat'])


def make_r16_vp_to_fh_seat(*, client, color, seed, arg, counting: bool = True):
    """Arena plugin factory for experiments/t15c-frozen-head-dev.json (base R16+VP+TO): ``make_r16_vp_to_seat`` with u158
    replaced in both roles by the frozen-trunk t15c head (``frozen_head_seat``); u158 is never loaded. Same counted
    bridge, seat seed, derived seeds and value net."""
    return make_r15_seat(client=client, color=color, seed=seed, arg=arg, counting=counting,
                         base=FACTORY_BASES['make_r16_vp_to_fh_seat'])


def make_r16_vplace_fh_seat(*, client, color, seed, arg, counting: bool = True):
    """As ``make_r16_vp_to_fh_seat`` on the R16-VP base (``make_r16_vplace_seat``): the declared fallback base."""
    return make_r15_seat(client=client, color=color, seed=seed, arg=arg, counting=counting,
                         base=FACTORY_BASES['make_r16_vplace_fh_seat'])
