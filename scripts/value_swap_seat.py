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

The base constructors load two value nets this seat never scores with: T9 (``ValueArmPlanner.__init__``) and the
released T12s (``OpenHexTunedP1T12sPlanner.__init__``), both replaced by the swapped net. ``_build`` therefore runs the
base constructor under ``_legacy_nets_deferred``: in the constructing thread only (a ContextVar the loader wrapper
consults; other threads and later calls load as before), those two stems resolve to a ``DeferredNet`` that carries only the
committed ``.meta.json`` (so every pin check in the constructors, which reads ``meta``, runs unchanged) and raises on
any other use. Their ``.npz`` files need not exist. The swapped net is loaded first, and the finished planner is checked
to hold no deferred net. Constructor, RNG draws, P1 setup net and everything else are the base's own; no pinned file is
touched.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import functools
import hashlib
import json
from pathlib import Path
import random
import threading

ROOT = Path(__file__).resolve().parents[1]

# stem -> (value arm, npz sha256, meta sha256, source .pt sha256)
PINS = {
    # T15 arm t15c (experiments/value-t15c.json; Ultra runs/value-t15c-v1/t15c.pt). Export:
    # uv run --with numpy --with torch==2.15.0 python scripts/export_tiles_npz.py --pt t15c.pt
    #   --npz checkpoints/value-t15c.npz --meta checkpoints/value-t15c.meta.json --source-run 'runs/value-t15c-v1 (ultra)'
    'checkpoints/value-t15c': ('t15c', 'e4781540472d6ea5e830e7102cd00ebe7688455c78af0157fd9269680ebee5a9',
                               '745958bcd440dd44420fc6a1c473c6c46c57ec639027918ef41413d1e0a77a96',
                               'dce6ef54d6db923b0b4d42462347261780f0d99cad91f26e2eb754e3e84983aa'),
    # T17w (the warm-start variant, claude/t17w; Ultra runs/value-t17w-v1/t17w.pt; offline gate PASS t17w-gate.json
    # 97215fcbb3bb89dd...); the same pins as experiments/r16-models-dev.json (#467). Export, as t15c's:
    # --pt t17w.pt --npz/--meta checkpoints/value-t17w.* --source-run 'runs/value-t17w-v1 (ultra)'
    'checkpoints/value-t17w': ('t17w', '78b2384e271cf63ee5b73f6f50eeabaf56e2ad78233f68e5b62cc8d05163e752',
                               '27e08a25e8d14ee55369345c8476d083a0f102b81812d47b0e6ca5d95581972e',
                               'fe6641573efe46871bc3721e8af46b950f1832d4469c10eb0871d3fe2c738eb4'),
    # T18 (experiments/value-t18.json on claude/t18, #472 at 4663e5b: warm start from t15c on the t17 mix plus the
    # OpenHex replay rows; Ultra runs/value-t18-v1/t18.pt; offline gate PASS). Export, as t15c's:
    # --pt t18.pt --npz/--meta checkpoints/value-t18.* --source-run 'runs/value-t18-v1 (ultra)'
    'checkpoints/value-t18': ('t18', 'cbfca521c42e9fbabf22e700a27cfe6ffbdd5e09d59b33ee0985f964925e220c',
                              '674ba91bb5931239f553991a9bf2a5cd9657d9369e329f653c0e03094700766b',
                              'f6c1a07342fa196773154dba37a6d4c4fa7021684e5b7c9c14aef6ad102a0009'),
    # Identity control (tests only, never screened): the released T12s export Release 13 already serves.
    'checkpoints/value_tiles_va_t12s': ('t12s', 'ce4d40a8f3fced3ef6fee01082f67c4a50dfc12e1e3374818588cbcad26a7b3e',
                                        '5257ce389f8709a2a8957f952845ad368958536ed05c6eea68c61fe6cfaa111f',
                                        '570f2b3db7d51c02ab67ecb16c890b06bd8507a0e1f186b05d332f42d89bbb6e'),
}


# Encoder-v3 exports (experiments/value-t16v3.json; scripts/tiles_v3.py export). Same tuple as PINS. A v3 net reads
# v3 rows: the seat keeps the base planner and maps each scored batch of its v2 afterstate rows to v3 with the
# decision's public context (``tiles_value_v3.bind_planner``). Under a bound float32 arena dtype it runs on the native
# v3 kernel (scripts/_tiles_accel_v3.c) and attests exactly as a v2 seat (``arena_tiles.attest``). Filled when the
# export of experiments/value-t16v3.json exists (screen: experiments/v3-on-vpto-dev.json; the R16-base screen
# experiments/value-swap-t16v3-r16-dev.json is superseded, never run).
PINS_V3: dict[str, tuple[str, str, str, str]] = {
    # t16v3 (offline PASS #461; Ultra runs/value-t16v3-v1/t16v3.pt, gate t16v3-gate.json 284e56cc...). Export:
    # uv run --with numpy --with torch==2.15.0 python scripts/tiles_v3.py export --pt t16v3.pt
    #   --npz checkpoints/value-t16v3.npz --meta checkpoints/value-t16v3.meta.json --source-run 'runs/value-t16v3-v1 (ultra)'
    'checkpoints/value-t16v3': ('t16v3', 'eaee89ebbf4c752d225b81736cd5b0549e16aaef57bfa03895d2b4d0b65f27be',
                                'f702b8c4d0184396b6dc8226d50f354da46cd314cddb0d5d89633a0503bc8c2a',
                                'bf71cb92dcb3243de31910923611738c7bdd4c84df573eb16a5d89e32e98f827'),
    # c01v: learning-loop cycle 1 value net (offline gate PASS, Ultra runs/loop-c01-value-a2/loop_c01_value.pt,
    # DONE.json model_sha256 e9e49933..., gate-a1.json c9416435...). DEV screen only: experiments/c01v-gs-dev.json.
    # uv run --with numpy --with torch==2.15.0 python scripts/tiles_v3.py export --pt loop_c01_value.pt
    #   --npz checkpoints/value-c01v.npz --meta checkpoints/value-c01v.meta.json --source-run 'runs/loop-c01-value-a2 (ultra)'
    'checkpoints/value-c01v': ('loop_c01_value', '3b2aa7502c8bda245fc2d7638d4bdc8104a67c37e372ced169c6e3c215623cfe',
                               'ee1dd91a663e7785fd2f4ee056633690f4ca42df892c6c8d45e7ebdc45c1cd17',
                               'e9e499332feffa5fd9c39e601367c5ff65cf5eff4bd3f716cd4b2a13cc4d727d'),
    # vt3: value-target nets of #625 (experiments/valtargets/c01vm, c01vs, c01vms; init t16v3, cycle-1 data), trained and
    # exported by the Ultra value queue (~/catan-rank/runs/vt-<arm>/<arm>.pt, DONE.json model_sha256 = pt pin;
    # scripts/tiles_v3.py export -> runs/vt-nets/value-<arm>.{npz,meta.json}). DEV screen only: experiments/vt3-gs-dev.json.
    'checkpoints/value-c01vm': ('c01vm', '4d53cac20f6771eccc898867ff2ba6063ce3d7f3e0cbb646351f3e197e406fdd',
                                'f0891a7215a308d4e082e998e8b9cdea3d58b888692eeecaba378816bbcc01d6',
                                '4773d3c9387e452ba0d3c2a55deebcd07253343820cc676140a36d1ed005d3ab'),
    'checkpoints/value-c01vs': ('c01vs', 'a4dd4b55be234cb282725422438f24146ab0e68071c51cee2b5c4433197704a5',
                                'ceaa45fa986ea02c5471db8fd27267192b400828f95fefd3eed1a813f8973d04',
                                'a13f4195f4563090188c57aa6c03d358e2fb60ae5a1e19aec09dc669f78c9668'),
    'checkpoints/value-c01vms': ('c01vms', 'fa46f38f483c7817143fb13ae0e77cd37380cee9bd9a70f2acbd266a619e6517',
                                 '095abe8e45df3915d31d250f0819825abeb4f93f7921581016f22eee93dde2a3',
                                 'afb1517c7821025b55431dc5b1965258d3bd0aeffa35dc0bcdd77ca1b6c514c9'),
    # c02v: cycle-2 value retrain (experiments/valtargets/c02v.json, #639; init c01vm, cycle-1 + R20 data), trained and exported
    # by the Ultra queue vt-c02v (~/catan-rank/runs/vt-c02v/c02v.pt, DONE.json model_sha256 = pt pin; tiles_v3.py export ->
    # runs/vt-nets/value-c02v.{npz,meta.json}). Screen only: experiments/c02v-gs-confirm.json (Release 21's seat).
    'checkpoints/value-c02v': ('c02v', '22a49b7c466c6a291b266f43d23d0abbcbe26ab9789a10c4e6ff9f94c32dc888',
                               'fbcfd7aaa69fa93d0dba2a74177f9fac257ed75f709b2044162a4c166b9522e7',
                               'f03760be3999f766f66f74c556c95c38580f15423678d6204b55f39633aa4361'),
}


def verify(stem: str) -> str:
    """The value arm of ``stem`` after its npz and meta bytes match the pins; raises before anything loads."""
    pins = PINS_V3 if stem in PINS_V3 else PINS
    if stem not in pins:
        raise ValueError(f'unpinned value checkpoint {stem!r}')
    arm, npz_pin, meta_pin, pt_pin = pins[stem]
    raw = (ROOT / f'{stem}.npz').read_bytes()
    meta_raw = (ROOT / f'{stem}.meta.json').read_bytes()
    meta = json.loads(meta_raw)
    if (hashlib.sha256(raw).hexdigest() != npz_pin or hashlib.sha256(meta_raw).hexdigest() != meta_pin
            or meta.get('npz_sha256') != npz_pin or meta.get('pt_sha256') != pt_pin or meta.get('value_arm') != arm
            or (meta.get('encoder') == 'v3') != (stem in PINS_V3)):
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
BASES = (R13_BASE, R14_BASE, *TA_BASES, *VPLACE_BASES, *VH_BASES, *STACK_BASES)


def _base(base: str, rng):
    if base in VPLACE_BASES or base in STACK_BASES:
        from scripts.value_placement import attach as attach_vplace
        return attach_vplace(_base(VPLACE_BASES.get(base) or STACK_BASES[base], rng))
    if base == R13_BASE:
        from catan_ai.hybrid_serving import make_hybrid
        return make_hybrid(base, rng)
    if base == R14_BASE or base in TA_BASES or base in VH_BASES:
        from catan_ai.bots import DEVCARD
        from catan_ai.devcard_planner import make as make_devcard
        bot = make_devcard(DEVCARD[R14_BASE], rng)
        if base in TA_BASES or base in VH_BASES:
            from scripts.trade_answers_r15 import attach
            attach(bot, TA_BASES[R16_BASE if base in VH_BASES else base])
        if base in VH_BASES:
            from scripts.value_heuristics_r16 import attach as attach_vh
            attach_vh(bot, VH_BASES[base])
        return bot
    raise ValueError(f'unknown value-swap base {base!r}')


# The value nets the base constructors load and ``_build`` immediately replaces (module docstring).
LEGACY_STEMS = frozenset(str((ROOT / 'checkpoints' / f'value_tiles_va_{arm}').resolve()) for arm in ('t9', 't12s'))


class DeferredNet:
    """Stand-in for a replaced legacy net: its committed metadata only; any scoring use raises."""

    def __init__(self, stem):
        self.stem = str(stem)
        self.meta = json.loads(Path(f'{stem}.meta.json').read_text())

    def __getattr__(self, name):
        raise RuntimeError(f'{self.stem}: deferred legacy net used ({name}); the value-swap seat must replace it')


def _install_deferring_loader() -> ContextVar:
    """Wrap ``catan_ai.tiles_value.load_tiles_value_net`` once per process and return the wrapper's ContextVar.

    The ContextVar lives on the installed wrapper itself (the single canonical holder), so every copy of this module
    (``value_swap_seat`` imported top-level by tests, ``scripts.value_swap_seat`` by the daemon and arena) sets the same
    variable. Its value is None (load as the original) or ``(stems, factory)`` from the caller's own module. A ContextVar
    is not inherited by other threads (ThreadPoolExecutor workers start from an empty context), so other threads, and any
    retained reference to the wrapper called outside the context, get exactly the original loader's result."""
    from catan_ai import tiles_value
    with tiles_value.__dict__.setdefault('_value_swap_install_lock', threading.Lock()):
        current = tiles_value.load_tiles_value_net
        deferring = getattr(current, '_value_swap_deferring', None)
        if deferring is not None:
            return deferring
        deferring = ContextVar('value_swap_defer_legacy', default=None)

        @functools.wraps(current)
        def load(*args, **kw):
            active = deferring.get()
            if active is not None:
                stems, factory = active
                stem = Path(args[0] if args else kw.get('stem', tiles_value.TILES_V1)).resolve()
                if str(stem) in stems:
                    return factory(stem)
            return current(*args, **kw)

        load._value_swap_original = current
        load._value_swap_deferring = deferring
        tiles_value.load_tiles_value_net = load
        return deferring


@contextmanager
def _legacy_nets_deferred():
    """Within this context, in this thread only, LEGACY_STEMS load as this module's ``DeferredNet``; every other load
    is unchanged."""
    deferring = _install_deferring_loader()
    token = deferring.set((LEGACY_STEMS, DeferredNet))
    try:
        yield
    finally:
        deferring.reset(token)


def _v3():
    """``scripts/tiles_value_v3`` (beside this file, outside the source-bound package), however this module was imported."""
    import importlib
    import sys
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    return importlib.import_module('tiles_value_v3')


def load_net_v3(stem: str):
    """The pinned encoder-v3 net of ``stem`` (NumPy, at the current ``use_tiles_dtype``)."""
    from catan_ai.tiles_value import current_tiles_dtype
    load_tiles_value_net_v3 = _v3().load_tiles_value_net_v3
    verify(stem)
    net = load_tiles_value_net_v3(ROOT / stem, dtype=current_tiles_dtype())
    if net.meta.get('npz_sha256') != PINS_V3[stem][1]:
        raise ValueError(f'{stem}: loaded other weights')
    return net


def _build(stem: str, rng, dtype: str | None, base: str = R13_BASE):
    arm = verify(stem)   # fail closed before the release loads
    net = load_net_v3(stem) if stem in PINS_V3 else load_net(stem)
    with _legacy_nets_deferred():
        bot = _base(base, rng)
    if stem in PINS_V3:
        _v3().bind_planner(bot, net)
    else:
        bot.net = net
    bot.VALUE_ARM = arm   # admission_identity reports the swapped arm and its npz
    if any(isinstance(v, DeferredNet) for v in vars(bot).values()):
        raise ValueError('a deferred legacy net survived the value swap')
    return bot


def native_kernel_v3() -> dict | None:
    """{tiles_v3_binary, tiles_v3_binary_sha256} of the verified encoder-v3 Accelerate kernel when active, else None
    (``openhex_arena.bind_tiles`` seals it beside the v2 kernel for configs with a v3 seat)."""
    binary = _v3().native_accel_binary_v3()
    if binary is None:
        return None
    return {'tiles_v3_binary': Path(binary).name, 'tiles_v3_binary_sha256': hashlib.sha256(Path(binary).read_bytes()).hexdigest()}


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
        return attest(_build(stem, rng, bound, base))   # a v3 net attests on its own Accelerate kernel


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
                 'make_r16_vp_to_v3_seat': f'{R16_BASE}_vh_to_vplace'}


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


def make_r16_vp_to_v3_seat(*, client, color, seed, arg, counting: bool = True):
    """Arena plugin factory for the encoder-v3 swap on R16-VP + TO (experiments/v3-on-vpto-dev.json):
    ``make_r16_vp_to_seat`` on an encoder-v3 export (``PINS_V3``; a v2 stem is refused). ``_build`` binds the v3 net
    (``tiles_value_v3.bind_planner``), so every value-net use runs on it with the decision's public context: plan
    scoring, the trade-answer value arm (proposer rows under ``seat_rows(proposer)``), the TO offer batches
    (``value_heuristics_r16.probs``: each seat's rows under ``seat_rows(seat)``) and the vplace end-of-setup scores
    (our rows, setup root context projected to an end_turn row). The P1 placement net (``setup_net``) is not a value
    net and stays. Same counted bridge, seat seed, derived seeds and base as ``make_r16_vp_to_seat``."""
    if arg not in PINS_V3:
        raise ValueError(f'make_r16_vp_to_v3_seat serves an encoder-v3 export only, not {arg!r}')
    return make_r15_seat(client=client, color=color, seed=seed, arg=arg, counting=counting,
                         base=FACTORY_BASES['make_r16_vp_to_v3_seat'])
