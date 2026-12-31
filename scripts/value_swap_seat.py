"""The value nets a seat may swap in, pinned by hash, and Release 14 rebuilt around one of them.

``make_planner`` builds Release 14 through its own constructor with a pinned local export as its value net, then stacks
the release's ``Layer``s. Exports are local (``checkpoints/*.npz`` is ignored); only hashes and metadata are committed.
``scripts/export_tiles_npz.py`` and ``scripts/tiles_v3.py export`` produce them.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from scripts import tiles_value_v3

if TYPE_CHECKING:
    import random

    from catan_ai.bots import Policy

ROOT = Path(__file__).resolve().parents[1]
Dtype = Literal['float64', 'float32']
Layer = Literal['answers', 'offers', 'placement']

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


# What a served seat stacks on Release 14 (Release 13 + development-card play), in order.
RELEASE_14: tuple[Layer, ...] = ()
RELEASE_16: tuple[Layer, ...] = ('answers',)
RELEASE_16_VP: tuple[Layer, ...] = ('answers', 'placement')
RELEASE_17: tuple[Layer, ...] = ('answers', 'offers')
RELEASE_18: tuple[Layer, ...] = ('answers', 'offers', 'placement')


def load_net_v3(stem: str):
    """The pinned encoder-v3 net of ``stem`` (NumPy, at the current ``use_tiles_dtype``)."""
    from catan_ai.tiles_value import current_tiles_dtype
    verify(stem)
    net = tiles_value_v3.load_tiles_value_net_v3(ROOT / stem, dtype=current_tiles_dtype())
    if net.meta.get('npz_sha256') != PINS_V3[stem][1]:
        raise ValueError(f'{stem}: loaded other weights')
    return net


def _build(stem: str, rng, layers: tuple[Layer, ...]):
    from catan_ai.devcard_planner import make
    from scripts import trade_answers_r15, value_heuristics_r16, value_placement
    attach = {'answers': trade_answers_r15.attach, 'offers': value_heuristics_r16.attach,
              'placement': value_placement.attach}
    v3 = stem in PINS_V3
    net = load_net_v3(stem) if v3 else load_net(stem)
    bot = make(rng, net=net)
    for layer in layers:
        attach[layer](bot)
    bot.ARM = verify(stem)   # admission_identity reports the swapped arm and its npz
    return tiles_value_v3.bind_planner(bot, net) if v3 else bot


def native_kernel_v3() -> dict | None:
    """{tiles_v3_binary, tiles_v3_binary_sha256} of the verified encoder-v3 Accelerate kernel when active, else None
    (``openhex_arena.bind_tiles`` seals it beside the v2 kernel for configs with a v3 seat)."""
    binary = tiles_value_v3.native_accel_binary_v3()
    if binary is None:
        return None
    return {'tiles_v3_binary': Path(binary).name, 'tiles_v3_binary_sha256': hashlib.sha256(Path(binary).read_bytes()).hexdigest()}


def make_planner(stem: str, rng: random.Random, dtype: Dtype | None = None,
                 layers: tuple[Layer, ...] = RELEASE_14) -> Policy:
    """Release 14 plus ``layers``, with the value net of ``stem``.

    ``dtype`` None follows the declared arena dtype: unset builds float64 as ``make_policy`` does; float32 builds and
    ``attest``s. An explicit ``dtype`` (qualification traces, the ladder) builds at it without attesting."""
    from catan_ai.arena_tiles import attest, bound_dtype
    from catan_ai.local_checkpoint import select_parameter_checkpoint
    from catan_ai.tiles_value import current_tiles_dtype, use_tiles_dtype
    select_parameter_checkpoint()   # as catan_ai.bots.make_policy
    bound = None if dtype else bound_dtype()
    with use_tiles_dtype(dtype or bound or current_tiles_dtype()):
        bot = _build(stem, rng, layers)
    return attest(bot) if bound else bot
