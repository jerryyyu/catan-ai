"""P1+E+T scored by the selected T12 DEV value net (experiments/openhex-p1et-t12-dev.json); never served.

``planner_pv2_tiles_p1et_t12dev`` is ``planner_pv2_tiles_va_p1_oh_et`` (``openhex_tuned.OpenHexTunedP1Planner`` with
E and T on, A off: P1 setup net, the declared E/T constants, the served economic checkpoint) whose actions-phase
value net is one T12 DEV arm, loaded through ``dev_value_arms.load_dev_net``. Only the net is replaced, exactly as
``dev_value_arms.DevValueArmPlanner`` replaces it on T9, so on the same weights it is P1+E+T action for action.

The arm is not in the policy name. The declaration predeclares a selection rule, ``selected_arm`` (null until the
launch commit) and ``arm_pins`` (each arm's npz and .pt digests, copied from its bound self-screen pin). The arena
admission (``tools.openhex.arena.bind_selected_arm``) refuses a null or unknown ``selected_arm`` and exports the
admitted arm as ``ARM_ENV`` for every spawned worker; this planner refuses to start without it, on an arm outside
``DEV_ARMS``, on a pin that disagrees with the arm's self-screen declaration once that is bound, and on any npz
other than the pinned one.
"""
import hashlib
import json
import os
from pathlib import Path

from .dev_value_arms import DEV_ARMS, EXPERIMENTS, check_pin, declaration_path, load_dev_net
from .openhex_tuned import OpenHexTunedP1Planner

POLICY = 'planner_pv2_tiles_p1et_t12dev'
DECLARATION = EXPERIMENTS / 'openhex-p1et-t12-dev.json'
ARM_ENV = 'CATAN_ARENA_SELECTED_ARM'   # tools/openhex/arena.SELECTED_ARM_ENV


def selected_pin(arm, declaration=None, screen=None):
    """``arm``'s pin from the declaration's ``arm_pins``, checked against the arm's self-screen pin when bound."""
    if arm not in DEV_ARMS:
        raise ValueError(f'selected arm {arm!r} is not one of {DEV_ARMS}')
    path = Path(declaration) if declaration is not None else DECLARATION
    raw = path.read_bytes()
    config = json.loads(raw)
    pins = config.get('arm_pins') or {}
    if set(pins) != set(DEV_ARMS):
        raise ValueError(f'{path.name}: arm_pins must name exactly {DEV_ARMS}')
    pin = pins[arm]
    check_pin(arm, pin, f'{path.name} arm_pins.{arm}')
    expected_screen = declaration_path(arm).stem
    if pin.get('dev_screen') != expected_screen:
        raise ValueError(f'{path.name} arm_pins.{arm}: dev_screen {pin.get("dev_screen")!r} is not {expected_screen!r}')
    screen = Path(screen) if screen is not None else declaration_path(arm)
    bound = json.loads(screen.read_text()).get('artifact') or {}
    if bound.get('npz_sha256') is not None or bound.get('pt_sha256') is not None:
        if (bound.get('npz_sha256'), bound.get('pt_sha256')) != (pin['npz_sha256'], pin['pt_sha256']):
            raise ValueError(f'{path.name} arm_pins.{arm} disagrees with the pin bound in {screen.name}')
    return {'arm': arm, 'pt_sha256': pin['pt_sha256'], 'npz_sha256': pin['npz_sha256'],
            'declaration': expected_screen, 'pin_source': config.get('name'),
            'pin_source_sha256': hashlib.sha256(raw).hexdigest()}


class P1ETT12DevPlanner(OpenHexTunedP1Planner):
    """P1+E+T with the actions-phase value net replaced by the admitted T12 DEV arm."""

    E = T = True
    A = False

    def __init__(self, rng=None, *, arm=None, declaration=None, screen=None, stem=None):
        arm = os.environ.get(ARM_ENV) if arm is None else arm
        if not arm:
            raise ValueError(f'{POLICY}: no selected T12 arm ({ARM_ENV} is unset; the arena admission binds it from '
                             'the declaration\'s selected_arm)')
        pin = selected_pin(arm, declaration, screen)
        net = load_dev_net(arm, pin=pin, stem=stem)   # fail closed before anything else loads
        super().__init__(rng)
        self.net = net
        self.dev_pin = pin

    def admission_identity(self):
        ident = super().admission_identity()
        ident.update(dev_arm=self.dev_pin['arm'], dev_npz_sha256=self.dev_pin['npz_sha256'],
                     dev_pt_sha256=self.dev_pin['pt_sha256'], dev_screen=self.dev_pin['declaration'])
        return ident


def make(rng=None, **kwargs):
    return P1ETT12DevPlanner(rng, **kwargs)
