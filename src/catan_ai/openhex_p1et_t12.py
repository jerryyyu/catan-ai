"""OpenHex arena candidates scored by a DEV value net chosen by their declaration's ``selected_arm``; never served.

``planner_pv2_tiles_p1et_t12dev`` (experiments/openhex-p1et-t12-dev.json) and ``planner_pv2_tiles_p1et_oh1dev``
(experiments/openhex-p1et-oh1a-dev.json) are ``planner_pv2_tiles_va_p1_oh_et`` (``openhex_tuned.OpenHexTunedP1Planner``
with E and T on, A off: P1 setup net, the declared E/T constants, the served economic checkpoint) whose actions-phase
value net is one DEV arm, loaded through ``dev_value_arms.load_dev_net``. ``planner_pv2_tiles_t9_oh1dev``
(experiments/openhex-t9-oh1a-dev.json) is ``planner_pv2_tiles_va_t9`` with its value net replaced the same way. Only
the net is replaced, exactly as ``dev_value_arms.DevValueArmPlanner`` replaces it on T9, so on the same weights each
is its base policy action for action.

The arm is not in the policy name; each name is bound to one declaration. The declaration carries ``selected_arm``
and ``arm_pins`` (each arm's npz and .pt digests; for T12 arms copied from the arm's bound self-screen pin, for OH1
arms bound from the export of the gated checkpoint). The arena admission (``tools.openhex.arena.bind_selected_arm``)
refuses a null or unknown ``selected_arm`` and exports the admitted arm as ``ARM_ENV`` for every spawned worker;
these planners refuse to start without it, on an arm outside ``dev_value_arms.KNOWN_ARMS``, on ``arm_pins`` that are
not exactly one arm family (T12 or OH1), on a T12 pin that disagrees with the arm's self-screen declaration once
that is bound, on an OH1 arm that ``value-oh1`` does not declare, and on any npz other than the pinned one.
"""
import hashlib
import json
import os
from pathlib import Path

from .dev_value_arms import DEV_ARMS, EXPERIMENTS, KNOWN_ARMS, OH1_ARMS, arm_source, check_pin, load_dev_net
from .openhex_tuned import OpenHexTunedP1Planner
from .value_arms_serving import ValueArmPlanner

POLICY = 'planner_pv2_tiles_p1et_t12dev'
DECLARATION = EXPERIMENTS / 'openhex-p1et-t12-dev.json'
OH1_P1ET_POLICY = 'planner_pv2_tiles_p1et_oh1dev'
OH1_P1ET_DECLARATION = EXPERIMENTS / 'openhex-p1et-oh1a-dev.json'
OH1_T9_POLICY = 'planner_pv2_tiles_t9_oh1dev'
OH1_T9_DECLARATION = EXPERIMENTS / 'openhex-t9-oh1a-dev.json'
ARM_ENV = 'CATAN_ARENA_SELECTED_ARM'   # tools/openhex/arena.SELECTED_ARM_ENV
ARM_FAMILIES = (DEV_ARMS, OH1_ARMS)


def selected_pin(arm, declaration=None, screen=None):
    """``arm``'s pin from the declaration's ``arm_pins`` (exactly ``arm``'s family), checked against its source."""
    if arm not in KNOWN_ARMS:
        raise ValueError(f'selected arm {arm!r} is not one of {KNOWN_ARMS}')
    path = Path(declaration) if declaration is not None else DECLARATION
    raw = path.read_bytes()
    config = json.loads(raw)
    pins = config.get('arm_pins') or {}
    family = next(f for f in ARM_FAMILIES if arm in f)
    if set(pins) != set(family):
        raise ValueError(f'{path.name}: arm_pins must name exactly {family}')
    pin = pins[arm]
    check_pin(arm, pin, f'{path.name} arm_pins.{arm}')
    spec, expected_screen = arm_source(arm)
    if pin.get('dev_screen') != expected_screen:
        raise ValueError(f'{path.name} arm_pins.{arm}: dev_screen {pin.get("dev_screen")!r} is not {expected_screen!r}')
    if arm in DEV_ARMS:
        screen = Path(screen) if screen is not None else EXPERIMENTS / f'{expected_screen}.json'
        bound = json.loads(screen.read_text()).get('artifact') or {}
        if bound.get('npz_sha256') is not None or bound.get('pt_sha256') is not None:
            if (bound.get('npz_sha256'), bound.get('pt_sha256')) != (pin['npz_sha256'], pin['pt_sha256']):
                raise ValueError(f'{path.name} arm_pins.{arm} disagrees with the pin bound in {screen.name}')
    elif arm not in (json.loads(spec.read_text()).get('arms') or {}):
        raise ValueError(f'{spec.name} does not declare the arm {arm!r}')
    return {'arm': arm, 'pt_sha256': pin['pt_sha256'], 'npz_sha256': pin['npz_sha256'],
            'declaration': expected_screen, 'pin_source': config.get('name'),
            'pin_source_sha256': hashlib.sha256(raw).hexdigest()}


class SelectedArmMixin:
    """Loads the admitted arm's pinned net from ``DECLARATION`` (fail closed) and seals it in the admission identity."""

    POLICY = DECLARATION = None
    LABEL = 'DEV'

    def _selected_net(self, arm, declaration, screen, stem):
        arm = os.environ.get(ARM_ENV) if arm is None else arm
        if not arm:
            raise ValueError(f'{self.POLICY}: no selected {self.LABEL} arm ({ARM_ENV} is unset; the arena admission '
                             'binds it from the declaration\'s selected_arm)')
        pin = selected_pin(arm, self.DECLARATION if declaration is None else declaration, screen)
        return load_dev_net(arm, pin=pin, stem=stem), pin

    def admission_identity(self):
        base = getattr(super(), 'admission_identity', None)
        ident = dict(base()) if callable(base) else {}
        ident.update(dev_arm=self.dev_pin['arm'], dev_npz_sha256=self.dev_pin['npz_sha256'],
                     dev_pt_sha256=self.dev_pin['pt_sha256'], dev_screen=self.dev_pin['declaration'])
        return ident


class P1ETT12DevPlanner(SelectedArmMixin, OpenHexTunedP1Planner):
    """P1+E+T with the actions-phase value net replaced by the admitted DEV arm of ``DECLARATION``."""

    E = T = True
    A = False
    POLICY, DECLARATION, LABEL = POLICY, DECLARATION, 'T12'

    def __init__(self, rng=None, *, arm=None, declaration=None, screen=None, stem=None):
        net, pin = self._selected_net(arm, declaration, screen, stem)   # fail closed before anything else loads
        super().__init__(rng)
        self.net = net
        self.dev_pin = pin


class P1ETOH1DevPlanner(P1ETT12DevPlanner):
    """Screen A of the OH1 arena DEV: P1+E+T on the admitted OH1 arm."""

    POLICY, DECLARATION, LABEL = OH1_P1ET_POLICY, OH1_P1ET_DECLARATION, 'OH1'


class T9OH1DevPlanner(SelectedArmMixin, ValueArmPlanner):
    """Screen B of the OH1 arena DEV: the T9 ladder policy (``planner_pv2_tiles_va_t9``) on the admitted OH1 arm."""

    POLICY, DECLARATION, LABEL = OH1_T9_POLICY, OH1_T9_DECLARATION, 'OH1'

    def __init__(self, rng=None, *, arm=None, declaration=None, screen=None, stem=None):
        from .unified_planner import AcceptanceOfferPlanner
        net, pin = self._selected_net(arm, declaration, screen, stem)   # fail closed before anything else loads
        AcceptanceOfferPlanner.__init__(self, rng)   # ValueArmPlanner.__init__ minus its release-net load
        self.net = net
        self.dev_pin = pin


CLASSES = {POLICY: P1ETT12DevPlanner, OH1_P1ET_POLICY: P1ETOH1DevPlanner, OH1_T9_POLICY: T9OH1DevPlanner}


def make(rng=None, *, policy=POLICY, **kwargs):
    return CLASSES[policy](rng, **kwargs)
