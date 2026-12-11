"""Arena-only P1+E+T value swap for the sealed CatanRL milestone."""
import json
import os
import random

from catan_ai.dev_value_arms import EXPERIMENTS, ROOT, load_dev_net
from catan_ai.openhex_p1et_t12 import ARM_ENV, SelectedArmMixin
from catan_ai.openhex_tuned import OpenHexTunedP1Planner

POLICY = 'planner_pv2_tiles_p1et_cr100kdev'
DECLARATION = EXPERIMENTS / 'openhex-p1et-cr100k-dev.json'


class CR100kDevPlanner(SelectedArmMixin, OpenHexTunedP1Planner):
    """Use production P1 and E+T, scoring actions with the diagnostic value net."""

    E = T = True
    A = False

    def __init__(self, rng=None):
        if os.environ.get(ARM_ENV) != 'cr100k':
            raise ValueError('the CatanRL diagnostic requires arena admission for cr100k')
        config = json.loads(DECLARATION.read_bytes())
        pin = config['arm_pins']['cr100k']
        artifact = config['artifacts']['cr100k']
        if pin['npz_sha256'] != artifact['npz_sha256']:
            raise ValueError('the CatanRL arm and artifact pins disagree')
        pin = {**pin, 'declaration': config['name']}
        net = load_dev_net('cr100k', pin=pin, stem=ROOT / artifact['stem'])
        super().__init__(rng)
        self.net = net
        self.dev_pin = pin


def make_policy(seed):
    from catan_ai.local_checkpoint import select_parameter_checkpoint

    select_parameter_checkpoint()
    return CR100kDevPlanner(random.Random(seed))
