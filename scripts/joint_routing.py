"""Opt-in local arena ablations. Preserve production trade settlement in hybrid seats."""

import json
from contextlib import ExitStack
from pathlib import Path

from catan_ai.bots import make_policy
from scripts.artifact_guard import sha256
from scripts.joint_beam import make
from tools.openhex.arena import _recording_bridge
from tools.openhex.client import SeatDriver

PRODUCTION = 'planner_pv2_tiles_va_p1_oh_et_t12s'
PHASES = {
    'road_robber': {'setup_road', 'robber', 'steal'},
    'road': {'setup_road'},
    'pre_roll': {'roll'},
    'discard': {'discard'},
    'plans': {'actions', 'free_roads'},
    'robber': {'robber', 'steal'},
    'placement': {'setup_settlement', 'setup_road'},
    'responses': {'trade_response'},
    'production_trades': {'setup_settlement', 'setup_road', 'roll', 'actions', 'free_roads',
                          'discard', 'robber', 'steal'},
}


class RoutedPolicy:
    def __init__(self, arm, production, learned):
        self.phases = PHASES[arm]
        self.production = production
        self.learned = learned

    def choose(self, obs, seat):
        if obs.phase not in self.phases:
            move = self.production.choose(obs, seat)
            if move.get('card') == 'knight' and 'robber' in self.phases:
                self.learned.pending_knight = self.learned.read_history()[0]
            return move
        if obs.phase == 'actions':
            # Evaluate the plans without model proposals. Preserve production's
            # end-turn offer loop and its preferred-recipient confirmation.
            move = self.learned.pick('actions', obs, seat, max_offers=0).action
            return self.production._end_of_turn_offer(obs, seat, move)
        return self.learned.choose(obs, seat)


def routed_driver(client, color, seed, arg):
    arm, checkpoint = arg.split(':', 1)
    if arm not in {*PHASES, 'production', 'raw', 'beam'}:
        raise ValueError('unknown integration arm')
    game_id = f'joint-{color}-{seed}'
    if arm == 'production':
        client.enable_events()
        return SeatDriver(client, _recording_bridge()(PRODUCTION, seed=seed), game_id)
    width = 1 if arm == 'raw' else 3
    driver = make(client, color, seed, f'{width}:{checkpoint}', history='corrected')
    if arm in ('raw', 'beam'):
        return driver
    learned = driver.bridge.policy_for(driver.game_id)

    def factory(derived_seed):
        return RoutedPolicy(arm, make_policy(PRODUCTION, derived_seed), learned)

    return SeatDriver(client, _recording_bridge()(arm, seed=seed, factory=factory), game_id)


def scale_identity(fit, root, declaration):
    """Only admit the specified producer, full ordered split and final passing epoch."""
    from scripts.joint_fit import inventory
    cfg = json.loads(Path('experiments/joint-172-scale.json').read_bytes())
    seal = fit / 'DONE.json'
    digest = sha256(seal)
    done = json.loads(seal.read_bytes())
    with ExitStack() as stack:
        _, inputs, roles = inventory(root, cfg, stack)
    if (done['revision'] != dict(head=declaration['fit_revision'], dirty=False)
            or done['config'] != cfg or done['inputs'] != inputs or done['roles'] != json.loads(json.dumps(roles))
            or not done['passed'] or done.get('arm') is not None or done['device'] != 'mps'
            or [r['epoch'] for r in done['epochs']] != list(range(1, cfg['epochs'] + 1))):
        raise ValueError('incompatible scale training receipt')
    for epoch in done['epochs']:
        if sha256(fit / f"epoch-{epoch['epoch']}.pt") != epoch['sha256']:
            raise ValueError('changed training checkpoint')
    final = done['epochs'][-1]
    if (set(final['metrics']) != {'greedy', 't13', 'milestone'} or sha256(seal) != digest
            or not all(m['n'] > 0 and m['relative_gain'] >= cfg['minimum_relative_nll_gain']
                       for m in final['metrics'].values())):
        raise ValueError('scale learning check failed')
    return dict(receipt=digest, checkpoint=final['sha256'], history='corrected')
