"""Use the #267 whole-bundle policy only on discard requests."""
import json
from pathlib import Path
import sys

from catan_ai.bots import make_policy
from scripts.joint_expand_arena import run
from scripts.joint_field import (JointPolicy, PRODUCTION, RoutedPolicy, SPEC as FIELD,
                                 candidate_game_id, load, reader, timed_driver)

SPEC = Path('experiments/joint-172-discard-arena.json')


def driver(client, color, seed, arg, enabled):
    cfg = json.loads(SPEC.read_bytes())
    ref = json.loads(FIELD.read_bytes())
    if any(cfg[k] != ref[k] for k in ('artifacts', 'fit', 'fit_revision')):
        raise ValueError('different checkpoint')
    game_id = candidate_game_id(seed, color)
    audit = dict(enabled=enabled, ranked=0)
    if enabled:
        history = reader(client, game_id, dice=True)
        model = load(arg)
    else:
        # The arena only hashes table.log when event capture is enabled.
        # Do not pass any of those events to the production policy.
        client.enable_events()

    class Bundle(JointPolicy):
        def rank(self, obs, moves, offer=None):
            if obs.phase != 'discard' or any(m['type'] != 'discard' for m in moves):
                raise ValueError('unexpected policy route')
            audit['ranked'] += 1
            return super().rank(obs, moves, offer)

    def factory(derived_seed):
        served = make_policy(PRODUCTION, derived_seed)
        if not enabled:
            return served
        return RoutedPolicy('discard', served, Bundle(model, read_history=history))

    seat = timed_driver(client, color, seed, game_id, factory)
    seat.bridge.diagnostics.append(dict(discard_audit=audit))
    return seat


def discard(**kwargs):
    return driver(**kwargs, enabled=True)


def production(**kwargs):
    return driver(**kwargs, enabled=False)


def count_bundles(diag, enabled):
    log, = [d['discard_audit'] for d in diag if 'discard_audit' in d]
    requests = sum(d['phase'] == 'discard' for d in diag if 'candidate_ms' in d)
    if (log['enabled'] is not enabled or type(log['ranked']) is not int
            or log['ranked'] != (requests if enabled else 0)):
        raise ValueError('expected one model call per candidate discard and none for control')
    return requests


if __name__ == '__main__':
    run({'smoke': True, 'verify': False}[sys.argv[1]], spec=SPEC, names=('discard', 'production'),
        field='discard', count_fn=count_bundles)
