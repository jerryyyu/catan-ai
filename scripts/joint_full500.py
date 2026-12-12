"""Full-corpus screens on the frozen Release 13 comparison protocol."""
import json
from pathlib import Path
import sys
import time

from scripts import joint_field as field, joint_ultra327 as reference

SPEC = reference.SPEC.with_name('joint-172-full500-production.json')


def driver(*, client, color, seed, arg):
    cfg = json.loads(SPEC.read_bytes())
    return field.ranked_driver(client, color, seed, field.load(arg, SPEC), cfg['picker'])


def direct(*, client, color, seed, arg):
    from scripts.joint_events import reader
    from scripts.joint_beam import JointPolicy
    from tools.openhex.arena import _recording_bridge
    from tools.openhex.clone import _driver_class

    game_id = field.candidate_game_id(seed, color)
    history = reader(client, game_id, dice=True)
    model = field.load(arg, SPEC)
    policy = JointPolicy(model, width=1, depth=1, read_history=history)
    bridge = _recording_bridge()('joint-w1', seed=seed, factory=lambda _: policy)
    decide, settle = bridge.decide, policy.settle

    def timed(*args, **kwargs):
        start = time.monotonic()
        reply = decide(*args, **kwargs)
        bridge.diagnostics.append(dict(phase=reply['decision'], candidate_ms=1000*(time.monotonic()-start)))
        return reply

    def confirm(*args, **kwargs):
        start = time.monotonic()
        result = settle(*args, **kwargs)
        bridge.diagnostics.append(dict(phase='settle', candidate_ms=1000*(time.monotonic()-start)))
        return result

    policy.settle = confirm
    bridge.decide = timed
    return _driver_class()(client, bridge, game_id)


def checked(name):
    if name not in ('production', 'greedy', 'direct'):
        raise ValueError('unknown comparison')
    spec = SPEC.with_name(f'joint-172-full500-{name}.json')
    cfg = json.loads(spec.read_bytes())
    baseline = json.loads(SPEC.read_bytes())
    old = json.loads(reference.SPEC.read_bytes())
    if (any(cfg[k] != baseline[k] for k in ('fit', 'fit_revision', 'artifacts', 'picker'))
            or cfg['picker'] != old['picker']
            or cfg['artifacts']['incumbent'] != old['artifacts']['incumbent']):
        raise ValueError('changed full-corpus comparison')
    return spec


if __name__ == '__main__':
    mode, name, path = sys.argv[1:]
    {'smoke': reference.smoke, 'verify': reference.verify}[mode](checked(name), Path(path))
