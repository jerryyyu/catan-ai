"""Compare A2 on/off within each hybrid. Only the candidate answers differently."""
import json
from pathlib import Path
import random
import sys

from scripts import joint_full500 as full, joint_ultra327 as reference, joint_u158
from scripts import joint_field as field

STEMS = {'158': 'runs/u158', '500': 'runs/u500'}


def planner_class():
    from catan_ai.critic_trades import CriticTradePlanner
    from scripts.joint_rank import RankedPlanner

    class A2Hybrid(RankedPlanner, CriticTradePlanner):
        A2 = True

        def _answer(self, view, seat):
            answer = super()._answer(view, seat)
            if answer is None:
                raise ValueError('A2 had no legal reject')
            self.record({'a2_answer': answer['type'],
                         'could_accept': any(a['type'] == 'accept_trade' for a in view.actions)})
            return answer

    return A2Hybrid


def driver(*, client, color, seed, arg):
    from catan_ai.local_checkpoint import select_parameter_checkpoint

    if arg not in STEMS.values():
        raise ValueError('unknown hybrid')
    model = joint_u158.load(arg) if arg == STEMS['158'] else field.load(arg, full.SPEC)
    picker = json.loads(full.SPEC.read_bytes())['picker']
    game = field.candidate_game_id(seed, color)
    history = field.reader(client, game, dice=True)
    planner = planner_class()

    def factory(derived_seed):
        select_parameter_checkpoint()
        policy = planner(random.Random(derived_seed), model, picker, lambda: history()[1])
        policy.record = lambda event: seat.bridge.diagnostics.append(event)
        return policy

    seat = field.timed_driver(client, color, seed, game, factory)
    return seat


def checked(name):
    version, opponents = name.split('-')
    stem = STEMS[version]
    if opponents not in ('production', 'greedy'):
        raise ValueError('unknown field')
    spec = full.SPEC.with_name(f'joint-172-hybrid-a2-{name}.json')
    cfg = json.loads(spec.read_bytes())
    old = json.loads(full.checked(opponents).read_bytes())
    control = old['matchups'][1 if version == '158' else 0]
    expected = [dict(control, name='hybrid', candidate='plugin:scripts.joint_hybrid_a2:driver:'+stem),
                dict(control, name='incumbent')]
    if (cfg['matchups'] != expected or any(cfg.get(k) != old.get(k) for k in
            ('picker', 'artifacts', 'reference_fit', 'fit', 'analysis', 'qualification', 'max_poll_ms'))):
        raise ValueError('unmatched hybrid controls')
    return spec


def verify(spec, folder):
    receipt = json.loads((folder/'hybrid.json').read_bytes())
    events = [d for r in receipt['per_game'] for d in r['diagnostics'][r['rotation']] if 'a2_answer' in d]
    if not any(d['could_accept'] for d in events):
        raise ValueError('A2 did not see an actionable offer')
    print('A2 responses, eligible, accepted', len(events), sum(d['could_accept'] for d in events),
          sum(d['a2_answer'] == 'accept_trade' for d in events), flush=True)
    del receipt
    reference.verify(spec, folder)


if __name__ == '__main__':
    mode, name, path = sys.argv[1:]
    {'smoke': reference.smoke, 'verify': verify}[mode](checked(name), Path(path))
