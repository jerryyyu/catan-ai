"""Matched #229 and Ultra327 hybrid comparisons on unseen boards."""
import json
import random
import sys
from pathlib import Path

from scripts import joint_field as field, joint_u158
from tools.openhex.arena import admit, play_game, source_revision

SPEC = field.ROOT / 'experiments/joint-172-ultra327-production.json'


def driver(*, client, color, seed, arg):
    cfg = json.loads(SPEC.read_bytes())
    return field.ranked_driver(client, color, seed, field.load(arg, SPEC), cfg['picker'])


def incumbent(*, client, color, seed, arg):
    """Arena participant seeds differ by slot. Keep the actual RNG seed for the bridge."""
    from catan_ai.local_checkpoint import select_parameter_checkpoint
    from scripts.joint_rank import RankedPlanner

    game_id = field.candidate_game_id(seed - seed % 4, color)
    history = field.reader(client, game_id, dice=True)
    model = joint_u158.load(arg)
    picker = json.loads(SPEC.read_bytes())['picker']

    def factory(derived_seed):
        select_parameter_checkpoint()
        return RankedPlanner(random.Random(derived_seed), model, picker, lambda: history()[1])

    return field.timed_driver(client, color, seed, game_id, factory)


def smoke(spec, out):
    rev = source_revision()
    cfg = json.loads(spec.read_bytes())
    if rev['dirty'] or joint_u158.BACKEND != 'cython':
        raise ValueError('clean Cython checkout required')
    admission = admit(cfg)
    rows = []
    for arm in cfg['matchups']:
        for rotation in range(4):
            row, _ = play_game(cfg['smoke_seed'], rotation, [arm['candidate'], *arm['opponents']], cfg['max_actions'])
            joint_u158.validate(row, cfg['gates'][0]['field'])
            rows.append(row)
            print(arm['name'], rotation, row['action_trace_sha256'], flush=True)
    if source_revision() != rev:
        raise ValueError('revision changed')
    result = dict(source=rev, config=cfg, admission=admission, per_game=rows)
    field.publish(out, lambda p: p.write_text(json.dumps(result, allow_nan=False)))


def verify(spec, folder):
    cfg = json.loads(spec.read_bytes())
    for arm in cfg['matchups']:
        receipt = json.loads((folder / (arm['name'] + '.json')).read_bytes())
        if receipt['config'] != cfg or receipt['matchup'] != arm:
            raise ValueError('changed matchup')
        for row in receipt['per_game']:
            joint_u158.validate(row, cfg['gates'][0]['field'])
    field.verify_screen(folder, spec)


if __name__ == '__main__':
    mode, name, path = sys.argv[1:]
    spec = SPEC.with_name(f'joint-172-ultra327-{name}.json')
    {'smoke': smoke, 'verify': verify}[mode](spec, Path(path))
