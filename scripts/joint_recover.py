"""Recover T13 build-window labels only on exact, producer-confirmed TRAIN replays."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

from catan_ai.engine import BACKEND, Game
from scripts.artifact_guard import publish, refuse_existing, sha256
from scripts.joint_cache import T13_SHA
from scripts.joint_native import actor_view
from scripts.t13_policy_data import records
from tools.openhex.arena import source_revision

PLAN = dict(start=4500000, games=16, shard=0, seal=T13_SHA, dev_modulus=20, dev_residue=19,
            producer='c9a273e89a7f725bdcae932899e976ab169b338d',
            gate='Require exact producer moves, outcomes, exploration indicators, RNG state and legal '
                 'indices in every game, at least one explored decision and one recovered city. '
                 'No extrapolation to unchecked games.')


def validate_seed(seed):
    if seed not in range(PLAN['start'],PLAN['start']+PLAN['games']) or seed%20==19:
        raise ValueError('outside pilot TRAIN')


def reconstruct(record):
    seed = record['seed']
    validate_seed(seed)
    game = Game.new(record['players'],seed)
    rng = [random.Random(seed*17+i+1) for i in range(4)]
    draws = []
    shift = 0
    recovered = []
    for step,(seat,action) in enumerate(record['actions']):
        if game.current!=seat or game.winner is not None:
            raise ValueError('unexpected actor')
        if game.phase=='actions':
            actions = actor_view(game,seat).actions
            kinds = {a['type'] for a in actions}
            if 'end_turn' in kinds and kinds.intersection(('build_city','build_settlement')):
                explored = rng[seat].random()<.05
                if explored and action['type'] not in ('offer_trade','end_turn','play_development'):
                    raise ValueError('impossible exploration action')
                target = None if explored or action['type']=='offer_trade' else actions.index(action)
                draws.append([step,seat,explored,target])
                if target is not None:
                    recovered.append(dict(row=step+shift,step=step,kind=action['type'],target=target))
        if game.phase=='setup_settlement':
            shift += 1  # native_rows inserts one placement afterstate
        game.apply(seat,action)
    if shift!=8 or game.winner is None or (game.winner,game.turn)!=(record['winner'],record['turns']):
        raise ValueError('wrong terminal state')
    return draws,recovered


def compare(record, reference):
    draws, labels = reconstruct(record)
    if reference!=dict(seed=record['seed'],draws=draws):
        raise ValueError('producer flags or action indices differ')
    return dict(seed=record['seed'],winner=record['winner'],turns=record['turns'],
                actions=len(record['actions']),draws=draws,recovered=labels)


def run(root, producer, out):
    refuse_existing(out)
    start = time.monotonic()
    rev = source_revision()
    if rev['dirty'] or BACKEND!='cython' or sha256(root/'DONE.json')!=PLAN['seal']:
        raise ValueError('requires clean Cython and original T13 data')
    seal = json.loads((root/'DONE.json').read_bytes())
    if seal['provenance']['source_revision']!=PLAN['producer']:
        raise ValueError('wrong producer')
    games = []
    for record in records(root,'train',PLAN['shard']):
        if len(games)==PLAN['games']:
            break
        validate_seed(record['seed'])
        games.append(record)
    if [g['seed'] for g in games]!=list(range(PLAN['start'],PLAN['start']+PLAN['games'])):
        raise ValueError('incomplete pilot')
    env = dict(os.environ,PYTHONPATH='src:.',CATAN_ENGINE='cython',
               CATAN_PARAMETER_MODEL=str(producer.resolve()/'checkpoints/planner_parameter.cython.json'))
    worker = Path(__file__).resolve().with_name('joint_recover_worker.py')
    payload = ''.join(json.dumps(r)+'\n' for r in [seal,*games])
    proc = subprocess.run([sys.executable,'-P',str(worker)],cwd=producer,env=env,
                          input=payload,text=True,stdout=subprocess.PIPE,check=True)
    binding,*refs = map(json.loads,proc.stdout.splitlines())
    rows = [compare(g,ref) for g,ref in zip(games,refs,strict=True)]
    explored = sum(d[2] for r in rows for d in r['draws'])
    cities = sum(x['kind']=='build_city' for r in rows for x in r['recovered'])
    if source_revision()!=rev or sha256(root/'DONE.json')!=PLAN['seal']:
        raise ValueError('changed source')
    receipt = dict(plan=PLAN,revision=rev,backend=BACKEND,binding=binding,reference=seal['bot_identity'],
                   games=rows,truncated_seeds=[],elapsed_s=time.monotonic()-start,interval=None,
                   explored=explored,cities=cities,passed=bool(explored and cities))
    publish(out,lambda p:p.write_text(json.dumps(receipt,allow_nan=False)))
    print(len(rows),explored,cities,receipt['passed'])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for name in ('root','producer','out'):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
