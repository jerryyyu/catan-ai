"""T13-only candidate label sidecars. Never write to the original replay cache."""
import argparse
from collections import Counter
from functools import lru_cache
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from catan_ai.engine import BACKEND, Game
from catan_ai.unified_graph_features import legal_action_features
from scripts.artifact_guard import publish, refuse_existing, sha256
from scripts.joint_cache import T13_SHA
from scripts.joint_inputs import KINDS
from scripts.t13_policy_data import records
from tools.openhex.arena import source_revision

RECIPE = Path('experiments/joint-172-continue.json')
PLAN = dict(seed=172244, shards=17, per_shard=2, seal=T13_SHA,
            recipe='c41d2470de7c2be6025961cf84128940d2319496eba08eb4f2ed03050f7336e0',
            gate='All 34 new TRAIN games must match historical policy actions, RNG states, '
                 'exploration indicators and target indices. Require explored cases, cities, '
                 'settlements and at least 10x faster cached extraction on identical games. '
                 'Time includes cache reads and producer startup, excludes shared raw-record verification. '
                 'Remaining labels are candidates only, never silently used in training.')


@lru_cache(maxsize=1)
def layout():
    return Game.new(list('abcd'),0).board


def target_index(options, seat, action):
    if action['type']=='offer_trade':
        return None
    view = SimpleNamespace(board=layout(), seat=seat, actions=[action])
    feature = (*legal_action_features(view)[0],0,*([0]*10))
    hits = np.flatnonzero((options==feature).all(1))
    if len(hits)!=1:
        raise ValueError('missing or ambiguous legal action')
    return int(hits[0])


def extract(record, raw):
    seed = record['seed']
    if seed%20==19 or not 4500000<=seed<4500000+5000*PLAN['shards'] or record['winner'] is None:
        raise ValueError('requires eligible T13 TRAIN')
    with np.load(io.BytesIO(raw),allow_pickle=False) as data:
        labels, offsets, actions = data['labels'],data['offsets'],data['actions']
    # Each setup settlement has one extra placement value row, without a menu.
    steps = np.flatnonzero(labels[:,2]<0)
    if (len(steps)!=len(record['actions']) or len(labels)!=len(steps)+8
            or np.flatnonzero(labels[:,2]>=0).tolist()!=list(range(1,24,3))
            or len(offsets)!=len(labels)+1 or offsets[0] or offsets[-1]!=len(actions)
            or (np.diff(offsets)<0).any()):
        raise ValueError('cache alignment')
    kinds = actions[:,1]
    def has(name):
        return np.diff(np.r_[0,(kinds==KINDS.index(name)).cumsum()][offsets])>0
    trigger = has('end_turn') & (has('build_city') | has('build_settlement'))
    if (labels[trigger,0]!=-100).any() or (labels[trigger,2]>=0).any():
        raise ValueError('unexpected supervision')
    streams = [random.Random(seed*17+i+1) for i in range(4)]
    draws = []
    for step in np.flatnonzero(trigger[steps]).tolist():
        seat, action = record['actions'][step]
        row = int(steps[step])
        if seat not in range(4) or labels[row,1]!=(record['winner']-seat)%4:
            raise ValueError('wrong actor')
        explore = streams[seat].random()<.05
        if explore and action['type'] not in ('end_turn','offer_trade','play_development'):
            raise ValueError('impossible exploration')
        target = target_index(actions[offsets[row]:offsets[row+1]],seat,action)
        draws.append([step,seat,explore,None if explore else target])
    return dict(seed=seed,draws=draws)


def cached(root,index,cfg):
    name = f't13-{index}'
    folder = root/name
    if sha256(folder/'DONE.json')!=cfg['seal_sha256'][name]:
        raise ValueError('changed cache seal')
    meta = json.loads((folder/'DONE.json').read_bytes())
    path = folder/'games.zip'
    if (meta['input_sha256']!=T13_SHA or meta['index']!=index or meta['source']!='t13'
            or meta['split']!='train' or meta['revision']!=dict(head=cfg['shard_revisions'][name],dirty=False)
            or meta['truncated_seeds'] or sha256(path)!=meta['archive_sha256']):
        raise ValueError('invalid cache')
    return path


def references(producer,seal,games):
    env = dict(os.environ,PYTHONPATH='src:.',CATAN_ENGINE='cython',
               CATAN_PARAMETER_MODEL=str(producer.resolve()/'checkpoints/planner_parameter.cython.json'))
    payload = ''.join(json.dumps(r)+'\n' for r in [seal,*games])
    proc = subprocess.run([sys.executable,'-P',str(Path(__file__).resolve().with_name('joint_recover_worker.py'))],
                          cwd=producer,env=env,input=payload,text=True,stdout=subprocess.PIPE,check=True)
    binding,*refs = map(json.loads,proc.stdout.splitlines())
    return binding,refs


def sample(index):
    start = 4500000+index*5000
    return sorted(random.Random(PLAN['seed']+index).sample(
        [s for s in range(start,start+5000) if s%20!=19 and s>=4500016],PLAN['per_shard']))


def validate(games,fast,refs,speedup):
    if fast!=refs or [x['seed'] for x in fast]!=[s for i in range(PLAN['shards']) for s in sample(i)]:
        raise ValueError('recovery divergence')
    if [g['seed'] for g in games]!=[x['seed'] for x in fast]:
        raise ValueError('different games')
    counts = Counter('explore' if flag else g['actions'][step][1]['type']
                     for g,r in zip(games,fast,strict=True) for step,_,flag,_ in r['draws'])
    return dict(counts=dict(counts),passed=bool(speedup>=10 and all(
        counts[k] for k in ('explore','build_city','build_settlement'))))


def run(root,cache,producer,out):
    refuse_existing(out)
    start = time.monotonic()
    rev = source_revision()
    if BACKEND!='cython' or rev['dirty'] or sha256(root/'DONE.json')!=T13_SHA or sha256(RECIPE)!=PLAN['recipe']:
        raise ValueError('requires pinned T13 and clean Cython')
    seal = json.loads((root/'DONE.json').read_bytes())
    cfg = json.loads(RECIPE.read_bytes())
    games,fast = [],[]
    elapsed = 0.
    for index in range(PLAN['shards']):
        path = cached(cache,index,cfg)
        seeds = sample(index)
        chosen = []
        for g in records(root,'train',index):
            if g['seed'] in seeds:
                chosen.append(g)
            if g['seed']==seeds[-1]:
                break
        games.extend(chosen)
        began = time.monotonic()
        with ZipFile(path) as archive:
            fast.extend(extract(g,archive.read(str(g['seed']))) for g in chosen)
        elapsed += time.monotonic()-began
        print(index,len(fast),flush=True)
    began = time.monotonic()
    binding,refs = references(producer,seal,games)
    slow = time.monotonic()-began
    result = validate(games,fast,refs,slow/elapsed)
    for index in range(PLAN['shards']):
        cached(cache,index,cfg)
    if source_revision()!=rev or sha256(RECIPE)!=PLAN['recipe'] or sha256(root/'DONE.json')!=T13_SHA:
        raise ValueError('inputs changed')
    report = dict(plan=PLAN,revision=rev,binding=binding,backend=BACKEND,elapsed_s=time.monotonic()-start,
                  cached_s=elapsed,producer_s=slow,speedup=slow/elapsed,interval=None,truncated_seeds=[],
                  games=fast,outcomes=[[g['seed'],g['winner'],g['turns']] for g in games],**result)
    publish(out,lambda p:p.write_text(json.dumps(report,allow_nan=False)))
    print(result,slow/elapsed)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for name in ('root','cache','producer','out'):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
