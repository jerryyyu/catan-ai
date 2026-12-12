"""Produce separate candidate T13 targets. No writes to training archives."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
from zipfile import ZipFile

from catan_ai.engine import BACKEND
from scripts.artifact_guard import publish, refuse_existing, sha256
from scripts.joint_recover_cache import PLAN, RECIPE, cached, extract, sample
from scripts.t13_policy_data import records
from tools.openhex.arena import source_revision

PARENT = '66b6b889a69ac6f097ca09f1afbb6fd772c41060'
BULK = dict(schema='joint-t13-candidates-v1', role='train', status='candidate-only',
            parent=PARENT, shards=17, games_per_shard=4750,
            gate='All 80750 TRAIN games, no skipped games or exploration labels. '
                 'Require exact validation sample agreement. No automatic training use.')


def validation(path, pin):
    if sha256(path)!=pin:
        raise ValueError('changed validation')
    r = json.loads(path.read_bytes())
    seeds = [s for i in range(BULK['shards']) for s in sample(i)]
    if (r['revision']!=dict(head=PARENT,dirty=False) or r['backend']!='cython' or r['plan']!=PLAN
            or not r['passed'] or r['truncated_seeds'] or not r['speedup']>=10
            or r['producer_s']/r['cached_s']!=r['speedup']
            or not all(r['counts'][k]>0 for k in ('build_city','build_settlement','explore'))
            or [g['seed'] for g in r['games']]!=seeds or [row[0] for row in r['outcomes']]!=seeds):
        raise ValueError('requires validated cached extraction')
    return {g['seed']:g for g in r['games']}


def candidates(record, recovered):
    if record['seed']!=recovered['seed'] or record['seed']%20==19:
        raise ValueError('wrong training seed')
    targets = []
    counts = Counter()
    previous = -1
    for step,seat,explored,target in recovered['draws']:
        actor,action = record['actions'][step]
        if actor!=seat or step<=previous or step<16:
            raise ValueError('incorrect step or actor')
        previous = step
        kind = action['type']
        if explored or kind=='offer_trade':
            if target is not None:
                raise ValueError('unsafe target')
            counts['explore' if explored else 'offer_trade']+=1
            continue
        if type(target) is not int or target<0:
            raise ValueError('invalid index')
        # The eight setup afterstates all precede the first ordinary turn.
        targets.append([step+8,target])
        counts[kind]+=1
    return targets, counts


def shard(root, cache, index, cfg, refs):
    archive = cached(cache,index,cfg)
    rows = []
    counts = Counter()
    with ZipFile(archive) as z:
        for game in records(root,'train',index):
            seed = game['seed']
            if seed%20==19:
                continue
            recovered = extract(game,z.read(str(seed)))
            if seed in refs and refs[seed]!=recovered:
                raise ValueError('different validation predictions')
            labels, kinds = candidates(game,recovered)
            rows.append(dict(seed=seed,winner=game['winner'],turns=game['turns'],targets=labels))
            counts.update(kinds)
    start = 4500000+5000*index
    expected = [s for s in range(start,start+5000) if s%20!=19]
    if ([g['seed'] for g in rows]!=expected or len(rows)!=BULK['games_per_shard']
            or sum(len(g['targets']) for g in rows)!=sum(counts.values())-counts['explore']-counts['offer_trade']):
        raise ValueError('incomplete recovery')
    cached(cache,index,cfg)
    return rows,counts


def run(root,cache,check,pin,out):
    start = time.monotonic()
    rev = source_revision()
    def guard():
        if (rev['dirty'] or BACKEND!='cython' or source_revision()!=rev
                or sha256(RECIPE)!=PLAN['recipe'] or sha256(root/'DONE.json')!=PLAN['seal']):
            raise ValueError('requires pinned T13, recipe and clean Cython')
    guard()
    refs = validation(check,pin)
    cfg = json.loads(RECIPE.read_bytes())
    refuse_existing(out)
    out.mkdir()
    parts = []
    totals = Counter()
    for index in range(BULK['shards']):
        guard()
        rows,counts = shard(root,cache,index,cfg,refs)
        name = f't13-{index}'
        path = out/(name+'.json')
        publish(path, lambda p, rows=rows: p.write_text(json.dumps(rows,separators=(',',':'))))
        parts.append(dict(name=name,sha256=sha256(path),cache=cfg['seal_sha256'][name],
                          games=len(rows),labels=sum(len(g['targets']) for g in rows),counts=dict(counts)))
        print(index,len(rows),parts[-1]['labels'],round(time.monotonic()-start,2),flush=True)
        totals.update(counts)
    if any(sha256(out/(p['name']+'.json'))!=p['sha256'] for p in parts) or validation(check,pin)!=refs:
        raise ValueError('candidate files changed')
    guard()
    report = dict(plan=BULK,validation=pin,revision=rev,backend=BACKEND,recipe=PLAN['recipe'],
                  source=PLAN['seal'],parts=parts,counts=dict(totals),elapsed_s=time.monotonic()-start,
                  interval=None,truncated_seeds=[],games=sum(p['games'] for p in parts),
                  labels=sum(p['labels'] for p in parts))
    publish(out/'DONE.json',lambda p:p.write_text(json.dumps(report,allow_nan=False)))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for name in ('root','cache','check','pin','out'):
        parser.add_argument(name,type=str if name=='pin' else Path)
    run(**vars(parser.parse_args()))
