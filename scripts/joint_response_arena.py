"""Screen the exact #240 reply policy against three production seats, offline."""
import argparse
from collections import Counter
import copy
from functools import lru_cache
import io
import json
import math
from pathlib import Path

import numpy as np
import torch

from catan_ai.engine import BACKEND
from scripts.artifact_guard import publish, refuse_existing, sha256
from scripts.joint_counter_live import checked, load, make_seat
from scripts.joint_model import JointModel
from scripts.joint_response_play import CLASSES, ResponseHead, attach, load_head
from scripts.t13_policy_data import board_layout
from tools.openhex.arena import (admit, percentile, play_game, row_healthy, seat_assignment,
                                 source_revision, verdict)

SPEC = Path('experiments/joint-172-response-arena.json')
STEM = 'runs/response-172'
FIT = 'eb3ede1162e16451503b6eb645dbc39fb86315f661c65f8aa67ad5f5a875294b'
SMOKE = '47943a50f95d92b058d37d1f72c674dd15831505e87174b53ed5219cb3ded7d9'


def export():
    path,meta = Path(STEM+'.npz'),Path(STEM+'.meta.json')
    refuse_existing(path,meta)
    smoke = json.loads(checked(Path('runs/play1.json'),SMOKE))
    if smoke['fit']!=FIT or not smoke['passed']:
        raise ValueError('unverified integration')
    base,counter = load('runs/models')
    head = load_head(FIT)
    states = {'base':base,'counter':counter.policy,'response':head}
    arrays = {name+'/'+key:v.cpu().numpy() for name,m in states.items() for key,v in m.state_dict().items()}
    data = io.BytesIO()
    np.savez(data,**arrays)
    publish(path,lambda p:p.write_bytes(data.getvalue()))
    record = dict(fit=FIT,smoke=SMOKE,npz_sha256=sha256(path))
    publish(meta,lambda p:p.write_text(json.dumps(record,sort_keys=True)))
    print(dict(stem=STEM,npz_sha256=sha256(path),meta_sha256=sha256(meta)))


@lru_cache(maxsize=1)
def weights(stem):
    pin = json.loads(SPEC.read_bytes())['artifacts']['reply']
    if stem!=STEM or pin['stem']!=stem:
        raise ValueError('wrong response artifact')
    meta = json.loads(checked(Path(stem+'.meta.json'),pin['meta_sha256']))
    if meta!=dict(fit=FIT,smoke=SMOKE,npz_sha256=pin['npz_sha256']):
        raise ValueError('different fit')
    torch.set_num_threads(1)
    raw = checked(Path(stem+'.npz'),pin['npz_sha256'])
    base = JointModel(board_layout(),width=64)
    head = ResponseHead(264)
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        def restore(m,prefix):
            m.load_state_dict({k.split('/',1)[1]:torch.from_numpy(z[k]) for k in z.files if k.startswith(prefix+'/')})
        restore(base,'base')
        counter = copy.deepcopy(base)
        restore(counter.policy,'counter')
        restore(head,'response')
    return (base.eval(),counter.eval()),head.eval()


def driver(*,client,color,seed,arg):
    models,head = weights(arg)
    seat = attach(make_seat(client,color,seed,models),head)
    # The arena serializes this after play, including every submitted response.
    seat.bridge.diagnostics.append(dict(candidate_ms=seat.stats['think_ms']))
    return seat


def healthy(g):
    return (row_healthy(g) and not g['truncated'] and g['winner_position'] in range(4)
            and all(g[k]==[0]*4 for k in ('defaults','fallbacks','reply_fallbacks','bridge_errors','rejected')))


def replies(diag):
    actual = [d for d in diag if 'reply_kind' in d]
    decisions = [d['response'] for d in diag if 'response' in d]
    for a,d in zip(actual,decisions,strict=True):
        n,p = d['counts'],d['probabilities']
        if (len(n)!=3 or len(p)!=3 or n[0]!=1 or n[1] not in (0,1) or sum(n)!=a['menu_size']
                or not math.isclose(sum(p),1,abs_tol=1e-6)
                or any(not 0<=x<=1 or (not k and x) for k,x in zip(n,p,strict=True))
                or d['after']!=a['reply_kind'] or d['after']!=CLASSES[p.index(max(p))]
                or not n[CLASSES.index(d['before'])] or d['learned']!=bool(n[2])
                or (not d['learned'] and d['before']!=d['after'])):
            raise ValueError('invalid response diagnostic')
        yield d['before'],d['after'],a['reply_ms']


def parity():
    cfg = json.loads(SPEC.read_bytes())
    admit(cfg)
    m = cfg['matchups'][0]
    old = json.loads(checked(Path('runs/play1.json'),SMOKE))
    for i,g in enumerate(old['games']):
        new,_ = play_game(g['seed'],i,[m['candidate'],*m['opponents']],cfg['max_actions'])
        if (not healthy(new) or any(new[k]!=g[k] for k in ('action_trace_sha256','vp','winner_position'))
                or [d['response'] for d in new['diagnostics'][i] if 'response' in d]
                != [d['response'] for d in g['diagnostics'][i] if 'response' in d]):
            raise ValueError('export replay diverged')
        diag = new['diagnostics'][i]
        clock, = [d['candidate_ms'] for d in diag if 'candidate_ms' in d]
        if not clock or any(ms not in clock for _,_,ms in replies(diag)):
            raise ValueError('missing response timing')
        print(i,len(list(replies(diag))),flush=True)


def verify(folder):
    cfg = json.loads(SPEC.read_bytes())
    admission = json.loads(json.dumps(admit(cfg)))
    rev = source_revision()
    receipts,digests = {},{}
    times,latency = [],[]
    transitions = Counter()
    faults = 0
    for m in cfg['matchups']:
        name = m['name']
        path = folder/(name+'.json')
        digests[name] = sha256(path)
        r = receipts[name] = json.loads(checked(path,digests[name]))
        if (rev['dirty'] or BACKEND!='cython' or r['source']!=rev or r['engine_backend']!=BACKEND
                or r['config_sha256']!=sha256(SPEC) or r['config']!=cfg or r['admission']!=admission
                or r['matchup']!=m):
            raise ValueError('changed arena inputs')
        for g in r['per_game']:
            i = g['rotation']
            if g['seats']!=seat_assignment([m['candidate'],*m['opponents']],i):
                raise ValueError('wrong seats')
            faults += int(not healthy(g))
            if name=='hybrid':
                diag = g['diagnostics'][i]
                clock, = [d['candidate_ms'] for d in diag if 'candidate_ms' in d]
                if not clock:
                    raise ValueError('missing timings')
                times.extend(clock)
                for before,after,ms in replies(diag):
                    if ms not in clock:
                        raise ValueError('missing reply timing')
                    transitions[before+'->'+after]+=1
                    latency.append(ms)
    if not latency or any(not math.isfinite(x) or x<0 for x in times+latency):
        raise ValueError('invalid latency')
    result = verdict(cfg,receipts)
    result.update(receipts=digests,faults=faults,transitions=dict(transitions),
                  candidate_p95=percentile(times,.95),reply_p95=percentile(latency,.95))
    if faults or max(result['candidate_p95'],result['reply_p95'])>cfg['gates'][0]['max_p95_ms']:
        result['verdict']='FAIL'
    publish(folder/'verified.json',lambda p:p.write_text(json.dumps(result,allow_nan=False)))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['export','parity','verify'])
    args = parser.parse_args()
    if args.mode=='verify':
        verify(Path('runs/arena1'))
    else:
        (parity if args.mode=='parity' else export)()
