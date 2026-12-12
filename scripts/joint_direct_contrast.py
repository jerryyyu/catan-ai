"""Separate direct-policy diagnostic after the frozen hybrid comparison."""
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys

from scripts import joint_hybrid158 as h
from tools.openhex.arena import percentile, source_revision


def stats(rows):
    def values(g):
        i = g['rotation']
        return dict(wins=int(g['candidate_won']), vp=g['vp'][i], **g['candidate_builds_and_trades'])
    return {(r['seed'], r['rotation']): values(r) for r in rows}


def contrasts(direct, hybrid):
    if direct.keys() != hybrid.keys():
        raise ValueError('unmatched seats')
    seeds = sorted({s for s, _ in direct})
    if len(seeds) < 2 or set(direct) != {(s, i) for s in seeds for i in range(4)}:
        raise ValueError('incomplete rotations')
    result = {}
    for key in ('wins', 'vp', 'settlements', 'completed_trades'):
        delta = [mean(direct[s, i][key]-hybrid[s, i][key] for i in range(4)) for s in seeds]
        gain = mean(delta)
        error = 1.96*stdev(delta)/math.sqrt(len(seeds))
        result[key] = dict(direct=mean(v[key] for v in direct.values()),
                           hybrid=mean(v[key] for v in hybrid.values()),
                           delta=gain, board_ci95=[gain-error, gain+error])
    return result


SPEC = h.SPEC.with_name('joint-172-direct-contrast.json')


def config():
    cfg = json.loads(SPEC.read_bytes())
    primary = h.config()
    hybrid = primary['matchups'][0]
    direct = dict(hybrid, name='direct', candidate='plugin:scripts.joint_u158:driver:runs/u158')
    if (primary['status'] != 'diagnostic-only' or cfg['status'] != 'ready'
            or cfg['matchups'] != [direct, hybrid]
            or cfg['gates'] != [dict(primary['gates'][0], candidate='direct', control='hybrid')]
            or any(cfg[k] != primary[k] for k in primary if k not in {
                'name', 'status', 'stage', 'rationale', 'seed_check', 'matchups', 'gates', 'reported'})):
        raise ValueError('changed field or checkpoint')
    return cfg


def run(folder):
    cfg = config()
    rev = source_revision()
    if rev['dirty'] or h.new.BACKEND != 'cython':
        raise ValueError('requires clean Cython')
    receipts = {}
    pins = {}
    for arm in cfg['matchups']:
        name = arm['name']
        data = (folder/(name+'.json')).read_bytes()
        pins[name] = hashlib.sha256(data).hexdigest()
        receipt = receipts[name] = json.loads(data)
        if receipt['matchup'] != arm or receipt['config'] != cfg:
            raise ValueError('changed inputs')
        for row in receipt['per_game']:
            h.new.validate(row, 'greedy')
    direct = receipts['direct']
    times = []
    for row in direct['per_game']:
        values = [d['candidate_ms'] for d in row['diagnostics'][row['rotation']] if 'candidate_ms' in d]
        if not values or any(not math.isfinite(t) or t < 0 for t in values):
            raise ValueError('missing or invalid candidate timings')
        times.extend(values)
    contrast = contrasts(stats(direct['per_game']), stats(receipts['hybrid']['per_game']))
    p95 = percentile(times, .95)
    h.field.verify_screen(folder, SPEC)
    raw = (folder/'verified.json').read_bytes()
    seal = json.loads(raw)
    latency_ok = p95 <= cfg['gates'][0]['max_p95_ms']
    result = dict(diagnostic=True, verified_sha256=hashlib.sha256(raw).hexdigest(), receipts=pins,
                  direct_minus_hybrid=contrast, direct_p95_ms=p95, direct_latency_pass=latency_ok,
                  passed=seal['verdict'] == 'PASS' and latency_ok)
    if source_revision() != rev or seal['receipts'] != pins:
        raise ValueError('changed source or receipts')
    h.field.publish(folder/'diagnostic.json', lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print(result)


if __name__ == '__main__':
    run(Path(sys.argv[1]))
