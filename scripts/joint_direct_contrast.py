"""Separate direct-policy diagnostic after the frozen hybrid comparison."""
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys

from scripts import joint_hybrid158 as h
from tools.openhex.arena import admit, pair, percentile, source_revision, verdict, verify_inventory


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


def run(primary, folder):
    cfg = h.config()
    rev = source_revision()
    if rev['dirty'] or h.new.BACKEND != 'cython':
        raise ValueError('requires clean Cython')
    admission = json.loads(json.dumps(admit(cfg)))
    raw = (primary/'verified.json').read_bytes()
    seal = json.loads(raw)
    receipts, latency, pins = {}, {}, {}
    for arm in cfg['matchups']:
        name = arm['name']
        path = (folder if name == 'direct' else primary)/(name+'.json')
        data = path.read_bytes()
        pins[name] = hashlib.sha256(data).hexdigest()
        receipt = receipts[name] = json.loads(data)
        if ((name != 'direct' and seal['receipts'][name] != pins[name])
                or receipt['admission'] != admission or receipt['matchup'] != arm
                or receipt['config'] != cfg or receipt['config_sha256'] != h.field.sha256(h.SPEC)
                or receipt['source'] != rev or receipt['engine_backend'] != 'cython'):
            raise ValueError('changed inputs')
        latency[name] = h.greedy.check_external(receipt, cfg, admission)
        for row in verify_inventory(receipt, name):
            h.new.validate(row, 'greedy')
    direct = receipts.pop('direct')
    primary_result = verdict(cfg, receipts)
    if seal['gates'] != primary_result['gates'] or seal['reported'] != primary_result['reported']:
        raise ValueError('changed primary comparison')
    comparisons = {name: pair(direct, receipts[name]) for name in ('hybrid', 'production')}
    times = []
    for row in direct['per_game']:
        values = [d['candidate_ms'] for d in row['diagnostics'][row['rotation']] if 'candidate_ms' in d]
        if not values or any(not math.isfinite(t) or t < 0 for t in values):
            raise ValueError('missing or invalid candidate timings')
        times.extend(values)
    contrast = contrasts(stats(direct['per_game']), stats(receipts['hybrid']['per_game']))
    p95 = percentile(times, .95)
    result = dict(diagnostic=True, primary_sha256=hashlib.sha256(raw).hexdigest(), receipts=pins,
                  pairs=comparisons, direct_minus_hybrid=contrast, external_latency_pass=latency,
                  direct_p95_ms=p95, direct_latency_pass=p95 <= cfg['gates'][0]['max_p95_ms'])
    if source_revision() != rev or (primary/'verified.json').read_bytes() != raw:
        raise ValueError('changed source or primary seal')
    h.field.publish(folder/'diagnostic.json', lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print(contrast, latency, p95)


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
