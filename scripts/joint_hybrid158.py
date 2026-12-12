"""#208 planner with #229 weights, paired to both production and #208."""
import json
from pathlib import Path
import sys

from scripts import joint_field as field, joint_greedy as greedy, joint_u158 as new
from tools.openhex.arena import admit, percentile, play_game, source_revision, verdict

SPEC = field.ROOT / 'experiments/joint-172-hybrid158.json'


def checked(cfg, old, fit):
    candidate, control, original, direct = cfg['matchups']
    if (cfg['picker'] != old['picker'] or cfg['reference_fit'] != old['fit']
            or cfg['qualification'] != old['qualification'] or cfg['gates'] != old['gates']
            or cfg['artifacts'] != dict(joint=fit['artifacts']['joint'], original=old['artifacts']['joint'])
            or any(cfg[k] != fit[k] for k in ('fit', 'fit_revision'))
            or candidate != dict(old['matchups'][0], candidate='plugin:scripts.joint_hybrid158:driver:runs/u158')
            or control != old['matchups'][1] or original != dict(old['matchups'][0], name='original')
            or direct != dict(candidate, name='direct', candidate='plugin:scripts.joint_u158:driver:runs/u158')
            or cfg['smoke_seed'] != sum(cfg['seeds'])):
        raise ValueError('changed reference, checkpoint or field')
    return cfg


def config():
    return checked(*(json.loads(p.read_bytes()) for p in (SPEC, greedy.SPEC, new.spec('greedy'))))


def driver(*, client, color, seed, arg):
    return field.ranked_driver(client, color, seed, new.load(arg), config()['picker'])


def smoke(out):
    cfg = config()
    rev = source_revision()
    if rev['dirty'] or new.BACKEND != 'cython':
        raise ValueError('expected clean Cython')
    admission = admit(cfg)
    rows, times = [], []
    arm = cfg['matchups'][0]
    for i in range(4):
        row, _ = play_game(cfg['smoke_seed'], i, [arm['candidate'], *arm['opponents']], cfg['max_actions'])
        new.validate(row, 'greedy')
        values = [d['candidate_ms'] for d in row['diagnostics'][i] if 'candidate_ms' in d]
        if not values:
            raise ValueError('missing decision timings')
        times.extend(values)
        rows.append(row)
        print('healthy rotation', i, flush=True)
    p95 = percentile(times, .95)
    if p95 > cfg['gates'][0]['max_p95_ms'] or source_revision() != rev or cfg != config():
        raise ValueError('latency or revision changed')
    result = dict(config=cfg, source=rev, admission=admission, backend=new.BACKEND, per_game=rows,
                  truncated=0, elapsed_s=sum(r['seconds'] for r in rows), p95=p95)
    field.publish(out, lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print('Smoke passed', field.sha256(out), p95)


def verify(folder):
    cfg = config()
    receipts = {}
    for arm in cfg['matchups'][:3]:
        name = arm['name']
        receipt = receipts[name] = json.loads((folder/(name+'.json')).read_bytes())
        if receipt['matchup'] != arm:
            raise ValueError('wrong arm')
        for row in receipt['per_game']:
            new.validate(row, 'greedy')
    comparison = verdict(cfg, receipts)['reported']['checkpoint:hybrid']
    if 'error' in comparison:
        raise ValueError(comparison['error'])
    field.verify_screen(folder, SPEC, defer_direct=True)


if __name__ == '__main__':
    {'smoke': smoke, 'verify': verify}[sys.argv[1]](Path(sys.argv[2]))
