"""Independent phase interventions with a shared, seed-matched production control."""
from collections import Counter
import json
import math
from pathlib import Path
import time

from catan_ai.engine import BACKEND
from scripts.artifact_guard import publish, refuse_existing, sha256
from scripts.joint_field import ROOT, SPEC, driver, healthy
from tools.openhex.arena import admit, percentile, play_game, source_revision, verdict

DECLARATION = ROOT / 'experiments/joint-172-isolate.json'


def road(**kwargs):
    return driver(**kwargs, arm='road')


def robber(**kwargs):
    return driver(**kwargs, arm='robber')


def diagnostics(arm, games):
    counts = Counter()
    times = []
    for game in games:
        seat = game['rotation']
        if seat != game['candidate_position'] or not healthy(game):
            raise ValueError('unhealthy or misplaced seat')
        rows = game['diagnostics'][seat]
        phases = Counter(d['learned_phase'] for d in rows if 'learned_phase' in d)
        if arm == 'road' and phases != {'setup_road': 2}:
            raise ValueError('expected two learned roads per game')
        counts.update(phases)
        values = [d['candidate_ms'] for d in rows if 'candidate_ms' in d]
        if not values or any(not math.isfinite(t) or t < 0 for t in values):
            raise ValueError('missing or invalid timings')
        times.extend(values)
    expected = {'road': {'setup_road'}, 'robber': {'robber', 'steal'}}
    if set(counts) != expected[arm]:
        raise ValueError('incomplete phase isolation')
    return dict(phases=dict(counts), p95_ms=percentile(times, .95))


def run(folder, smoke):
    cfg = json.loads(DECLARATION.read_bytes())
    base = json.loads(SPEC.read_bytes())
    revision = source_revision()
    if (revision['dirty'] or BACKEND != 'cython' or cfg['fit'] != base['fit']
            or cfg['artifacts'] != base['artifacts']):
        raise ValueError('wrong source or model')
    admission = json.loads(json.dumps(admit(cfg)))
    output = folder/('integration.json' if smoke else 'verified.json')
    refuse_existing(output)
    start = time.monotonic()
    receipts, hashes, stats = {}, {}, {}
    first, n = (14779999, 1) if smoke else cfg['seeds']
    for m in cfg['matchups']:
        name = m['name']
        if smoke:
            if name == 'production':
                continue
            games = [play_game(first, i, [m['candidate'], *m['opponents']], cfg['max_actions'])[0]
                     for i in range(4)]
            receipts[name] = games
        else:
            path = folder/f'{name}.json'
            hashes[name] = sha256(path)
            r = receipts[name] = json.loads(path.read_bytes())
            if (r['source'] != revision or r['config'] != cfg or r['config_sha256'] != sha256(DECLARATION)
                    or r['admission'] != admission or r['engine_backend'] != BACKEND
                    or r['matchup'] != m or sha256(path) != hashes[name]):
                raise ValueError('unverified receipt')
            games = r['per_game']
        if (len(games) != 4*n or not all(healthy(g) for g in games)
                or {(g['seed'], g['rotation']) for g in games} != {(s, i) for s in range(first, first+n)
                                                                   for i in range(4)}):
            raise ValueError('inconsistent game block')
        if name != 'production':
            stats[name] = diagnostics(name, games)
    if revision != source_revision():
        raise ValueError('source changed')
    result = dict(revision=revision, config=cfg, admission=admission, diagnostics=stats,
                  backend=BACKEND, elapsed_s=time.monotonic()-start, truncated=0)
    if smoke:
        result.update(seed=first, games=receipts, interval=None, purpose='integration only')
    else:
        gates = verdict(cfg, receipts)
        for key, diag in stats.items():
            if diag['p95_ms'] > 2000:
                gates['gates'][key]['pass'] = False
                gates['verdict'] = 'FAIL'
        result.update(receipts=hashes, **gates)
    publish(output, lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print(stats)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--smoke', action='store_true')
    run(**vars(parser.parse_args()))
