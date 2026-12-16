"""Reserved eight-board stock vs native VP+TO qualification, four rotations per board."""
from collections import Counter
from contextlib import nullcontext
from contextvars import ContextVar
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import torch

from catan_ai import engine
from scripts import vpto_perf_native_lazy as lazy, vpto_perf_bench as bench, vpto_perf_stack as stack
from scripts.openhex_build import verify
from scripts.vpto_perf_identity import check_seats, screen_slot
from scripts.vpto_perf_rotation import RotationCache, ReuseSetup
from scripts.vpto_perf_summary import interval

_calls = ContextVar('calls')


class Scored:
    def scores(self, view, moves, root):
        result = super().scores(view, moves, root)
        _calls.get()[self.offline_role] += 1
        return result


@lru_cache(maxsize=4)
def compose(cls):
    return type('NativeRotation', (Scored, ReuseSetup, cls), {})


def planner(role, seed):
    bot = lazy.planner(role, seed)
    bot.__class__ = compose(type(bot))
    return bot


def seat(role, *, client, color, seed, arg):
    _calls.get()  # Fail at seat construction if launched outside the paired harness.
    if arg != stack.STEM:
        raise ValueError('wrong checkpoint')

    def factory(derived_seed):
        return planner(role, derived_seed)

    factory(0)
    return stack.policy_seat(stack.R14_POLICY, client=client, color=color, seed=seed, counting=True, factory=factory)


def vp(**kwargs):
    return seat('vp', **kwargs)


def vpto(**kwargs):
    return seat('vpto', **kwargs)


def spec(role, fast):
    if not fast:
        return stack.spec(role, False)
    return f'plugin:scripts.vpto_perf_native_screen:{role}:{stack.STEM}'


def reference(directory):
    raw = (directory / 'run/pairs.jsonl').read_bytes()
    seals = [line.split()[0] for line in (directory / 'SHA256SUMS').read_text().splitlines()
             if line.split()[1] == 'run/pairs.jsonl']
    meta, *games, end = map(json.loads, raw.splitlines())
    pinned = '16693bb278d8046629238f25aaa2e85d7380b943ae44486709bb5d6c852a3975'
    if (seals != [pinned] or hashlib.sha256(raw).hexdigest() != pinned or len(games) != 32 or end != {'matched': 32}
            or meta['head'] != '19fb17d6fca14891a4b1bd33991ea9f05a7e8599'):
        raise ValueError('unexpected reference')
    return meta, games


def check(row, index, baseline, bindings, *, reuse_actions=False):
    seed, rotation, first = screen_slot(index)
    if set(row) != {'base', 'fast', 'order'} or row['order'] != (['fast', 'base'] if first else ['base', 'fast']):
        raise ValueError('arm order')
    for tag in row['order']:
        item = row[tag]
        g = item['game']
        if (g['seed'], g['rotation']) != (seed, rotation) or not g['healthy'] or any(g['rejected'] + g['bridge_errors']):
            raise ValueError('invalid game')
        if any(item[k] != baseline[t][k] for k in ('game', 'replay') for t in ('base', 'fast')):
            raise ValueError('reference divergence')
        reports, = item['observed']
        if Counter(r['role'] for r in reports) != Counter(vp=3, vpto=1):
            raise ValueError('missing seats')
        for r in reports:
            if (r != bindings[tag][r['role']] or any(r[k + '_dtype'] != 'float32' or r[k + '_kernel'] != 'accelerate'
                                                    for k in ('setup', 'tiles'))):
                raise ValueError('seat identity')
        check_seats(item, tag == 'fast', bindings, reuse=tag == 'fast')
        if tag == 'fast':
            if reuse_actions and item.get('setup_hits') != (16 if rotation else 0):
                raise ValueError('incomplete setup action reuse')
            hits, rows = item['reuse']
            if (not 0 <= hits <= rows or not rows or (rotation == 0 and hits)
                    or set(item['calls']) != {'vp', 'vpto'} or min(item['calls'].values()) <= 0):
                raise ValueError('missing native calls or wrong cache scope')


def preflight(prior):
    from catan_ai import _tiles_accel
    from tools.openhex import fast_encode, u158_accel
    ref, games = reference(prior)
    if (subprocess.check_output(['git', 'status', '--porcelain']) or os.environ.get('CATAN_TILES_ACCEL') != '1'
            or os.environ.get('PYTHONHASHSEED') != '0' or engine.BACKEND != 'cython'
            or torch.get_num_threads() != 1 or any(os.getenv(k) != '1' for k in ref['threads'])):
        raise ValueError('producer or resources')
    source = json.loads(Path('experiments/vp-to-stack.json').read_text())
    matchup = next(m for m in source['matchups'] if m['name'] == 'prod-arm')
    if matchup['candidate'] != spec('vpto', False) or matchup['opponents'] != [spec('vp', False)] * 3:
        raise ValueError('unexpected matchup')
    bindings = dict(base=ref['bindings']['base'], fast={r: stack.observed_identity(planner(r, 0)) for r in ('vp', 'vpto')})
    for role, bot in bindings['fast'].items():
        stock = bindings['base'][role]
        if bot['joint'] != stock['joint'] or any(bot[n][0] != stock[n][0] for n in ('value', 'setup')):
            raise ValueError('checkpoint mismatch')
    meta = dict(head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(), reference=ref['head'],
                workers=1, threads=ref['threads'], backend=engine.BACKEND, bindings=bindings,
                torch=str(torch.__version__), openhex=verify()['commit'], u158=u158_accel.verify_build(),
                native_setup=fast_encode.load_library()[1],
                binary=hashlib.sha256(Path(_tiles_accel.__file__).read_bytes()).hexdigest())
    if any(meta[k] != ref[k] for k in ('openhex', 'torch', 'native_setup')):
        raise ValueError('engine drift')
    if not meta['u158']['accelerate']:
        raise ValueError('native acceleration missing')
    return meta, games, source


def run(out, prior, *, cache_roads=False, reuse_actions=False):
    from scripts.vpto_perf_setup_decision import Decisions
    from scripts.vpto_perf_road import cached_game
    from tools.openhex import fast_encode, u158_accel
    meta, games, source = preflight(prior)
    bindings = meta['bindings']
    if cache_roads:
        meta["candidate_road_cache"] = "per-game-v1"
    if reuse_actions:
        meta["candidate_setup"] = "ordered-observer-v1"
    out.mkdir()
    results = []
    with (out / 'pairs.jsonl').open('x') as log:
        print(json.dumps(meta), file=log, flush=True)
        for i, baseline in enumerate(games):
            seed, rotation, first = screen_slot(i)
            row = {}
            for fast in (first, not first):
                cfg = dict(smoke={'seed': seed}, seats={'ours': spec('vpto', fast)},
                           seat_options={'vp': spec('vp', fast)}, max_actions=source['max_actions'])
                calls = Counter()
                token = _calls.set(calls)
                start, cpu = time.perf_counter(), time.process_time()
                try:
                    if fast and rotation == 0:
                        cache = RotationCache(seed)
                        if reuse_actions:
                            decisions = Decisions()
                    if fast:
                        before = cache.hits, cache.rows
                    scope = decisions.active(rotation) if fast and reuse_actions else nullcontext()
                    with (cache.active(seed) if fast else nullcontext()), scope, stack.observe_game() as reports:
                        if fast and cache_roads:
                            item, counts = cached_game(bench.screen, cfg, rotation, False)
                            item['road_cache'] = counts
                        else:
                            item = bench.screen(cfg, rotation, False)
                    if fast:
                        item['reuse'] = [cache.hits - before[0], cache.rows - before[1]]
                        if reuse_actions:
                            item["setup_hits"] = decisions.index if rotation else 0
                        if rotation == 3:
                            del cache
                    item.update(cpu=time.process_time() - cpu, wall=time.perf_counter() - start,
                                observed=[reports], calls=calls)
                    row['fast' if fast else 'base'] = item
                finally:
                    _calls.reset(token)
            row['order'] = list(row)
            print(json.dumps(row), file=log, flush=True)
            check(row, i, baseline, bindings, reuse_actions=reuse_actions)
            results.append(row)
        if u158_accel.verify_build() != meta['u158'] or fast_encode.verify_build() != meta['native_setup']:
            raise ValueError('binary changed')
        print(json.dumps(dict(matched=len(results))), file=log)
    print(json.dumps(summarize(results)))


def summarize(results):
    if len(results) != 32:
        raise ValueError('incomplete screen')
    wall = {tag: sum(r[tag]['wall'] for r in results) for tag in ('base', 'fast')}
    return dict(wall=wall, games_s={tag: 32 / elapsed for tag, elapsed in wall.items()},
                actions=sum(r['base']['game']['actions'] for r in results),
                reuse=[sum(r['fast']['reuse'][j] for r in results) for j in (0, 1)],
                native_calls={role: sum(r['fast']['calls'][role] for r in results) for role in ('vp', 'vpto')},
                speedup=wall['base'] / wall['fast'], paired_interval=interval(results, False))


if __name__ == '__main__':
    # The arena imports its plugin by module name. Use that same ContextVar instance under -m.
    from scripts import vpto_perf_native_screen
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('prior', type=Path)
    parser.add_argument('--cache-roads', action='store_true', help='isolate a road cache per candidate game')
    parser.add_argument('--reuse-setup-actions', action='store_true', help='require exact ordered setup replay')
    args = parser.parse_args()
    vpto_perf_native_screen.run(args.out, args.prior, cache_roads=args.cache_roads,
                                  reuse_actions=args.reuse_setup_actions)
