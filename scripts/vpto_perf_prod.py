"""Offline latency probe for the default solo and ladder policies. No service writes.

Run through scripts/cython_run.py -- python -m scripts.vpto_perf_prod solo|ladder
in a fresh process per path. Use --board to isolate public geometry reuse on the ladder. Timings exclude HTTP and
network I/O. Use --combined to compare stock with native lazy scoring plus ladder geometry reuse.
With #415 and #498 integrated, use CATAN_TILES_ACCEL=1 and --f64 to isolate the float64 Tiles kernel.
Use whole seed pairs as replicates, never individual decisions.
"""
import argparse
from contextlib import nullcontext
from functools import lru_cache
import hashlib
import json
import os
import random
import subprocess
from time import perf_counter

import numpy as np


@lru_cache
def candidate(base):
    from scripts.vpto_perf_picker import LazyPicker, ServingPlanner
    if base is ServingPlanner:
        return LazyPicker
    if not issubclass(base, ServingPlanner):
        raise TypeError(base)
    return type('LazyServingSeat', (base, LazyPicker), {})


def seat(name, seed, variant):
    from catan_ai.bots import make_policy
    bot = make_policy(name, seed)
    return adapt(bot, name, variant)


def expected_tiles(variant):
    kernel = 'accelerate' if variant == 'f64' else 'numpy'
    return dict(tiles_dtype='float64', setup_dtype='float64', tiles_kernel=kernel, setup_kernel=kernel)


def matching_model(info, baseline, variant):
    # Keep the actual kernel in every receipt. Only this explicitly declared intervention may differ.
    return info == {**baseline, **expected_tiles(variant)} and all(
        baseline.get(k) == v for k, v in expected_tiles('native').items())


def adapt(bot, name, variant):
    from catan_ai.arena_tiles import identity
    info = identity(bot)
    if info != expected_tiles(variant) or not bot.enabled:
        raise ValueError(info)
    if variant not in ('stock', 'lazy', 'native', 'f64'):
        raise ValueError(variant)
    if variant != 'stock':
        bot.__class__ = candidate(type(bot))
    if variant in ('native', 'f64'):
        from scripts.vpto_perf_prod_native import attach
        attach(bot)
    return bot, actual_identity(bot, name, variant)


def actual_identity(bot, name, variant):
    from catan_ai.arena_tiles import identity
    from scripts.vpto_perf_picker import LazyPicker, ServingPlanner
    from catan_ai.devcard_planner import DevCardMixin
    from scripts.vpto_perf_prod_native import NativeScoring
    info = identity(bot)
    if variant == 'f64':
        for net in (bot.net, bot.setup_net):
            if not net._native_mod.HAS_ACCELERATE or net.dtype != np.float64:
                raise ValueError('expected float64 Accelerate on both networks')
    d12 = name == 'planner_hybrid_158k_d12'
    if (name not in ('planner_hybrid_158k', 'planner_hybrid_158k_d12')
            or not isinstance(bot, ServingPlanner) or isinstance(bot, DevCardMixin) != d12
            or (d12 and not (bot.D1 and bot.D2))
            or not bot.enabled or not bot.ranking or bot.model.training
            or isinstance(bot, LazyPicker) != (variant != 'stock')
            or isinstance(bot, NativeScoring) != (variant in ('native', 'f64'))
            or (variant in ('native', 'f64') and (bot.joint_native.digest != bot.joint_sha256
                                         or not bot.joint_native.has_accelerate))
            or next(bot.model.parameters()).device.type != 'cpu'
            or info != expected_tiles(variant)):
        raise ValueError('unexpected serving path')
    return dict(info, policy=name, joint=bot.joint_sha256,
                value=bot.net.meta['npz_sha256'], setup=bot.setup_net.meta['npz_sha256'])


def verify_seats(expected, active, name, variant):
    if len({id(bot) for bot in active}) != len(expected) or not expected:
        raise ValueError('missing or duplicate serving seat')
    for (bot, identity), current in zip(expected, active, strict=True):
        if (bot is not current or identity != expected[0][1]
                or actual_identity(current, name, variant) != identity):
            raise ValueError('serving seat changed')
    return expected[0][1]


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def counters(bots):
    seats = list(bots)
    counts = {}
    if any(hasattr(b, 'joint_native') for b in seats):
        counts['native_calls'] = [b.native_calls for b in seats]
        counts['binaries'] = [b.joint_native.receipt['binary_sha256'] for b in seats]
        if len({id(b.joint_native) for b in seats}) != len(seats):
            raise ValueError('shared native model')
    counts['seats'] = [dict(planner=type(b).__name__, model=type(b.model).__name__,
                            d1=getattr(b, 'D1', False), d2=getattr(b, 'D2', False)) for b in seats]
    return counts


def solo(seed, variant, samples):
    from catan_ai import api
    game = api.Game.new(['You', 'Ada', 'Mina', 'Lin'], seed)
    expected = [seat(api.SERVED_POLICY, seed * 31 + i, variant) for i in range(1, 4)]
    bots = {i: bot for i, (bot, _) in enumerate(expected, 1)}
    human = api.make_policy('tactical', seed * 31)
    actions = []

    class Trace(list):
        def append(self, row):
            if 'fallback' in row:
                raise ValueError(row)
            samples.append((self.phase, row['seconds'] * 1000))
            self.phase = game.phase
            actions.append((row['seat'], row['action']))

    session = api.Session(game, 0, bots, metadata={'opponent': api.SERVED_POLICY}, trace=Trace())
    while game.winner is None:
        if len(actions) > 5000:
            raise ValueError('truncated')
        if game.current == 0:
            action = human.choose(api.Observation.for_policy(game, 0, human), 0)
            game.apply(0, action)
            actions.append((0, action))
        session.trace.phase = game.phase
        api.advance_bots(session)
    if {i for i, _ in actions} != {0, 1, 2, 3}:
        raise ValueError('missing participant')
    info = verify_seats(expected, [session.bots[i] for i in range(1, 4)], api.SERVED_POLICY, variant)
    return info, digest([actions, game.winner]), counters(bots.values())


def ladder(seed, variant, samples):
    from scripts import openhex_daemon as daemon
    from tools.openhex.client import LocalTable, SeatDriver
    from tools.openhex.decide_counted import CountedBridge, local_events
    policy, counted = daemon.LADDER_SEATS[daemon.LADDER_RELEASE]
    if not counted or daemon.seat_factory(daemon.LADDER_RELEASE) is not None:
        raise ValueError('requalify ladder release')

    class Bridge(CountedBridge):
        def decide(self, *args, **kw):
            start = perf_counter()
            reply = super().decide(*args, **kw)
            samples.append((kw['decision'], (perf_counter() - start) * 1000))
            return reply

    table = LocalTable(seed)
    expected = []
    game_id = f'latency-{seed}'
    for i, color in enumerate(table.colors):
        client = table.client(color)
        bridge = Bridge(policy, seed=seed * 31 + i, events_for=local_events(client), strict=False)
        wrapped = bridge.policy_for(game_id)
        # Preload outside decide like a warm daemon. Keep the counting wrapper.
        expected.append(adapt(wrapped.inner, policy, variant))
        table.seats[color] = SeatDriver(client, bridge, game_id)
    result = table.play()
    diagnostics = []
    for driver in table.seats.values():
        b = driver.bridge
        if (b.counting_fallbacks or b.reply_fallbacks or not b.diagnostics
                or any(driver.stats.get(k) for k in ('errors', 'fallbacks', 'defaults', 'rejected'))):
            raise ValueError((driver.stats, b.counting_fallbacks))
        diagnostics.append(b.diagnostics)
    if not result['winner']:
        raise ValueError('truncated')
    bots = [table.seats[c].bridge.policies[game_id].inner for c in table.colors]
    info = verify_seats(expected, bots, policy, variant)
    return info, digest([table.log, result, diagnostics]), counters(bots)


def summarize(rows):
    phases = {}
    for row in rows:
        for phase, ms in row['samples']:
            phases.setdefault(phase, []).append(ms)
    return {key: dict(n=len(values), ms=np.percentile(values, [50, 95, 99]).tolist())
            for key, values in phases.items()}


def comparison(path, *, native=False, board=False, combined=False, f64=False):
    if path not in ('solo', 'ladder') or sum((native, board, combined, f64)) > 1:
        raise ValueError('invalid comparison')
    if board and path != 'ladder':
        raise ValueError('--board requires ladder')
    if f64:
        return ('native', 'f64'), path == 'ladder'
    if combined:
        return ('stock', 'native'), path == 'ladder'
    if board:
        return ('lazy', 'board'), True
    if native:
        return ('lazy', 'native'), False
    return ('stock', 'lazy'), False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', choices=['solo', 'ladder'])
    parser.add_argument('--pairs', type=int, choices=range(1, 9), default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--native', action='store_true', help='compare lazy vs lazy with #498 scores')
    mode.add_argument('--board', action='store_true', help='compare lazy vs lazy with public geometry reuse')
    mode.add_argument('--combined', action='store_true', help='stock vs native lazy plus ladder geometry reuse')
    mode.add_argument('--f64', action='store_true', help='compare combined vs combined with float64 Tiles Accelerate')
    args = parser.parse_args()
    try:
        variants, geometry = comparison(args.path, native=args.native, board=args.board, combined=args.combined,
                                        f64=args.f64)
    except ValueError as exc:
        parser.error(str(exc))
    if geometry:
        from scripts.vpto_perf_prod_board import local_board
    from scripts.vpto_perf_prod_stats import paired_stats
    from catan_ai import engine
    from scripts.openhex_build import verify
    import torch
    env = {k: os.getenv(k) for k in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')}
    if (engine.BACKEND != 'cython' or set(env.values()) != {'1'} or torch.get_num_threads() != 1
            or os.getenv('PYTHONHASHSEED') != '0' or os.getenv('CATAN_TILES_ACCEL', '') != ('1' if args.f64 else '')
            or os.getenv('CATAN_ARENA_TILES_DTYPE') or subprocess.check_output(['git', 'status', '--porcelain'])):
        raise RuntimeError((engine.BACKEND, env, torch.get_num_threads()))
    run = solo if args.path == 'solo' else ladder
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    print(json.dumps(dict(path=args.path, variants=variants, geometry=geometry, torch=torch.__version__,
          source=source, workers=1, threads=env, engine=engine.BACKEND,
          openhex=verify()['commit'] if run is ladder else None)), flush=True)
    from catan_ai import api
    from scripts import openhex_daemon as daemon
    import scripts.vpto_perf_picker  # noqa: F401 - warm both arms before timing
    name = api.SERVED_POLICY if run is solo else daemon.LADDER_SEATS[daemon.LADDER_RELEASE][0]
    start = perf_counter()
    bot, info = seat(name, 0, 'stock')
    loaded = perf_counter()
    game = api.Game.new(['You', 'Ada', 'Mina', 'Lin'], daemon.WARM_GAME_SEED)
    bot.choose(api.Observation.for_policy(game, game.current, bot), game.current)
    warm_identity = info
    print(json.dumps(dict(first_load_s=loaded-start, setup_s=perf_counter()-loaded, identity=info)), flush=True)
    if 'native' in variants:
        from tools.openhex import u158_accel
        # Build once outside measured pairs and separate native initialization from cold stock load.
        u158_accel.ensure_built()
        t = perf_counter()
        probe, pin = seat(name, 0, 'native')
        elapsed = perf_counter() - t
        build = u158_accel.verify_build()
        if pin != warm_identity or probe.joint_native.receipt != build:
            raise ValueError('native probe mismatch')
        print(json.dumps(dict(native_init_s=elapsed, build=build)), flush=True)
        del probe
    if args.f64:
        from catan_ai.tiles_value import native_accel_binary, use_tiles_accel_f64
        from pathlib import Path
        binary = Path(native_accel_binary())
        with use_tiles_accel_f64():
            t = perf_counter()
            probe, pin = seat(name, 0, 'f64')
            init = perf_counter() - t
            if not matching_model(pin, warm_identity, 'f64'):
                raise ValueError('changed model')
            print(json.dumps(dict(f64_init_s=init, identity=pin,
                                  tiles_sha256=hashlib.sha256(binary.read_bytes()).hexdigest())), flush=True)
            del probe
    rows = {v: [] for v in variants}
    ratios = []
    for i in range(args.pairs):
        seed = 21500000 + i
        for variant in (variants[::-1] if i % 2 else variants):
            samples = []
            with use_tiles_accel_f64(variant == 'f64') if args.f64 else nullcontext():
                start = perf_counter()
                if geometry and (args.f64 or variant == variants[1]):
                    with local_board() as cache:
                        info, replay, reuse = run(seed, 'lazy' if variant == 'board' else variant, samples)
                    if cache.misses != 1 or cache.hits != len(samples) - 1:
                        raise ValueError('board conversion did not cover the measured decisions')
                    reuse.update(board_hits=cache.hits, board_misses=cache.misses)
                else:
                    info, replay, reuse = run(seed, variant, samples)
            if variant in ('native', 'f64') and (min(reuse['native_calls']) < 1
                                        or set(reuse['binaries']) != {build['binary_sha256']}):
                raise ValueError('inactive or wrong native backend')
            if not matching_model(info, warm_identity, variant):
                raise ValueError('warm identity mismatch')
            row = dict(seed=seed, variant=variant, identity=info, replay=replay, samples=samples, reuse=reuse,
                       wall=perf_counter() - start)
            rows[variant].append(row)
            print(json.dumps(row), flush=True)
        a, b = (rows[v][-1] for v in variants)
        if a['replay'] != b['replay'] or (
                [p for p, _ in a['samples']] != [p for p, _ in b['samples']]):
            raise ValueError('parity failed')
        ratios.append(sum(t for _, t in a['samples']) / sum(t for _, t in b['samples']))
    rng = random.Random(0)
    ci = None if len(ratios) < 2 else np.percentile(
        [np.mean(rng.choices(ratios, k=len(ratios))) for _ in range(2000)], [2.5, 97.5]).tolist()
    overall = {}
    for v in variants:
        ms = [t for row in rows[v] for _, t in row['samples']]
        overall[v] = dict(decisions=len(ms), decisions_s=1000*len(ms)/sum(ms),
                          ms=np.percentile(ms, [50, 95, 99]).tolist(),
                          games_s=len(rows[v])/sum(row['wall'] for row in rows[v]))
    if 'native' in variants and u158_accel.verify_build() != build:
        raise ValueError('native binary changed')
    # The identity gate above checked every measured seat against warm_identity and its assigned kernel.
    paired = paired_stats(*([dict(r, identity=warm_identity) for r in rows[v]] for v in variants))
    print(json.dumps(dict(overall=overall, paired=paired, **{v: summarize(rows[v]) for v in variants},
                          decision_speedups=ratios, mean_ci95=ci)))


if __name__ == '__main__':
    main()
