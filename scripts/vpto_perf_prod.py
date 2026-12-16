"""Offline latency probe for the default solo and ladder policies. No service writes.

Run through scripts/cython_run.py -- python -m scripts.vpto_perf_prod solo|ladder
in a fresh process per path. Only the picker changes. Timings exclude HTTP and
network I/O. Use whole seed pairs as replicates, never individual decisions.
"""
import argparse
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


def seat(name, seed, fast):
    from catan_ai.bots import make_policy
    bot = make_policy(name, seed)
    return adapt(bot, name, fast)


def adapt(bot, name, fast):
    from catan_ai.arena_tiles import identity
    info = identity(bot)
    if info != dict(tiles_dtype='float64', setup_dtype='float64',
                    tiles_kernel='numpy', setup_kernel='numpy') or not bot.enabled:
        raise ValueError(info)
    if fast:
        bot.__class__ = candidate(type(bot))
    return bot, dict(info, policy=name, joint=bot.joint_sha256,
                     value=bot.net.meta['npz_sha256'], setup=bot.setup_net.meta['npz_sha256'])


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def solo(seed, fast, samples):
    from catan_ai import api
    game = api.Game.new(['You', 'Ada', 'Mina', 'Lin'], seed)
    bots = {}
    for i in range(1, 4):
        bots[i], info = seat(api.SERVED_POLICY, seed * 31 + i, fast)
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
    return info, digest([actions, game.winner])


def ladder(seed, fast, samples):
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
    game_id = f'latency-{seed}'
    for i, color in enumerate(table.colors):
        client = table.client(color)
        bridge = Bridge(policy, seed=seed * 31 + i, events_for=local_events(client), strict=False)
        wrapped = bridge.policy_for(game_id)
        # Preload outside decide like a warm daemon. Keep the counting wrapper.
        _, info = adapt(wrapped.inner, policy, fast)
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
    return info, digest([table.log, result, diagnostics])


def summarize(rows):
    phases = {}
    for row in rows:
        for phase, ms in row['samples']:
            phases.setdefault(phase, []).append(ms)
    return {key: dict(n=len(values), ms=np.percentile(values, [50, 95, 99]).tolist())
            for key, values in phases.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', choices=['solo', 'ladder'])
    parser.add_argument('--pairs', type=int, choices=range(1, 9), default=2)
    args = parser.parse_args()
    from catan_ai import engine
    from scripts.openhex_build import verify
    import torch
    env = {k: os.getenv(k) for k in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS')}
    if engine.BACKEND != 'cython' or set(env.values()) != {'1'} or torch.get_num_threads() != 1:
        raise RuntimeError((engine.BACKEND, env, torch.get_num_threads()))
    run = solo if args.path == 'solo' else ladder
    print(json.dumps(dict(path=args.path, source=subprocess.check_output(['git', 'rev-parse', 'HEAD'],
          text=True).strip(), workers=1, threads=env, engine=engine.BACKEND,
          openhex=verify()['commit'] if run is ladder else None)), flush=True)
    from catan_ai import api
    from scripts import openhex_daemon as daemon
    from scripts.vpto_perf_picker import LazyPicker  # import before timing either arm
    name = api.SERVED_POLICY if run is solo else daemon.LADDER_SEATS[daemon.LADDER_RELEASE][0]
    start = perf_counter()
    bot, info = seat(name, 0, False)
    loaded = perf_counter()
    game = api.Game.new(['You', 'Ada', 'Mina', 'Lin'], daemon.WARM_GAME_SEED)
    bot.choose(api.Observation.for_policy(game, game.current, bot), game.current)
    print(json.dumps(dict(first_load_s=loaded-start, setup_s=perf_counter()-loaded, identity=info)), flush=True)
    rows = {False: [], True: []}
    ratios = []
    for i in range(args.pairs):
        seed = 21500000 + i
        for fast in (bool(i % 2), not bool(i % 2)):
            samples = []
            start = perf_counter()
            info, replay = run(seed, fast, samples)
            row = dict(seed=seed, lazy=fast, identity=info, replay=replay, samples=samples,
                       wall=perf_counter() - start)
            rows[fast].append(row)
            print(json.dumps(row), flush=True)
        a, b = rows[False][-1], rows[True][-1]
        if any(a[k] != b[k] for k in ('identity', 'replay')) or (
                [p for p, _ in a['samples']] != [p for p, _ in b['samples']]):
            raise ValueError('parity failed')
        ratios.append(sum(t for _, t in a['samples']) / sum(t for _, t in b['samples']))
    rng = random.Random(0)
    ci = None if len(ratios) < 2 else np.percentile(
        [np.mean(rng.choices(ratios, k=len(ratios))) for _ in range(2000)], [2.5, 97.5]).tolist()
    print(json.dumps(dict(stock=summarize(rows[False]), lazy=summarize(rows[True]),
                          decision_speedups=ratios, mean_ci95=ci)))


if __name__ == '__main__':
    main()
