"""Isolated cross-game encoder probe for the single-checkpoint A2 smoke matchup."""
from collections import Counter
from contextlib import nullcontext
from unittest.mock import patch
import json
import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
import sys
from time import perf_counter as clock

import numpy as np
import torch

from scripts import joint_hybrid_a2 as a2, joint_rank
from scripts.artifact_guard import publish
from scripts.joint_lazy import LazyPicker
from tools.openhex.arena import play_game, source_revision

ARMS = ('local', 'cpu', 'mps', 'mps-wait', 'typed')
LOCAL = ('local', 'typed')
KEYS = ('seed', 'rotation', 'action_trace_sha256', 'vp', 'winner_position', 'actions')


def model158():
    return a2.joint_u158.load(a2.STEMS['158'])


def worker(pipe, rotation):
    torch.set_num_threads(1)
    cfg = json.loads(a2.checked('158-production').read_bytes())
    match = cfg['matchups'][0]
    seats = [match['candidate'], *match['opponents']]
    if any(not seat.endswith(':runs/u158') for seat in seats):
        raise ValueError('mixed model')
    joint_rank.RankedPlanner = LazyPicker
    model = model158()
    encode = model.encode
    while True:
        mode = pipe.recv()
        if mode == 'stop':
            return
        times = []

        def timed(graph, history, mode=mode, times=times):
            start = clock()
            if mode in LOCAL:
                result = encode(graph, history)
            else:
                pipe.send(('encode', graph.numpy(), history.numpy()))
                result = torch.from_numpy(pipe.recv())
            times.append(clock()-start)
            return result

        model.encode = timed
        binding = nullcontext()
        if mode == 'typed':
            # Only in this disposable worker, using the existing pinned self-play copier.
            from tools.openhex.client import reference
            from tools.openhex.fast_state_copy import fast_engine_type
            binding = patch.object(reference(), 'OpenHexEngine', fast_engine_type())
        pipe.send(('ready',))
        if pipe.recv() != 'go':
            raise ValueError('bad start')
        start = clock()
        with binding:
            row, _ = play_game(cfg['smoke_seed'], rotation, seats, cfg['max_actions'])
        row['worker_s'] = clock()-start
        a2.joint_u158.validate(row, cfg['gates'][0]['field'])
        if not times or not row['healthy']:
            raise ValueError('no requests or unhealthy')
        pipe.send(('done', row, times))


@torch.inference_mode()
def serve(model, device, requests):
    graph, history = (torch.from_numpy(np.concatenate(group)).to(device)
                      for group in zip(*requests, strict=True))
    output = model.encode(graph, history).cpu().numpy()
    if len(output) != len(requests) or not np.isfinite(output).all():
        raise ValueError('invalid encoder output')
    return np.split(output, len(requests))


def trial(pipes, model, mode):
    for pipe in pipes:
        pipe.send(mode)
    for pipe in pipes:
        if not pipe.poll(90) or pipe.recv() != ('ready',):
            raise RuntimeError('worker initialization')
    pending = set(pipes)
    rows = {}
    times = []
    sizes = Counter()
    start = clock()
    for pipe in pipes:
        pipe.send('go')
    while pending:
        ready = wait(pending, timeout=90)
        if not ready:
            raise TimeoutError('worker response')
        if mode == 'mps-wait':
            deadline = clock() + 0.001
            while remaining := pending.difference(ready):
                extra = wait(remaining, timeout=max(0., deadline-clock()))
                if not extra:
                    break
                ready.extend(extra)
        requests = {}
        for pipe in ready:
            kind, a, b = pipe.recv()
            if kind == 'done':
                pending.remove(pipe)
                rows[pipes.index(pipe)] = a
                times.extend(b)
            elif kind == 'encode' and mode not in LOCAL:
                requests[pipe] = (a, b)
            else:
                raise ValueError('unexpected request')
        if requests:
            sizes[len(requests)] += 1
            for pipe, result in zip(requests, serve(model, mode.split('-')[0], requests.values()), strict=True):
                pipe.send(result)
    return dict(mode=mode, seconds=clock()-start, sizes=dict(sizes), requests=len(times),
                encoder_s=sum(times), p95_ms=float(np.percentile(times, 95))*1000, rows=rows)


def compare(base, actual):
    return [i for i in base if any(base[i][k] != actual[i][k] for k in KEYS)]


def run(out):
    rev = source_revision()
    if rev['dirty'] or a2.joint_u158.BACKEND != 'cython' or out.exists():
        raise ValueError('requires clean Cython and fresh output')
    torch.set_num_threads(1)
    ctx = mp.get_context('spawn')
    pipes, workers, results = [], [], []
    try:
        for rotation in range(4):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=worker, args=(child, rotation))
            proc.start()
            child.close()
            pipes.append(parent)
            workers.append(proc)
        model = model158()
        for i, mode in enumerate((*ARMS, *ARMS, *reversed(ARMS))):
            result = trial(pipes, model.to('cpu' if mode in LOCAL else mode.split('-')[0]), mode)
            if not i:
                base = result['rows']
            result['mismatch'] = compare(base, result['rows'])
            result['warmup'] = i < len(ARMS)
            results.append(result)
            print({k: v for k, v in result.items() if k != 'rows'}, flush=True)
        for pipe in pipes:
            pipe.send('stop')
        for proc in workers:
            proc.join(30)
            if proc.exitcode != 0:
                raise RuntimeError('worker exit')
    finally:
        for pipe in pipes:
            pipe.close()
        for proc in workers:
            if proc.is_alive():
                proc.terminate()
            proc.join()
    if rev != source_revision():
        raise ValueError('revision changed')
    data = dict(revision=rev, backend='cython', workers=4, threads=1, torch=torch.__version__, results=results)
    publish(out, lambda path: path.write_text(json.dumps(data, allow_nan=False)))
    if any(r['mismatch'] for r in results):
        raise ValueError('trace mismatch')


if __name__ == '__main__':
    run(Path(sys.argv[1]))
