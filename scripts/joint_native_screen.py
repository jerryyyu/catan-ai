"""DEV only. Three paired contrasts under the unmodified release policy.

The four all-production rotations are identical given seat-indexed policy
seeds. Play that control once per board, then both critics in every seat.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import hashlib
import math
import multiprocessing
import os
from pathlib import Path
import statistics
import sys
import time

from catan_ai.bots import make_policy
from catan_ai.engine import BACKEND, Game
from catan_ai.experiments import source_files
from catan_ai.hybrid_serving import PRIMARY, RELEASES
from catan_ai.inference import paired_normal_lcb
from catan_ai.local_checkpoint import CYTHON_PARAMETER_CHECKPOINT, select_parameter_checkpoint
from catan_ai.observation import Observation
from catan_ai.power import check_design
from scripts.artifact_guard import publish, sha256
from scripts.joint_native_critic import META, NativeCritic, WEIGHTS, critic
from tools.openhex.arena import source_revision

ARMS = ('native', 'zero')
PAIRS = (('native', 'production'), ('zero', 'production'), ('zero', 'native'))
DESIGN = dict(start=15600000, seeds_per_panel=1536, panels=['Hybrid158'], multiplicity=len(PAIRS),
              inference='paired_normal', max_turns=2000, max_p95_seconds=2.,
              gates=dict(minimum_paired_win_lift=.01, minimum_paired_lcb=0.),
              power=dict(alternative_effect=.03, planning_sigma=.30, power=.90))


SPEC = Path(__file__).resolve().parents[1]/'experiments/joint-172-native-screen.json'


def declaration():
    raw = SPEC.read_bytes()
    if json.loads(raw) != dict(DESIGN, seeds=[DESIGN['start'], DESIGN['seeds_per_panel']]):
        raise ValueError('native screen declaration mismatch')
    return hashlib.sha256(raw).hexdigest()


class ZeroValue(NativeCritic):
    """Only the value model sees the OpenHex post-setup convention."""

    def _score_sequences(self, view, seat, seqs, base_world=None):
        if self.prior is None or base_world is None:
            return super()._score_sequences(view, seat, seqs, base_world)
        if view.seat != seat or not view.events or view.setup_index != 8:
            raise ValueError('missing native history')
        from scripts.joint_polished import score
        self.calls += 1
        return score(critic(), replace(view, setup_index=0), seqs, base_world, view.events)


def play(seed, arm, slot):
    started = time.monotonic()
    if (arm, slot) != ('production', None) and (arm not in ARMS or slot not in range(4)):
        raise ValueError('unknown assignment')
    select_parameter_checkpoint()
    game = Game.new([f'{PRIMARY}-{i}' for i in range(4)], seed)
    bots = []
    for i in range(4):
        key = seed*17+i+1
        if i == slot:
            bots.append((NativeCritic if arm == 'native' else ZeroValue)(key, use_polish=True))
        else:
            bots.append(make_policy(PRIMARY, key))
    if any(b.load_error or b.joint_sha256 != RELEASES[PRIMARY][1] for b in bots):
        raise ValueError('unverified release')
    times = []
    for _ in range(DESIGN['max_turns']*50):
        seat = game.current
        view = Observation.for_policy(game, seat, bots[seat])
        t = time.monotonic()
        action = bots[seat].choose(view, seat)
        if slot is None or seat == slot:
            times.append(time.monotonic()-t)
        game.apply(seat, action)
        if game.winner is not None or game.turn >= DESIGN['max_turns']:
            break
    return dict(seed=seed, arm=arm, slot=slot, winner=game.winner, turns=game.turn,
                truncated=game.winner is None, calls=0 if slot is None else bots[slot].calls,
                seconds=time.monotonic()-started, timings=times)


def cluster(seed):
    return [play(seed, 'production', None)] + [play(seed, arm, i) for arm in ARMS for i in range(4)]


def summary(rows, seeds):
    expected = [(seed, arm, slot) for seed in seeds for arm in ('production', *ARMS)
                for slot in ([None] if arm == 'production' else range(4))]
    if [(r['seed'], r['arm'], r['slot']) for r in rows] != expected:
        raise ValueError('incomplete or reordered board')
    truncated = sum(r['truncated'] for r in rows)
    if truncated:
        return dict(truncated=truncated, passed=False)
    if any(r['winner'] not in range(4) or not r['timings'] or
           any(not math.isfinite(t) or t < 0 for t in r['timings']) for r in rows):
        raise ValueError('invalid results')
    wins = {'production': [.25]*len(seeds)}
    p95 = {}
    for arm in ARMS:
        games = [r for r in rows if r['arm'] == arm]
        if not sum(r['calls'] for r in games):
            raise ValueError('inactive critic')
        times = sorted(t for r in games for t in r['timings'])
        p95[arm] = times[math.ceil(.95*len(times))-1]
        wins[arm] = [sum(r['winner'] == r['slot'] for r in games[i:i+4])/4 for i in range(0, len(games), 4)]
    if list(seeds) != list(range(DESIGN['start'], DESIGN['start']+DESIGN['seeds_per_panel'])):
        raise ValueError('incorrect DEV block')
    tests = {}
    for arm, ref in PAIRS:
        delta = [a-b for a, b in zip(wins[arm], wins[ref], strict=True)]
        lift = statistics.mean(delta)
        lb = paired_normal_lcb(delta, alpha=.05/len(PAIRS))
        passed = (lift >= DESIGN['gates']['minimum_paired_win_lift'] and
                  lb > DESIGN['gates']['minimum_paired_lcb'] and p95[arm] <= DESIGN['max_p95_seconds'])
        tests[f'{arm}-{ref}'] = dict(lift=lift, lcb=lb, passed=passed)
    return dict(truncated=0, tests=tests, p95=p95, rates={k: statistics.mean(v) for k, v in wins.items()})


def write(path, data):
    publish(path, lambda tmp: tmp.write_text(json.dumps(data, allow_nan=False)))


def run(folder, workers):
    start = time.monotonic()
    pin = declaration()
    power = check_design(DESIGN)
    revision = source_revision()
    select_parameter_checkpoint()
    if (BACKEND != 'cython' or revision['dirty'] or not revision['head'] or workers < 1
            or Path(os.environ['CATAN_PARAMETER_MODEL']).resolve() != CYTHON_PARAMETER_CHECKPOINT.resolve()):
        raise ValueError('requires clean bound Cython')
    threads = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS')
    flags = {k: os.environ.get(k) for k in (*threads, 'CATAN_TILES_ACCEL', 'PYTHONHASHSEED')}
    if any(flags[k] != '1' for k in threads) or flags['PYTHONHASHSEED'] != '0':
        raise ValueError('require single-thread math and PYTHONHASHSEED=0')
    critic()
    folder.mkdir()
    seeds = range(DESIGN['start'], DESIGN['start']+DESIGN['seeds_per_panel'])
    manifest = dict(declaration_sha256=pin, polish_meta=META, binaries=source_files(), flags=flags, design=DESIGN, power=power, source=revision, workers=workers, backend=BACKEND,
                    release=RELEASES[PRIMARY], polish=WEIGHTS, parameters=sha256(CYTHON_PARAMETER_CHECKPOINT))
    write(folder/'start.json', manifest)
    rows, hashes = [], {}
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for seed, block in zip(seeds, pool.map(cluster, seeds), strict=True):
            path = folder/f'{seed}.json'
            write(path, block)
            hashes[path.name] = sha256(path)
            rows.extend(block)
    if (declaration() != pin or source_revision() != revision or source_files() != manifest['binaries']
            or sha256(CYTHON_PARAMETER_CHECKPOINT) != manifest['parameters']
            or any(sha256(folder/k) != v for k, v in hashes.items())):
        raise ValueError('inputs or results changed')
    write(folder/'DONE.json', dict(**manifest, files=hashes, seconds=time.monotonic()-start,
                                   result=summary(rows, seeds)))


if __name__ == '__main__':
    run(Path(sys.argv[1]), int(sys.argv[2]))
