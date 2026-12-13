"""DEV ranking diagnostic. One first-move disagreement per eligible seat and board.

Force the selected complete plan, hand off, then use the same float32 Hybrid158
continuation. No fork contributes zero paired difference. This is neither a
policy win rate nor a comparison against the production float64 release.
"""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import statistics
import sys
import time

from catan_ai.engine import BACKEND, Game
from catan_ai.experiments import source_files
from catan_ai.hybrid_serving import PRIMARY, RELEASES
from catan_ai.inference import paired_normal_lcb
from catan_ai.local_checkpoint import CYTHON_PARAMETER_CHECKPOINT, select_parameter_checkpoint
from catan_ai.observation import Observation
from catan_ai.power import check_design
from catan_ai.tiles_value import use_tiles_dtype
from scripts.artifact_guard import publish, sha256
from scripts.joint_native_critic import META, WEIGHTS, critic, first
from scripts.joint_plan_fork import ARMS, Probe, commit_plan, finish, fork_bots
from scripts.trace_hash import float32_identity
from tools.openhex.arena import source_revision

PAIRS = (('native', 't12s'), ('zero', 't12s'), ('zero', 'native'))
PRECISION = dict(tiles_dtype='float32', setup_dtype='float32',
                 tiles_kernel='accelerate', setup_kernel='accelerate')
DESIGN = dict(start=15700000, seeds_per_panel=1024, panels=['Hybrid158'], multiplicity=len(PAIRS),
              inference='paired_normal', first_turn=40, precision=PRECISION, role='dev',
              gates=dict(minimum_paired_win_lift=.01, minimum_paired_lcb=0.),
              power=dict(alternative_effect=.04, planning_sigma=.35, power=.90))
SPEC = Path(__file__).resolve().parents[1]/'experiments/joint-172-plan-panel.json'


def declaration():
    raw = SPEC.read_bytes()
    if json.loads(raw) != dict(DESIGN, seeds=[DESIGN['start'], DESIGN['seeds_per_panel']]):
        raise ValueError('plan panel declaration mismatch')
    return hashlib.sha256(raw).hexdigest()


def branches(game, bots, plans, arms=ARMS):
    outcomes = {}
    unique = []
    moves = [first(plans[name]) for name in arms]
    for name in arms:
        plan = plans[name]
        if plan not in unique:
            unique.append(plan)
            outcomes[name] = finish(commit_plan(game, plan), fork_bots(bots))
        else:
            outcomes[name] = outcomes[next(k for k in outcomes if plans[k] == plan)]
    return dict(turn=game.turn, seat=game.current, outcomes=outcomes,
                groups=[moves.index(m) for m in moves], moves=[m['type'] for m in moves],
                unique=len(unique))


def cluster(seed, probe_cls=Probe, arms=ARMS, first_turn=DESIGN['first_turn'], timings=None):
    start = time.monotonic()
    select_parameter_checkpoint()
    game = Game.new(list('abcd'), seed)
    with use_tiles_dtype('float32'):
        bots = [probe_cls(seed*17+i+1, use_polish=False) for i in range(4)]
    if any(float32_identity(b) != PRECISION or b.load_error for b in bots):
        raise ValueError('wrong continuation backend')
    forks = [None]*4
    for _ in range(10000):
        actor = game.current
        bot = bots[actor]
        view = Observation.for_policy(game, actor, bot)
        if forks[actor] is None and game.turn >= first_turn and game.phase == 'actions':
            probe = fork_bots([bot])[0]
            probe.observing = True
            if timings is not None:
                probe.timings = timings
            probe.choose(view, actor)
            if probe.fork is not None:
                forks[actor] = branches(game, bots, probe.fork, arms)
        game.apply(actor, bot.choose(view, actor))
        if game.winner is not None:
            return dict(seed=seed, winner=game.winner, turns=game.turn, forks=forks,
                        precision=PRECISION, seconds=time.monotonic()-start)
    raise ValueError('truncated trunk')


def summary(rows, design=DESIGN, pairs=PAIRS, arms=ARMS):
    if [r['seed'] for r in rows] != list(range(design['start'], design['start']+design['seeds_per_panel'])):
        raise ValueError('wrong DEV block')
    contrasts = {pair: [] for pair in pairs}
    count = games = 0
    for row in rows:
        if row['precision'] != PRECISION or row['winner'] not in range(4) or len(row['forks']) != 4:
            raise ValueError('bad trunk')
        wins = dict.fromkeys(arms, 0)
        for seat, fork in enumerate(row['forks']):
            if fork is None:
                continue
            outcomes = fork['outcomes']
            if (fork['seat'] != seat or not design['first_turn'] <= fork['turn'] <= row['turns']
                    or len(set(fork['groups'])) < 2 or set(outcomes) != set(arms)
                    or any(o['winner'] not in range(4) or o['turns'] < fork['turn'] for o in outcomes.values())):
                raise ValueError('bad branch')
            count += 1
            games += fork['unique']
            for name, outcome in outcomes.items():
                wins[name] += int(outcome['winner'] == seat)
        for a, b in pairs:
            contrasts[a, b].append((wins[a]-wins[b])/4)
    if not count:
        raise ValueError('no forks')
    tests = {}
    for (a, b), values in contrasts.items():
        delta = statistics.mean(values)
        lower = paired_normal_lcb(values, alpha=.05/len(pairs))
        gates = design['gates']
        tests[f'{a}-{b}'] = dict(lift=delta, lcb=lower,
                                  passed=delta >= gates['minimum_paired_win_lift'] and lower > gates['minimum_paired_lcb'])
    return dict(truncated=0, forks=count, unique_continuations=games, tests=tests)


def write(path, data):
    publish(path, lambda tmp: tmp.write_text(json.dumps(data, allow_nan=False)))


def run(folder, workers, *, design=DESIGN, declare=declaration, simulate=cluster, summarize=summary):
    start = time.monotonic()
    pin = declare()
    power = check_design(design)
    revision = source_revision()
    select_parameter_checkpoint()
    if (BACKEND != 'cython' or revision['dirty'] or not revision['head'] or workers < 1
            or Path(os.environ['CATAN_PARAMETER_MODEL']).resolve() != CYTHON_PARAMETER_CHECKPOINT.resolve()):
        raise ValueError('requires clean bound Cython')
    threads = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS')
    flags = {k: os.environ.get(k) for k in (*threads, 'CATAN_TILES_ACCEL', 'PYTHONHASHSEED')}
    if any(flags[k] != '1' for k in (*threads, 'CATAN_TILES_ACCEL')) or flags['PYTHONHASHSEED'] != '0':
        raise ValueError('require single-thread math and PYTHONHASHSEED=0')
    critic()
    folder.mkdir()
    seeds = range(design['start'], design['start']+design['seeds_per_panel'])
    manifest = dict(declaration_sha256=pin, polish_meta=META, binaries=source_files(), flags=flags, design=design, power=power, source=revision, workers=workers, backend=BACKEND,
                    release=RELEASES[PRIMARY], polish=WEIGHTS, parameters=sha256(CYTHON_PARAMETER_CHECKPOINT))
    write(folder/'start.json', manifest)
    rows, hashes = [], {}
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for seed, block in zip(seeds, pool.map(simulate, seeds), strict=True):
            path = folder/f'{seed}.json'
            write(path, block)
            hashes[path.name] = sha256(path)
            rows.append(block)
    if (declare() != pin or source_revision() != revision or source_files() != manifest['binaries']
            or sha256(CYTHON_PARAMETER_CHECKPOINT) != manifest['parameters']
            or any(sha256(folder/k) != v for k, v in hashes.items())):
        raise ValueError('inputs or results changed')
    write(folder/'DONE.json', dict(**manifest, files=hashes, seconds=time.monotonic()-start,
                                   result=summarize(rows)))


if __name__ == '__main__':
    run(Path(sys.argv[1]), int(sys.argv[2]))
