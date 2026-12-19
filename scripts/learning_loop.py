"""Learning-loop command line (docs/LEARNING_LOOP.md). Glue only: no generation or training logic.

    learning_loop.py render  --cycle K --phase open|pins [--draft] [--write]   # templates + params -> declarations
    learning_loop.py check   --cycle K --phase open|pins                       # committed files == their render
    learning_loop.py lock    [--write]                                         # template sha256 (template PRs only)
    learning_loop.py seeds   --cycle K | --scan                                # the cycle's seeds / intrusion scan
    learning_loop.py bind    --root R --cycle K --gate open|pins --pr N        # the declaration PR a gate reads
    learning_loop.py run     --root R --cycle K [--events FILE] [--poll-s S]   # advance until closed/await/hold/stop
    learning_loop.py status  --root R [--stale-min M]
    learning_loop.py pause   --root R [--now]                                  # stop at the next boundary / shard
    learning_loop.py resume  --root R --cycle K                                # lift our holds, then rerun `run`
    learning_loop.py dry-run [--root DIR] [--cycles N] [--outcomes dev=FAIL,...] [--no-head] [--no-datagen]

Exit codes: 0 closed or dry run ok, 3 awaiting a review, 4 held, 1 stopped (refusal), 2 usage.
The log's terminal lines are ``QUEUE DONE loop-cKK`` (cycle closed) or ``QUEUE STOPPED loop-cKK``.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from loop import fake, render, runner, seedplan  # noqa: E402
from loop.common import EventLog, LoopError, read_json, sha256_file, write_replace  # noqa: E402

RC = {'closed': 0, 'await': 3, 'held': 4, 'stopped': 1}


def cmd_render(args):
    out = render.render(ROOT, args.cycle, args.phase, draft=args.draft)
    if args.write:
        render.write(ROOT, out)
    for path in out:
        print(path, '(written)' if args.write else '')
    return 0


def cmd_check(args):
    manifest = render.check(ROOT, args.cycle, args.phase)
    print(json.dumps(manifest, indent=1))
    return 0


def cmd_lock(args):
    path = ROOT / render.LOOP_DIR / 'TEMPLATE_LOCK.json'
    lock = read_json(path)
    fresh = {rel: sha256_file(ROOT / render.LOOP_DIR / rel) for rel in lock['sha256']}
    changed = sorted(k for k in fresh if fresh[k] != lock['sha256'][k])
    print(json.dumps({'changed': changed, 'sha256': fresh}, indent=1))
    if args.write and changed:
        lock['sha256'] = fresh
        write_replace(path, lock)
    return 0


def cmd_seeds(args):
    plan = seedplan.load_plan(ROOT / render.LOOP_DIR / 'seed-plan.json')
    if args.scan:
        bad = seedplan.intrusions(plan, runner.GitTree(ROOT).remote_intervals())
        print(json.dumps({'reserved': [plan['range_first'], plan['range_last']], 'intrusions': bad}, indent=1))
        return 1 if bad else 0
    params = read_json(ROOT / render.params_path(args.cycle))
    dg, sc = params['datagen'] or {}, params['screens']
    print(json.dumps(seedplan.assign(plan, args.cycle, train_games=dg.get('train_games'), test_games=dg.get('test_games'),
                                     dev_seeds=sc['dev_seeds'], heldout_seeds=sc['heldout_seeds']), indent=1))
    return 0


def real_runner(args) -> runner.Runner:
    root = Path(args.root).expanduser()
    plan_hosts = None
    state_plan = root / 'cycles' / f'c{args.cycle:02d}' / 'plan.json'
    if state_plan.exists():
        plan_hosts = read_json(state_plan)['hosts']
    executor = runner.TmuxExecutor(plan_hosts or {}, (plan_hosts or {}).get('runner'))
    log = EventLog(root / 'loop.log', events=getattr(args, 'events', None))
    return runner.Runner(root, args.cycle, executor=executor, review=runner.GitHubReview(), tree=runner.GitTree(ROOT),
                         log=log, poll_s=getattr(args, 'poll_s', 120.0))


def cmd_bind(args):
    real_runner(args).bind(args.gate, args.pr)
    print(f'bound {args.gate} -> #{args.pr}')
    return 0


def cmd_run(args):
    return RC[real_runner(args).run()]


def cmd_status(args):
    root = Path(args.root).expanduser()
    status = read_json(root / 'status.json')
    beat = datetime.fromisoformat(status['heartbeat'])
    age = (datetime.now(beat.tzinfo) - beat).total_seconds() / 60
    status['heartbeat_age_min'] = round(age, 1)
    status['stale'] = age > args.stale_min and status.get('stage') is not None
    status['hold'] = (root / 'hold').read_text().strip() if (root / 'hold').exists() else None
    print(json.dumps(status, indent=1))
    return 1 if status['stale'] else 0


def cmd_pause(args):
    path = Path(args.root).expanduser() / 'hold'
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open('x') as handle:
            handle.write('now\n' if args.now else 'shard\n')
    except FileExistsError:
        print(f'{path} exists already: {path.read_text().strip()}')
        return 0
    print(f'hold written: {path} (the runner stops at the next stage boundary; data generation after its shard)')
    return 0


def cmd_resume(args):
    run = real_runner(args)
    path = run.root / 'hold'
    path.unlink(missing_ok=True)
    state = run.load()
    if (run.dir / 'plan.json').exists():
        run.release_producer_holds(state)
        for stage, verdict, digest in run.recover_old_gate_refusals():
            print(f'{stage}: recovered the computed {verdict} (sha256 {digest}) refused by the old gate parser')
    print('holds lifted; rerun `learning_loop.py run` (or let the queue wrapper do it)')
    return 0


def cmd_dry_run(args):
    outcomes = dict(kv.split('=', 1) for kv in args.outcomes.split(',') if kv) if args.outcomes else {}
    root = Path(args.root or tempfile.mkdtemp(prefix='loop-dry-'))
    scenario = fake.Scenario(outcomes=outcomes)
    log = EventLog(root / 'loop.log')
    result = 'closed'
    for cycle in range(1, args.cycles + 1):
        executor = fake.FakeExecutor(scenario)
        tree = fake.FakeTree(ROOT, scenario)
        tree.cycle = cycle
        proposal = root / 'cycles' / f'c{cycle - 1:02d}' / f'proposed-c{cycle:02d}.params.json'
        if cycle > 1 and proposal.exists():  # the next cycle declares exactly what the last one proposed
            declared = read_json(proposal)
            if declared.get('datagen') is None:   # after a cycle without datagen, the next PR declares one
                declared['datagen'] = json.loads(json.dumps(fake.GENERIC_DATAGEN))
            tree.params_for = lambda c, pins, declared=declared: dict(declared, pins=pins)
        if args.no_datagen and cycle == 1:   # cycle 1 as declared: trains on its pinned host roots
            tree.params_for = lambda c, pins: fake.fake_params(ROOT, c, pins, datagen=False)
        if args.no_head:
            base = tree.params_for
            tree.params_for = lambda c, pins, base=base: _no_head(base(c, pins))
        run = runner.Runner(root, cycle, executor=executor, review=fake.FakeReview(scenario), tree=tree, log=log,
                            poll_s=0, sleep=lambda s: None)
        tree.pins_for = fake.pins_from_state(run)
        run.bind('open', 101)
        result = run.run()
        if result == 'await':
            run.bind('pins', 102)
            result = run.run()
        if result != 'closed':
            break
    loop = read_json(root / 'loop.json') if (root / 'loop.json').exists() else {}
    print(json.dumps({'root': str(root), 'result': result, 'closed': loop.get('closed'),
                      'data_roots': [r['name'] for r in loop.get('data_roots', [])]}, indent=1))
    return 0 if result == 'closed' else 1


def _no_head(params):
    params['train']['head'] = False
    return params


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('render')
    s.add_argument('--cycle', type=int, required=True)
    s.add_argument('--phase', choices=('open', 'pins'), required=True)
    s.add_argument('--draft', action='store_true')
    s.add_argument('--write', action='store_true')
    s = sub.add_parser('check')
    s.add_argument('--cycle', type=int, required=True)
    s.add_argument('--phase', choices=('open', 'pins'), required=True)
    s = sub.add_parser('lock')
    s.add_argument('--write', action='store_true')
    s = sub.add_parser('seeds')
    s.add_argument('--cycle', type=int)
    s.add_argument('--scan', action='store_true')
    for name in ('bind', 'run', 'resume'):
        s = sub.add_parser(name)
        s.add_argument('--root', required=True)
        s.add_argument('--cycle', type=int, required=True)
        if name == 'bind':
            s.add_argument('--gate', choices=('open', 'pins'), required=True)
            s.add_argument('--pr', type=int, required=True)
        if name == 'run':
            s.add_argument('--events')
            s.add_argument('--poll-s', type=float, default=120.0)
    s = sub.add_parser('status')
    s.add_argument('--root', required=True)
    s.add_argument('--stale-min', type=float, default=30.0)
    s = sub.add_parser('pause')
    s.add_argument('--root', required=True)
    s.add_argument('--now', action='store_true')
    s = sub.add_parser('dry-run')
    s.add_argument('--root')
    s.add_argument('--cycles', type=int, default=2)
    s.add_argument('--outcomes', default='')
    s.add_argument('--no-head', action='store_true')
    s.add_argument('--no-datagen', action='store_true', help='cycle 1 as declared (no datagen stage)')
    return p


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    try:
        return globals()[f'cmd_{args.cmd.replace("-", "_")}'](args)
    except LoopError as error:
        print(f'refused: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
