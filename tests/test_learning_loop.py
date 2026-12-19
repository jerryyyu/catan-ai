"""The learning loop's state machine, renderer, seed plan and runner (docs/LEARNING_LOOP.md), on fakes only."""
import json
import os
from pathlib import Path
import shutil
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import learning_loop  # noqa: E402
from loop import fake, machine, propose, render, runner, seedplan  # noqa: E402
from loop.common import EVENT_RE, EventLog, LoopError, read_json, strip_stamp  # noqa: E402

FULL = ['review_open', 'datagen', 'train_value', 'gate_value', 'train_head', 'gate_head', 'review_pins', 'dev',
        'heldout', 'release']


# ------------------------------------------------------------------------------------------------ machine

def walk(outcomes_by_stage, head=True):
    sealed, order = {}, []
    while True:
        step = machine.decide(sealed, head)
        if isinstance(step, machine.Close):
            return order, step
        order.append(step.stage)
        kind = machine.KIND[step.stage]
        sealed[step.stage] = outcomes_by_stage.get(step.stage, {'review': 'PASS', 'seal': 'DONE', 'record': 'DONE',
                                                                 'gate': 'PASS', 'screen': 'PASS'}[kind])


def test_pass_path_visits_every_stage_in_order():
    order, close = walk({})
    assert order == FULL and close == machine.Close('PASS', 'heldout')


def test_head_disabled_skips_head_stages():
    order, close = walk({}, head=False)
    assert order == [s for s in FULL if s not in machine.HEAD_STAGES] and close.outcome == 'PASS'


@pytest.mark.parametrize('stage', ['gate_value', 'dev', 'heldout'])
def test_scientific_fail_closes_the_cycle(stage):
    order, close = walk({stage: 'FAIL'})
    assert order[-1] == stage and close == machine.Close('FAIL', stage)


def test_head_gate_fail_keeps_the_value_candidate():
    order, close = walk({'gate_head': 'FAIL'})
    assert order == FULL and close.outcome == 'PASS'
    sealed = {s: 'PASS' for s in ('gate_value',)} | {'gate_head': 'FAIL'}
    assert machine.composition(sealed, True) == {'value': True, 'head': False}
    assert machine.composition({'gate_value': 'PASS', 'gate_head': 'PASS'}, True, head_screen=False)['head'] is False
    assert machine.composition({'gate_value': 'PASS', 'gate_head': 'PASS'}, True)['head'] is True


def test_inconsistent_states_are_refused():
    with pytest.raises(ValueError):
        machine.decide({'review_open': 'PASS', 'train_value': 'DONE'}, True)  # a gap
    with pytest.raises(ValueError):
        machine.decide({'review_open': 'FAIL'}, True)  # reviews only seal PASS
    with pytest.raises(ValueError):
        machine.decide({'review_open': 'PASS', 'datagen': 'DONE', 'train_value': 'DONE', 'gate_value': 'FAIL',
                        'train_head': 'DONE'}, True)  # ran past a FAIL
    with pytest.raises(ValueError):
        machine.decide({'train_head': 'DONE'}, False)


def test_fail_close_still_carries_data_and_keeps_best():
    sealed = {'review_open': 'PASS', 'datagen': 'DONE', 'train_value': 'DONE', 'gate_value': 'FAIL'}
    rec = machine.close_record(3, sealed, True, {'seat': 'best'}, None, {'name': 'loop-c03'})
    assert rec['outcome'] == 'FAIL' and rec['best_after'] == {'seat': 'best'} and rec['data_root']['name'] == 'loop-c03'
    nxt = propose.propose({'cycle': 3, 'best': {'arm': 'x'}, 'train': {'roots': {}, 'init': {'arm': 'x'}},
                           'pins': {'a': 1}}, {**rec, 'data_root': {'name': 'loop-c03', 'shards': 's', 'declaration': 'd',
                                                                   'pin': {'merged_sha256': 'f'}}}, None)
    assert nxt['cycle'] == 4 and nxt['best'] == {'arm': 'x'} and 'loop-c03' in nxt['train']['roots']
    assert nxt['pins'] is None and nxt['train']['value_arm'] == 'loop_c04_value'


# ------------------------------------------------------------------------------------------------- render

@pytest.fixture
def tree(tmp_path):
    shutil.copytree(ROOT / render.LOOP_DIR, tmp_path / render.LOOP_DIR, ignore=shutil.ignore_patterns('c[0-9][0-9]'))
    shutil.copyfile(ROOT / 'experiments' / 'value-data-r19-500k.json', tmp_path / 'experiments' / 'value-data-r19-500k.json')
    (tmp_path / render.GS_ACCEL_QUALIFIED).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / render.GS_ACCEL_QUALIFIED, tmp_path / render.GS_ACCEL_QUALIFIED)
    return tmp_path


def set_params(tree, params, cycle=1):
    (tree / render.params_path(cycle)).write_text(json.dumps(params, indent=1) + '\n')


def test_committed_templates_match_the_lock_and_cycle1_renders_as_committed():
    """Cycle 1 is a template (draft render only) until its cycle-open commit declares it; either way the committed
    files are byte-identical to their render."""
    render.check_lock(ROOT)
    declared = read_json(ROOT / render.params_path(1))['status'] == 'declared'
    out = render.render(ROOT, 1, 'open', draft=not declared)
    plan = out['experiments/loop/c01/loop-c01-plan.json']
    assert plan['status'] == ('ready' if declared else 'template')
    assert render.check(ROOT, 1, 'open')['draft'] is (not declared)
    # cycle 1 generates no data: it trains on the existing 500k as two pinned host roots (tests/test_host_roots.py)
    assert 'experiments/loop/c01/loop-c01-datagen.json' not in out and 'datagen' not in plan['stages']
    assert out['experiments/loop/c01/loop-c01-value.json']['new_root'] is None
    if not declared:
        with pytest.raises(LoopError, match='template'):
            render.render(ROOT, 1, 'open')  # the cycle-1 params are a template: nothing launchable renders


def test_cycle_without_datagen_renders_and_refuses_bad_inputs(tree):
    good = fake.fake_params(ROOT, 1, None, datagen=False)
    set_params(tree, good)
    out = render.render(tree, 1, 'open')
    value = out['experiments/loop/c01/loop-c01-value.json']
    assert value['new_root'] is None and value['gate']['tests']['new_test']['roots'] == good['train']['cycle_roots']
    assert out['experiments/loop/c01/loop-c01-head.json']['search_roots'] == {
        n: good['train']['roots'][n] for n in good['train']['cycle_roots']}
    with_dg = fake.fake_params(ROOT, 1, None)
    set_params(tree, with_dg)
    data = render.render(tree, 1, 'open')['experiments/loop/c01/loop-c01-datagen.json']
    assert data['split'] == {'train': [40000000, 95000], 'test': [40285000, 5000]}
    assert data['selected_seat'] == 'plugin:scripts.value_swap_seat:make_r16_vp_to_v3_seat:checkpoints/value-t16v3'

    def refuses(params, match):
        set_params(tree, params)
        with pytest.raises(LoopError, match=match):
            render.render(tree, 1, 'open')

    train = good['train']
    refuses({**good, 'train': {k: v for k, v in train.items() if k != 'cycle_roots'}}, 'cycle_roots must list')
    refuses({**good, 'train': {**train, 'cycle_roots': ['t13_v3']}}, 'must be a host root')
    unpinned = json.loads(json.dumps(good))
    unpinned['train']['roots']['r19_500k_mini']['pin'] = {'done_sha256': None}
    refuses(unpinned, 'pin.done_sha256')
    refuses({**with_dg, 'train': {**with_dg['train'], 'cycle_roots': train['cycle_roots']}}, 'only for a cycle without')


def test_strict_render_and_pins_phase(tree):
    set_params(tree, fake.fake_params(ROOT, 1, None))
    out = render.render(tree, 1, 'open')
    assert out['experiments/loop/c01/loop-c01-datagen.json']['status'] == 'ready'
    pins = {'composition': {'value': True, 'head': False}, 'head': None, 'artifacts': {},
            'value': {'stem': 'checkpoints/loop-c01-value', 'train_seal_sha256': 'x'}}
    set_params(tree, fake.fake_params(ROOT, 1, pins))
    out = render.render(tree, 1, 'pins')
    dev = out['experiments/loop/c01/loop-c01-dev.json']
    assert dev['seeds'] == [40310000, 1024]
    assert dev['candidate'].endswith(':checkpoints/loop-c01-value') and dev['control'].endswith(':checkpoints/value-t16v3')
    assert dev['power']['check']['pass_probability_at_alternative'] >= 0.8
    assert out['experiments/loop/c01/loop-c01-heldout.json']['seeds'] == [40350000, 2048]


def test_render_refusals(tree):
    good = fake.fake_params(ROOT, 1, None)

    def refuses(params, match, phase='open'):
        set_params(tree, params)
        with pytest.raises(LoopError, match=match):
            render.render(tree, 1, phase)

    refuses({**good, 'extra': 1}, 'not cycle parameters')
    refuses({**good, 'datagen': {**good['datagen'], 'typo_field': 3}}, 'no open template consumes')
    refuses({**good, 'datagen': {**good['datagen'], 'lineup_shares': {'self': 5, 'gs3': 1, 'mix_gs2': 1, 'mix_crl2': 1}}},
            '25%')
    refuses({**good, 'best': {**good['best'], 'seat': {**good['best']['seat'], 'factory': 'make_kworld_seat'}}},
            'registry')
    refuses({**good, 'best': {**good['best'], 'seat': {**good['best']['seat'], 'search': {'kind': 'kworld'}}}},
            'search kind')
    refuses({**good, 'train': {**good['train'], 'init': {**good['train']['init'], 'pt_sha256': None}}}, 'unfilled')
    refuses({**good, 'datagen': {**good['datagen'], 'train_games': 300000}}, 'exceed')
    pins = {'composition': {'value': True, 'head': False}, 'head': None, 'artifacts': {},
            'value': {'stem': 'checkpoints/loop-c01-value', 'train_seal_sha256': 'x'}}
    refuses({**fake.fake_params(ROOT, 1, pins), 'screens': {**good['screens'], 'dev_seeds': 256}}, 'underpowered', 'pins')
    refuses({**fake.fake_params(ROOT, 1, pins), 'screens': {**good['screens'], 'gs_accel_binary_sha256': '1' * 64}},
            'no PASS record', 'pins')
    refuses({**fake.fake_params(ROOT, 1, pins), 'screens': {**{k: v for k, v in good['screens'].items()
                                                             if k != 'gs_accel_binary_sha256'}}}, 'gs_accel_binary', 'pins')
    refuses({**fake.fake_params(ROOT, 1, pins), 'screens': {**good['screens'], 'gs_backend': 'pytorch'}},
            'only for gs_backend accel', 'pins')
    refuses({**fake.fake_params(ROOT, 1, pins), 'screens': {**good['screens'], 'control_bank': {'bank': 'b1'}}},
            'control_bank', 'pins')
    refuses(fake.fake_params(ROOT, 1, {**pins, 'composition': {'value': True, 'head': True}}), 'pins.head is empty', 'pins')


def test_template_edit_without_lock_is_refused(tree):
    set_params(tree, fake.fake_params(ROOT, 1, None))
    path = tree / render.LOOP_DIR / 'templates' / 'dev.template.json'
    path.write_text(path.read_text().replace('"min_point": 0.01', '"min_point": 0.005'))
    with pytest.raises(LoopError, match='TEMPLATE_LOCK'):
        render.render(tree, 1, 'open')


def test_check_refuses_hand_edits(tree):
    set_params(tree, fake.fake_params(ROOT, 1, None))
    render.write(tree, render.render(tree, 1, 'open'))
    render.check(tree, 1, 'open')
    path = tree / 'experiments/loop/c01/loop-c01-datagen.json'
    path.write_text(path.read_text().replace('"stride": 1', '"stride": 4'))
    with pytest.raises(LoopError, match='differs from its render'):
        render.check(tree, 1, 'open')


def test_rendered_screens_declare_check_seed_blocks_fields(tree):
    import check_seed_blocks
    pins = {'composition': {'value': True, 'head': False}, 'head': None, 'artifacts': {},
            'value': {'stem': 'checkpoints/loop-c01-value', 'train_seal_sha256': 'x'}}
    set_params(tree, fake.fake_params(ROOT, 1, pins))
    out = {**render.render(tree, 1, 'open'), **render.render(tree, 1, 'pins')}
    intervals = []
    for path, obj in out.items():
        check_seed_blocks.declared(obj, intervals, Path(path).name)
    plan = seedplan.load_plan(ROOT / render.LOOP_DIR / 'seed-plan.json')
    assert intervals and seedplan.intrusions(plan, intervals) == []
    # templates and the seed plan itself declare no seeds the scanner reads
    for path in (ROOT / render.LOOP_DIR).rglob('*.json'):
        if '/c0' not in str(path):
            assert check_seed_blocks.declared(json.loads(path.read_text()), [], path.name) == [], path


# --------------------------------------------------------------------------------------------- seed plan

def test_seed_plan_blocks_are_disjoint_and_bounded():
    plan = seedplan.load_plan(ROOT / render.LOOP_DIR / 'seed-plan.json')
    spans = []
    for k in (1, 2, 25):
        s = seedplan.assign(plan, k, train_games=285000, test_games=15000, dev_seeds=8192, heldout_seeds=10240)
        spans += [(s['datagen_split']['train'][0], s['datagen_split']['train'][0] + 284999),
                  (s['dev_seeds'][0], s['dev_seeds'][0] + 4 * 8192 - 1),
                  (s['heldout_seeds'][0], s['heldout_seeds'][0] + 4 * 10240 - 1)]
    spans.sort()
    assert all(b[0] > a[1] for a, b in zip(spans, spans[1:]))
    assert spans[-1][1] <= plan['range_last']
    with pytest.raises(LoopError):
        seedplan.assign(plan, 26, train_games=1, test_games=1, dev_seeds=1, heldout_seeds=1)
    with pytest.raises(LoopError, match='exceed'):
        seedplan.assign(plan, 1, train_games=1, test_games=1, dev_seeds=8193, heldout_seeds=1)


def test_intrusions():
    plan = seedplan.load_plan(ROOT / render.LOOP_DIR / 'seed-plan.json')
    ok = [(40000000, 40094999, 'loop-c01-datagen.json'), (40400000, 40400010, 'loop-c02-dev.json'),
          (39000000, 39999999, 'other.json')]
    assert seedplan.intrusions(plan, ok) == []
    bad = [(40000000, 40000010, 'loop-c02-dev.json'), (45000000, 45000001, 'someone-else.json'),
           (40399990, 40400010, 'loop-c01-dev.json')]
    assert len(seedplan.intrusions(plan, bad)) == 3


# ------------------------------------------------------------------------------------------------- runner

class Interrupted(Exception):
    pass


def make_runner(tmp_path, scenario, cycle=1, sleep=None, params_for=None):
    log = EventLog(tmp_path / 'loop' / 'loop.log', echo=False)
    executor = fake.FakeExecutor(scenario)
    tree = fake.FakeTree(ROOT, scenario, params_for=params_for)
    tree.cycle = cycle
    run = runner.Runner(tmp_path / 'loop', cycle, executor=executor, review=fake.FakeReview(scenario), tree=tree,
                        log=log, poll_s=0, sleep=sleep or (lambda s: None))
    tree.pins_for = fake.pins_from_state(run)
    return run


def lines(run):
    return [strip_stamp(x) for x in (run.root / 'loop.log').read_text().splitlines()]


def drive(run):
    run.bind('open', 101)
    result = run.run()
    if result == 'await':
        run.bind('pins', 102)
        result = run.run()
    return result


def test_full_cycle_pass_seals_receipts_and_logs_watcher_lines(tmp_path):
    run = make_runner(tmp_path, fake.Scenario())
    assert drive(run) == 'closed'
    state = run.load()
    assert state['closed']['outcome'] == 'PASS'
    for stage in FULL:
        assert (run.dir / f'{stage}.json').exists() or stage == 'release'
    assert (run.dir / 'release.json').exists() and (run.dir / 'proposed-c02.params.json').exists()
    receipt = read_json(run.dir / 'dev.json')
    assert receipt['review']['head'] == 'b' * 40 and receipt['run']['main'] == 'f' * 40 and receipt['outcome'] == 'PASS'
    assert receipt['started'] and receipt['ended'] and 'elapsed_s_this_session' in receipt
    log = lines(run)
    assert all(EVENT_RE.match(x) for x in log)
    assert log[-1] == 'QUEUE DONE loop-c01'
    loop = read_json(run.root / 'loop.json')
    assert loop['best']['cycle'] == 1 and loop['data_roots'][0]['name'] == 'loop-c01'
    # train_value received this cycle's sealed data pin; the screen named the pin-fill PR and head
    starts = {(s['stage'], s['step']): s['argv'] for s in run.executor.started}
    pin = state['stages']['datagen']['seal_sha256']
    assert f'loop-c01={pin}' in starts[('train_value', 'train')]
    assert '--pr' in starts[('dev', 'screen')] and '102' in starts[('dev', 'screen')]


def test_sealed_results_are_never_rerun(tmp_path):
    run = make_runner(tmp_path, fake.Scenario())
    assert drive(run) == 'closed'
    n = len(run.executor.started)
    assert run.run() == 'closed' and len(run.executor.started) == n


def test_fail_path_carries_data_into_the_next_cycle(tmp_path):
    run = make_runner(tmp_path, fake.Scenario(outcomes={'gate_value': 'FAIL'}))
    assert drive(run) == 'closed'
    assert run.load()['closed']['outcome'] == 'FAIL'
    assert not any(s['stage'] in ('train_head', 'dev') for s in run.executor.started)
    proposal = read_json(run.dir / 'proposed-c02.params.json')
    assert 'loop-c01' in proposal['train']['roots'] and proposal['best']['arm'] == 't16v3'
    # cycle 2 renders from exactly that proposal and runs
    run2 = make_runner(tmp_path, fake.Scenario(), cycle=2, params_for=lambda c, pins: dict(proposal, pins=pins))
    assert drive(run2) == 'closed'
    value = [s['argv'] for s in run2.executor.started if (s['stage'], s['step']) == ('train_value', 'train')][0]
    assert '--pin-root' in value


@pytest.mark.parametrize('verdict', [None, 'HOLD'])
def test_missing_or_hold_review_runs_nothing(tmp_path, verdict):
    scenario = fake.Scenario(reviews={'open': verdict, 'pins': 'PASS'})
    run = make_runner(tmp_path, scenario)
    assert run.run() == 'await'  # no PR bound at all
    assert lines(run)[-1].startswith('AWAIT loop-c01-review_open: no PR bound')
    run.bind('open', 101)
    assert run.run() == 'await' and run.executor.started == []
    assert 'review_open' not in run.outcomes(run.load())


def test_pin_fill_review_missing_stops_before_screens(tmp_path):
    scenario = fake.Scenario(reviews={'open': 'PASS', 'pins': 'HOLD'})
    run = make_runner(tmp_path, scenario)
    run.bind('open', 101)
    assert run.run() == 'await'
    run.bind('pins', 102)
    assert run.run() == 'await'
    assert not any(s['stage'] in ('dev', 'heldout') for s in run.executor.started)


def test_pushed_commit_after_review_stops_the_next_stage(tmp_path):
    scenario = fake.Scenario()
    run = make_runner(tmp_path, scenario)
    run.bind('open', 101)

    def move_head(s):
        run.review.heads[101] = 'c' * 40
    scenario.slow[('datagen', 'generate')] = 1
    run.sleep = move_head
    assert run.run() == 'stopped'  # the running producers finish; the next session (sync) refuses the moved head
    state = run.load()
    assert state['stages']['datagen']['status'] == 'stopped' and 'train_value' not in state['stages']
    assert 'head moved' in lines(run)[-2]
    assert not any(s['step'] == 'sync' for s in run.executor.started)
    assert not any(s['stage'] == 'train_value' for s in run.executor.started)


def test_resume_reattaches_instead_of_restarting(tmp_path):
    scenario = fake.Scenario(slow={('train_value', 'train'): 3})
    run = make_runner(tmp_path, scenario)
    run.bind('open', 101)

    def crash(s):
        raise Interrupted
    run.sleep = crash
    with pytest.raises(Interrupted):
        run.run()  # the runner dies while training runs
    starts = [s for s in run.executor.started if (s['stage'], s['step']) == ('train_value', 'train')]
    assert len(starts) == 1 and run.load()['stages']['train_value']['status'] == 'running'
    run.sleep = lambda s: None
    executor = run.executor
    run2 = make_runner(tmp_path, scenario)
    run2.executor = executor  # same live sessions
    assert run2.run() == 'await'  # review_open stays sealed; the pin-fill PR is next
    run2.bind('pins', 102)
    assert run2.run() == 'closed'
    assert len([s for s in executor.started if (s['stage'], s['step']) == ('train_value', 'train')]) == 1


def test_operational_failure_retries_once_then_refuses(tmp_path):
    scenario = fake.Scenario(rc={('train_value', 'train'): 1})
    run = make_runner(tmp_path, scenario)
    run.bind('open', 101)
    assert run.run() == 'stopped'
    entry = run.load()['stages']['train_value']
    assert entry['status'] == 'stopped' and entry['attempt'] == 1
    assert run.run() == 'stopped'
    assert run.run() == 'stopped'
    assert 'attempts used' in lines(run)[-2]
    argvs = [s['argv'] for s in run.executor.started if (s['stage'], s['step']) == ('train_value', 'train')]
    assert len(argvs) == 2 and any(a.endswith('-a1') for a in argvs[0]) and any(a.endswith('-a2') for a in argvs[1])


def test_retry_after_transient_failure_seals(tmp_path):
    scenario = fake.Scenario(rc={('dev', 'screen'): 1})
    run = make_runner(tmp_path, scenario)
    assert drive(run) == 'stopped'
    scenario.rc.clear()
    assert run.run() == 'closed'
    assert read_json(run.dir / 'dev.json')['attempt'] == 2


def test_guard_refusal_uses_no_attempt(tmp_path):
    scenario = fake.Scenario(intrusions=[(45000000, 45000001, 'foreign.json')])
    run = make_runner(tmp_path, scenario)
    run.bind('open', 101)
    assert run.run() == 'stopped'
    assert 'seed reservation intruded' in lines(run)[-2]
    assert run.load()['stages']['datagen']['attempt'] == 0 and run.executor.started == []


def test_missing_prerequisite_flag_stops(tmp_path):
    run = make_runner(tmp_path, fake.Scenario(missing_flags=('--stream',)))
    run.bind('open', 101)
    assert run.run() == 'stopped'
    assert 'prerequisite missing' in lines(run)[-2]
    assert not any((s['stage'], s['step']) == ('train_value', 'train') for s in run.executor.started)


def test_hold_pauses_datagen_after_its_shard_and_resume_lifts_only_our_marker(tmp_path):
    scenario = fake.Scenario(slow={('datagen', 'generate'): 2})
    run = make_runner(tmp_path, scenario)
    run.bind('open', 101)

    def pause(s):
        (run.root / 'hold').write_text('shard\n')
    run.sleep = pause
    assert run.run() == 'held'
    assert lines(run)[-1] == 'QUEUE STOPPED loop-c01'
    markers = {k: v for k, v in run.executor.files.items() if k[1].endswith('/HOLD')}
    assert len(markers) == 2 and all(v.startswith('shard loop-c01 runner pause') for v in markers.values())
    other = next(iter(markers))
    run.executor.files[other] = 'manual hold by Jerry'  # never ours to remove
    (run.root / 'hold').unlink()
    run.sleep = lambda s: None
    run.release_producer_holds(run.load())
    assert run.executor.files.get(other) == 'manual hold by Jerry'
    assert sum(1 for k in run.executor.files if k[1].endswith('/HOLD')) == 1


def test_cycle_one_as_declared_trains_on_the_host_roots_without_datagen(tmp_path):
    run = make_runner(tmp_path, fake.Scenario(), params_for=lambda c, pins: fake.fake_params(ROOT, c, pins, datagen=False))
    assert drive(run) == 'closed'
    state = run.load()
    assert state['closed']['outcome'] == 'PASS' and 'datagen' not in state['stages']
    assert state['datagen_enabled'] is False and state['closed']['data_root'] is None
    starts = {(s['stage'], s['step']): s['argv'] for s in run.executor.started}
    assert not any(stage == 'datagen' for stage, _ in starts)
    assert ('train_value', 'prepare') in starts and '--pin-root' not in starts[('train_value', 'train')]
    head = starts[('train_head', 'train')]
    i = head.index('--search-records')
    assert head[i + 1:i + 3] == ['/Users/jeryyu/catan-rank/runs/value-data-r19-500k-ultra',
                                 '/Users/jeryyu/catan-rank/runs/value-data-r19-500k-mini'] and head[i + 3] == '--trunk-run'
    assert read_json(run.root / 'loop.json')['data_roots'] == []
    proposal = read_json(run.dir / 'proposed-c02.params.json')
    assert proposal['datagen'] is None and 'cycle_roots' not in proposal['train']
    assert {'r19_500k_ultra', 'r19_500k_mini'} <= set(proposal['train']['roots'])


def test_machine_skips_datagen_only_when_disabled():
    step = machine.decide({'review_open': 'PASS'}, True, datagen_enabled=False)
    assert step.stage == 'train_value'
    assert machine.decide({'review_open': 'PASS'}, True).stage == 'datagen'
    with pytest.raises(ValueError, match='generates no data'):
        machine.decide({'review_open': 'PASS', 'datagen': 'DONE'}, True, datagen_enabled=False)


def test_dry_run_cli_without_datagen_in_cycle_one(tmp_path):
    assert learning_loop.main(['dry-run', '--root', str(tmp_path / 'dry'), '--cycles', '2', '--no-datagen']) == 0
    loop = read_json(tmp_path / 'dry' / 'loop.json')
    assert [c['outcome'] for c in loop['closed']] == ['PASS', 'PASS']
    assert [r['name'] for r in loop['data_roots']] == ['loop-c02']


def test_dry_run_cli(tmp_path, capsys):
    assert learning_loop.main(['dry-run', '--root', str(tmp_path / 'dry'), '--cycles', '2',
                               '--outcomes', 'heldout=FAIL']) == 0
    loop = read_json(tmp_path / 'dry' / 'loop.json')
    assert [c['outcome'] for c in loop['closed']] == ['FAIL', 'FAIL']
    assert [r['name'] for r in loop['data_roots']] == ['loop-c01', 'loop-c02']
    assert '"result": "closed"' in capsys.readouterr().out


def test_review_delta_outside_the_cycle_files_is_refused(tmp_path):
    run = make_runner(tmp_path, fake.Scenario())
    run.tree.changed = lambda head: ['experiments/loop/cycles/c01.params.json', 'scripts/value_arms.py']
    run.bind('open', 101)
    assert run.run() == 'stopped'
    assert 'outside the open delta' in lines(run)[-2] and run.executor.started == []


def test_pin_fill_must_match_the_gated_composition(tmp_path):
    run = make_runner(tmp_path, fake.Scenario(outcomes={'gate_head': 'FAIL'}))
    honest = run.tree.pins_for
    run.tree.pins_for = lambda c: (lambda p: p and dict(p, value=dict(p['value'], train_seal_sha256='0' * 64)))(honest(c))
    assert drive(run) == 'stopped'
    assert 'does not name the sealed train_value receipt' in lines(run)[-2]
    assert not any(s['stage'] == 'dev' for s in run.executor.started)


# ------------------------------------------------------------- Codex HOLD @bd0ce48e regressions

def test_lost_rc_after_a_computed_fail_preserves_the_fail(tmp_path):
    scenario = fake.Scenario(outcomes={'dev': 'FAIL'}, lost={('dev', 'screen')})
    run = make_runner(tmp_path, scenario)
    result = drive(run)
    scenario.outcomes['dev'] = 'PASS'  # a re-run would now "pass": it must never happen
    scenario.lost.clear()
    for _ in range(3):
        if result == 'closed':
            break
        result = run.run()
    assert result == 'closed'
    closed = run.load()['closed']
    assert closed['outcome'] == 'FAIL' and closed['reason'] == 'dev'
    assert len([s for s in run.executor.started if (s['stage'], s['step']) == ('dev', 'screen')]) == 1
    assert read_json(run.dir / 'dev.json')['outcome'] == 'FAIL'


def test_stopped_attempt_with_a_computed_verdict_is_sealed_not_retried(tmp_path):
    # the verdict appears only after the runner gave up on the attempt (e.g. rc file unreadable, session gone)
    scenario = fake.Scenario(outcomes={'dev': 'FAIL'}, rc={('dev', 'screen'): 1})
    run = make_runner(tmp_path, scenario)
    assert drive(run) == 'stopped'
    entry = run.load()['stages']['dev']
    loc = entry['results']['1']
    run.executor.files[(loc['host'], loc['path'])] = json.dumps(
        {'verdict': 'FAIL', 'gates': {'F-gs': {'pass': False}}})
    scenario.rc.clear()
    scenario.outcomes['dev'] = 'PASS'
    assert run.run() == 'closed'
    assert run.load()['closed']['outcome'] == 'FAIL'
    assert len([s for s in run.executor.started if (s['stage'], s['step']) == ('dev', 'screen')]) == 1


def test_ambiguous_result_evidence_refuses_any_retry(tmp_path):
    scenario = fake.Scenario(lost={('dev', 'screen')}, corrupt={('dev', 'screen')})
    run = make_runner(tmp_path, scenario)
    assert drive(run) == 'stopped'
    scenario.lost.clear()
    scenario.corrupt.clear()
    assert run.run() == 'stopped' and run.run() == 'stopped'
    assert run.load()['stages']['dev']['status'] == 'refused'
    assert len([s for s in run.executor.started if (s['stage'], s['step']) == ('dev', 'screen')]) == 1


def test_pause_then_resume_reuses_the_attempt_and_advances(tmp_path):
    scenario = fake.Scenario(slow={('datagen', 'generate'): 1}, rc={('datagen', 'generate'): 4})
    run = make_runner(tmp_path, scenario)
    run.bind('open', 101)

    def pause(s):
        (run.root / 'hold').write_text('shard\n')
    run.sleep = pause
    assert run.run() == 'held'
    entry = run.load()['stages']['datagen']
    assert entry['attempt'] == 1 and entry['status'] == 'running'
    gen = {k: v for k, v in entry['jobs'].items() if k.startswith('generate-')}
    assert len(gen) == 2 and all(v.get('paused') and 'handle' not in v for v in gen.values())
    (run.root / 'hold').unlink()
    run.release_producer_holds(run.load())
    scenario.rc.clear()
    run.sleep = lambda s: None
    assert run.run() == 'await'  # datagen sealed, training and gates ran, waiting on the pin-fill PR
    state = run.load()
    assert state['stages']['datagen']['status'] == 'sealed' and state['stages']['datagen']['attempt'] == 1
    assert state['stages']['gate_value']['outcome'] == 'PASS'
    assert len([s for s in run.executor.started if (s['stage'], s['step']) == ('datagen', 'generate')]) == 4


def test_each_new_producer_session_rechecks_the_review(tmp_path):
    scenario = fake.Scenario(unsealed_sessions={('datagen', 'generate'): 1}, slow={('datagen', 'generate'): 1})
    run = make_runner(tmp_path, scenario)
    run.bind('open', 101)

    def move_head(s):
        run.review.heads[101] = 'c' * 40
    run.sleep = move_head
    assert run.run() == 'stopped'
    assert 'head moved' in lines(run)[-2]
    assert len([s for s in run.executor.started if (s['stage'], s['step']) == ('datagen', 'generate')]) == 2


def test_value_gate_renders_machine_readable_tests(tree):
    set_params(tree, fake.fake_params(ROOT, 1, None))
    value = render.render(tree, 1, 'open')['experiments/loop/c01/loop-c01-value.json']
    tests = value['gate']['tests']
    assert tests['new_test'] == {'roots': ['loop-c01'], 'auc_lcb_gt': -0.005, 'note': tests['new_test']['note']}
    assert tests['gs_table']['roots'] == ['loop-c01'] and tests['gs_table']['lineups'] == ['gs3']
    assert tests['gs_table']['auc_point_gt'] == 0.0 and 'auc_lcb_gt' not in tests['gs_table']
    assert tests['fixed']['roots'] == ['t13_v3', 't14b_v3'] and tests['fixed']['auc_lcb_gt'] == -0.005
    assert value['new_root']['name'] == 'loop-c01'
    for t in tests.values():
        assert isinstance(t['roots'], list) and all(r in value['roots'] or r == 'loop-c01' for r in t['roots'])


# ------------------------------------------------------------- Codex HOLD @eab71c14 regressions

def test_truncated_merged_seal_refuses_and_training_never_starts(tmp_path):
    run = make_runner(tmp_path, fake.Scenario())
    rank = fake.fake_params(ROOT, 1, None)['hosts']['ultra']['rank']
    run.executor.files[('ultra', f'{rank}/loop-c01-datagen/MERGED.json')] = '{"slices": ["a'  # truncated leftover
    assert drive(run) == 'stopped'
    state = run.load()
    assert state['stages']['datagen']['status'] == 'refused'
    assert 'train_value' not in state['stages']
    assert not any(s['stage'] == 'train_value' for s in run.executor.started)
    assert run.run() == 'stopped'  # and it stays refused


def seal_runner(tmp_path):
    run = make_runner(tmp_path, fake.Scenario())
    state = {'params_open': {'train': {'value_arm': 'loop_c01_value', 'head_arm': 'loop_c01_head'}}}
    return run, state


def put(run, path, obj):
    run.executor.files[('ultra', path)] = obj if isinstance(obj, str) else json.dumps(obj)


@pytest.mark.parametrize('merged, slices', [
    ({}, {}),
    ({'slices': ['a', 'b'], 'done_sha256': {'a': 'x'}}, {'a': '{}', 'b': '{}'}),           # a slice unbound
    ({'slices': ['a', 'a'], 'done_sha256': {'a': None}}, {'a': '{}'}),                    # duplicated slice
    ({'slices': ['a'], 'done_sha256': {'a': '0' * 64}}, {'a': '{"kind": "done"}'}),       # digest differs
    ({'slices': ['a'], 'done_sha256': {'a': '0' * 64}}, {}),                              # slice DONE missing
])
def test_malformed_merged_seals_are_ambiguous(tmp_path, merged, slices):
    run, state = seal_runner(tmp_path)
    loc = {'host': 'ultra', 'path': '/r/loop-c01-datagen/MERGED.json'}
    put(run, loc['path'], merged)
    for name, text in slices.items():
        put(run, f'/r/loop-c01-datagen/{name}/DONE.json', text)
    with pytest.raises(runner.Ambiguous):
        run.result_at('seal', loc, stage='datagen', state=state)


def test_wellformed_merged_seal_is_accepted(tmp_path):
    run, state = seal_runner(tmp_path)
    loc = {'host': 'ultra', 'path': '/r/loop-c01-datagen/MERGED.json', 'cwd': '/clone'}
    put(run, '/r/loop-c01-datagen-ultra/DONE.json', {'kind': runner.PRODUCER_DONE_KIND})
    step = {'name': 'merge', 'internal': 'write_merged', 'host': 'ultra', 'out': loc['path'],
            'slices': [{'path': '/r/loop-c01-datagen-ultra', 'check': {'cwd': '/clone', 'argv': ['check']}}]}
    lock_plan(run, step)
    put(run, loc['path'], run.expected_merged(step))
    assert run.result_at('seal', loc, stage='datagen', state=state)[0] == 'DONE'


def lock_plan(run, step):
    run.dir.mkdir(parents=True, exist_ok=True)
    (run.dir / 'plan.json').write_text(json.dumps({'stages': {'datagen': {'steps': [step]}}}))


GOOD_DONE = {'kind': 'value-stream-done', 'arm': 'loop_c01_value', 'model_sha256': '5' * 64,
             'receipt_sha256': '6' * 64, 'smoke': False}


@pytest.mark.parametrize('change', [
    {'kind': 'search-head-done'}, {'arm': 'loop_c02_value'}, {'model_sha256': None}, {'receipt_sha256': 'abc'},
    {'smoke': True}, {'smoke': None}])
def test_trainer_seals_must_be_this_cycles_artifact(tmp_path, change):
    run, state = seal_runner(tmp_path)
    loc = {'host': 'ultra', 'path': '/r/loop-c01-value-a1/DONE.json'}
    put(run, loc['path'], dict(GOOD_DONE, **change))
    with pytest.raises(runner.Ambiguous):
        run.result_at('seal', loc, stage='train_value', state=state)
    put(run, loc['path'], GOOD_DONE)
    assert run.result_at('seal', loc, stage='train_value', state=state)[0] == 'DONE'


def test_malformed_seal_in_the_recovery_path_refuses(tmp_path):
    scenario = fake.Scenario(rc={('train_value', 'train'): 1})
    run = make_runner(tmp_path, scenario)
    run.bind('open', 101)
    assert run.run() == 'stopped'
    loc = run.load()['stages']['train_value']['results']['1']
    put(run, loc['path'], dict(GOOD_DONE, smoke=True))
    scenario.rc.clear()
    assert run.run() == 'stopped'
    assert run.load()['stages']['train_value']['status'] == 'refused'
    assert len([s for s in run.executor.started if (s['stage'], s['step']) == ('train_value', 'train')]) == 1


@pytest.mark.parametrize('gates', [{'F-gs': {}}, None, {'F-gs': None}, {'F-gs': {'pass': 'false'}},
                                   {'F-gs': {'pass': 0}}, {}, []])
def test_screen_verdicts_need_a_boolean_gate_record(tmp_path, gates):
    run, state = seal_runner(tmp_path)
    loc = {'host': 'ultra', 'path': '/r/verdict.json', 'rule': 'screen', 'gate': 'F-gs'}
    put(run, loc['path'], {'verdict': 'FAIL', 'gates': gates})
    with pytest.raises(runner.Ambiguous):
        run.result_at('screen', loc, stage='dev', state=state)
    put(run, loc['path'], {'verdict': 'FAIL', 'gates': {'F-gs': {'pass': False}}})
    assert run.result_at('screen', loc, stage='dev', state=state)[0] == 'FAIL'



# ------------------------------------------------------------- Codex HOLD @83a1bb8e regressions

def local_executor(tmp_path):
    return runner.TmuxExecutor({'local': {'ssh': None, 'home': str(tmp_path), 'uv_python': [sys.executable]}},
                               'local')


def test_tmux_read_distinguishes_missing_from_unreadable(tmp_path):
    from loop.common import ReadFailed
    ex = local_executor(tmp_path)
    assert ex.read('local', str(tmp_path / 'absent.json')) is None
    (tmp_path / 'f.json').write_text('{"a": 1}')
    assert ex.read('local', str(tmp_path / 'f.json')) == '{"a": 1}'
    (tmp_path / 'MERGED.json').mkdir()  # a directory where the seal should be
    with pytest.raises(ReadFailed):
        ex.read('local', str(tmp_path / 'MERGED.json'))
    (tmp_path / 'dangling').symlink_to(tmp_path / 'nowhere')
    with pytest.raises(ReadFailed):
        ex.read('local', str(tmp_path / 'dangling'))
    locked = tmp_path / 'locked.json'
    locked.write_text('{}')
    locked.chmod(0)
    try:
        if not os.access(locked, os.R_OK):  # (root can read anything)
            with pytest.raises(ReadFailed):
                ex.read('local', str(locked))
    finally:
        locked.chmod(0o644)


def test_unreadable_evidence_in_recovery_stops_without_a_new_attempt(tmp_path):
    scenario = fake.Scenario(rc={('dev', 'screen'): 1})
    run = make_runner(tmp_path, scenario)
    assert drive(run) == 'stopped'
    loc = run.load()['stages']['dev']['results']['1']
    scenario.rc.clear()
    scenario.unreadable.add((loc['host'], loc['path']))
    assert run.run() == 'stopped' and run.run() == 'stopped'
    entry = run.load()['stages']['dev']
    assert entry['status'] == 'stopped' and entry['attempt'] == 1 and 'cannot be read' in entry['reason']
    assert len([s for s in run.executor.started if (s['stage'], s['step']) == ('dev', 'screen')]) == 1
    scenario.unreadable.clear()  # once it reads as absent, the retry is legitimate
    assert run.run() == 'closed'


def test_aliased_slices_are_refused(tmp_path):
    import hashlib
    run, state = seal_runner(tmp_path)
    loc = {'host': 'ultra', 'path': '/r/loop-c01-datagen/MERGED.json', 'cwd': '/clone'}
    done = '{"kind": "done"}'
    put(run, '/r/loop-c01-datagen/a/DONE.json', done)
    put(run, '/r/loop-c01-datagen/./a/DONE.json', done)  # the same file, reached through the alias
    digest = hashlib.sha256(done.encode()).hexdigest()
    put(run, loc['path'], {'slices': ['a', './a'], 'done_sha256': {'a': digest, './a': digest}})
    with pytest.raises(runner.Ambiguous):
        run.result_at('seal', loc, stage='datagen', state=state)


def test_host_root_check_uses_row_stream_and_rejects_symlink_aliases(tmp_path):
    import hashlib
    ex = local_executor(tmp_path)
    root = tmp_path / 'loop-c01-datagen'
    (root / 'a').mkdir(parents=True)
    (root / 'a' / 'DONE.json').write_text('{"kind": "done"}')
    digest = hashlib.sha256(b'{"kind": "done"}').hexdigest()
    (root / 'b').symlink_to(root / 'a')
    (root / 'MERGED.json').write_text(json.dumps({'slices': ['a', 'b'], 'done_sha256': {'a': digest, 'b': digest}}))
    with pytest.raises(runner.Ambiguous, match='one directory'):
        ex.verify_root('local', str(ROOT), str(root))
    (root / 'b').unlink()
    (root / 'MERGED.json').write_text(json.dumps({'slices': ['a'], 'done_sha256': {'a': digest}}))
    checked = ex.verify_root('local', str(ROOT), str(root))
    assert checked['kind'] == 'MERGED.json' and checked['dirs'] == [str((root / 'a').resolve())]



# ------------------------------------------------------------- Codex HOLD @59105326 regression

def test_tmux_read_refuses_a_result_behind_an_unsearchable_parent(tmp_path):
    from loop.common import ReadFailed
    ex = local_executor(tmp_path)
    parent = tmp_path / 'run-a1'
    parent.mkdir()
    (parent / 'verdict.json').write_text('{"verdict": "FAIL"}')
    parent.chmod(0)
    try:
        if os.access(parent, os.X_OK):
            pytest.skip('running as a user that bypasses directory permissions')
        with pytest.raises(ReadFailed):
            ex.read('local', str(parent / 'verdict.json'))
        with pytest.raises(ReadFailed):  # even a name that does not exist cannot be confirmed absent in there
            ex.read('local', str(parent / 'missing.json'))
    finally:
        parent.chmod(0o755)
    assert ex.read('local', str(parent / 'verdict.json')) == '{"verdict": "FAIL"}'
    assert ex.read('local', str(parent / 'missing.json')) is None
    assert ex.read('local', str(tmp_path / 'no-such-dir' / 'x.json')) is None



# ------------------------------------------------------------- runner-written MERGED.json (template change)

def two_host_slices(tmp_path):
    ultra, mini_origin = tmp_path / 'ultra' / 'loop-c01-datagen-ultra', tmp_path / 'mini' / 'loop-c01-datagen-mini'
    mirror = tmp_path / 'ultra' / 'loop-c01-datagen-mini'
    for d, host in ((ultra, 'ultra'), (mini_origin, 'mini'), (mirror, 'mini')):
        d.mkdir(parents=True)
        (d / 'DONE.json').write_text(json.dumps({'kind': runner.PRODUCER_DONE_KIND, 'host': host}))
    ex = runner.TmuxExecutor({h: {'ssh': None, 'home': str(tmp_path), 'uv_python': [sys.executable]}
                              for h in ('ultra', 'mini')}, 'mini')
    run = runner.Runner(tmp_path / 'loop', 1, executor=ex, log=EventLog(tmp_path / 'loop' / 'loop.log', echo=False))
    out = tmp_path / 'ultra' / 'loop-c01-datagen' / 'MERGED.json'
    ok = {'cwd': str(tmp_path), 'argv': [sys.executable, '-c', 'pass']}  # stands in for a passing producer check
    step = {'name': 'merge', 'internal': 'write_merged', 'host': 'ultra', 'out': str(out),
            'slices': [{'path': str(ultra), 'origin': {'host': 'ultra', 'path': str(ultra)}, 'check': ok},
                       {'path': str(mirror), 'origin': {'host': 'mini', 'path': str(mini_origin)}, 'check': ok}]}
    lock_plan(run, step)
    return run, step, out, mirror


def test_runner_written_merged_is_accepted_by_main_row_stream(tmp_path):
    import hashlib
    import row_stream
    run, step, out, _ = two_host_slices(tmp_path)
    assert run.write_merged(step) == 'written'
    dirs, seal, kind = row_stream.root_slices(out.parent)
    assert kind == 'MERGED.json' and seal == hashlib.sha256(out.read_bytes()).hexdigest() and len(dirs) == 2
    assert run.write_merged(step) == 'written'  # a resumed merge of the same seals is a no-op
    loc = {'host': 'ultra', 'path': str(out), 'cwd': str(ROOT)}
    assert run.result_at('seal', loc, stage='datagen', state={})[0] == 'DONE'  # the runner's own seal check


def test_tampered_slice_refuses_the_merge(tmp_path):
    run, step, out, mirror = two_host_slices(tmp_path)
    (mirror / 'DONE.json').write_text(json.dumps({'kind': runner.PRODUCER_DONE_KIND, 'host': 'tampered'}))
    with pytest.raises(runner.Ambiguous, match='differs from its origin'):
        run.write_merged(step)
    assert not out.exists()


def test_slice_tampered_after_the_merge_refuses_the_seal(tmp_path):
    import row_stream
    run, step, out, mirror = two_host_slices(tmp_path)
    run.write_merged(step)
    (mirror / 'DONE.json').write_text('{"kind": "tampered"}')
    with pytest.raises(ValueError):
        row_stream.root_slices(out.parent)
    loc = {'host': 'ultra', 'path': str(out), 'cwd': str(ROOT)}
    with pytest.raises(runner.Ambiguous):
        run.result_at('seal', loc, stage='datagen', state={})


def test_unsealed_or_foreign_slice_refuses_the_merge(tmp_path):
    run, step, out, mirror = two_host_slices(tmp_path)
    (mirror / 'DONE.json').unlink()
    with pytest.raises(runner.Ambiguous, match='not sealed'):
        run.write_merged(step)
    run, step, out, mirror = two_host_slices(tmp_path / 'b')
    for d in (mirror, Path(step['slices'][1]['origin']['path'])):
        (d / 'DONE.json').write_text('{"kind": "something-else"}')
    with pytest.raises(runner.Ambiguous, match='producer seal'):
        run.write_merged(step)



# ------------------------------------------------------------- Codex HOLD @ff57beba regressions

def test_mirror_missing_a_shard_behind_an_unchanged_done_never_merges(tmp_path):
    run, step, out, mirror = two_host_slices(tmp_path)
    # the real producer seal checker: the fixture's DONE.json names no sealed shards, as a mirror that lost one
    step['slices'][1]['check'] = {'cwd': str(ROOT), 'argv': [sys.executable, 'scripts/onpolicy_rows.py',
                                                             '--check-seal', '--out', str(mirror)]}
    lock_plan(run, step)
    with pytest.raises(runner.Ambiguous, match='producer seal check refuses'):
        run.write_merged(step)
    assert not out.exists()


def test_one_slice_merged_is_refused_for_a_two_host_plan_in_recovery(tmp_path):
    import hashlib
    run, step, out, mirror = two_host_slices(tmp_path)
    ultra = step['slices'][0]['path']
    done = (Path(ultra) / 'DONE.json').read_bytes()
    out.parent.mkdir(parents=True)
    out.write_text(json.dumps({'kind': runner.MERGED_KIND, 'cycle': 1, 'slices': [ultra],
                               'done_sha256': {ultra: hashlib.sha256(done).hexdigest()}}, indent=1) + '\n')
    loc = {'host': 'ultra', 'path': str(out), 'cwd': str(ROOT)}
    with pytest.raises(runner.Ambiguous, match='locked step implies'):
        run.result_at('seal', loc, stage='datagen', state={})
    with pytest.raises(runner.Ambiguous):  # and the write path never replaces it
        run.write_merged(step)


def test_reordered_slices_are_refused(tmp_path):
    run, step, out, mirror = two_host_slices(tmp_path)
    expected = json.loads(run.expected_merged(step))
    expected['slices'].reverse()
    out.parent.mkdir(parents=True)
    out.write_text(json.dumps(expected, indent=1) + '\n')
    loc = {'host': 'ultra', 'path': str(out), 'cwd': str(ROOT)}
    with pytest.raises(runner.Ambiguous):
        run.result_at('seal', loc, stage='datagen', state={})


def test_recovery_recomputes_the_merge_before_sealing_datagen(tmp_path):
    scenario = fake.Scenario()
    run = make_runner(tmp_path, scenario)
    rank = fake.fake_params(ROOT, 1, None)['hosts']['ultra']['rank']
    scenario.bad_slices.add(f'{rank}/loop-c01-datagen-mini')
    run.bind('open', 101)
    assert run.run() == 'stopped'
    assert run.load()['stages']['datagen']['status'] == 'refused'
    assert ('ultra', f'{rank}/loop-c01-datagen/MERGED.json') not in run.executor.files
    assert not any(s['stage'] == 'train_value' for s in run.executor.started)


# ---------------------------------------------------- pin-fill review: sealed checkpoint, params identity, source repo

def _pins_stop(run, match):
    assert drive(run) == 'stopped'
    assert match in '\n'.join(lines(run)[-3:]), lines(run)[-3:]
    assert not any(s['stage'] in ('dev', 'heldout') for s in run.executor.started)


@pytest.mark.parametrize('edit,match', [
    (lambda p: dict(p, pt_sha256='a' * 64), 'is not the sealed DONE.json model_sha256'),
    (lambda p: {k: v for k, v in p.items() if k != 'pt_sha256'}, 'is not the sealed DONE.json model_sha256'),
    (lambda p: dict(p, pt=p['pt'].replace('-value-a1/', '-value-a2/')), "is not the sealed attempt's checkpoint"),
])
def test_pin_fill_value_checkpoint_must_be_the_sealed_model(tmp_path, edit, match):
    """Codex board issuecomment-7841553515: pins.value.pt and pt_sha256 must be what the sealed train_value DONE binds."""
    run = make_runner(tmp_path, fake.Scenario())
    honest = run.tree.pins_for
    run.tree.pins_for = lambda c: (lambda p: p and dict(p, value=edit(p['value'])))(honest(c))
    _pins_stop(run, match)


def test_pin_fill_refuses_when_the_sealed_done_bytes_changed(tmp_path):
    run = make_runner(tmp_path, fake.Scenario())
    run.bind('open', 101)
    assert run.run() == 'await'
    receipt = read_json(run.dir / 'train_value.json')
    host = run.plan(run.load())['stages']['train_value']['seal']['host']
    run.executor.files[(host, receipt['result_path'])] += ' '
    run.bind('pins', 102)
    assert run.run() == 'stopped' and 'bytes differ from the sealed train_value' in '\n'.join(lines(run)[-3:])
    del run.executor.files[(host, receipt['result_path'])]
    assert run.run() == 'stopped' and 'is missing or its bytes differ' in '\n'.join(lines(run)[-3:])
    assert not any(s['stage'] == 'dev' for s in run.executor.started)


@pytest.mark.parametrize('opened,filled', [('pytorch', 'accel'), ('accel', 'pytorch')])
def test_pin_fill_cannot_change_the_comparator_or_any_open_param(tmp_path, opened, filled):
    """Codex board issuecomment-7842307806: only top-level pins may change between the two reviews."""
    def backend(params, name):
        sc = {k: v for k, v in params['screens'].items() if k != 'gs_accel_binary_sha256'}
        if name == 'accel':
            sc['gs_accel_binary_sha256'] = fake.fake_params(ROOT, 1, None)['screens']['gs_accel_binary_sha256']
        return dict(params, screens=dict(sc, gs_backend=name))

    def params_for(c, pins):
        return backend(fake.fake_params(ROOT, c, pins), filled if pins else opened)
    run = make_runner(tmp_path, fake.Scenario(), params_for=params_for)
    _pins_stop(run, "change ['screens'] outside pins")
    same = make_runner(tmp_path / 'control', fake.Scenario(),
                       params_for=lambda c, pins: backend(fake.fake_params(ROOT, c, pins), opened))
    assert drive(same) == 'closed'


def test_review_open_refuses_a_missing_source_repo(tmp_path):
    path = '/Users/jeryyu/Projects/catan-ai-loop/scripts/prepare_screen_clone.py'
    run = make_runner(tmp_path, fake.Scenario(missing_paths={path}))
    run.bind('open', 101)
    assert run.run() == 'stopped' and 'source_repo has no' in lines(run)[-2]
    assert run.executor.started == [] and not (run.dir / 'plan.json').exists()


def test_git_tree_fetch_verifies_the_pr_head_not_main(tmp_path):
    """Codex HOLD on #618: a combined fetch put main first in FETCH_HEAD. Real local Git, distinct main and PR tips."""
    import subprocess

    def git(cwd, *args):
        return subprocess.run(['git', '-C', str(cwd), *args], check=True, capture_output=True, text=True).stdout.strip()

    def commit(repo, name):
        (repo / name).write_text(name)
        git(repo, 'add', name)
        git(repo, '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q', '-m', name)
        return git(repo, 'rev-parse', 'HEAD')

    work, origin, clone = tmp_path / 'work', tmp_path / 'origin.git', tmp_path / 'clone'
    work.mkdir()
    git(work, 'init', '-q', '-b', 'main')
    base = commit(work, 'base')
    git(tmp_path, 'init', '-q', '--bare', str(origin))
    git(work, 'push', '-q', str(origin), 'main')
    git(tmp_path, 'clone', '-q', str(origin), str(clone))
    git(work, 'checkout', '-q', '-b', 'pr')
    pr_head = commit(work, 'declaration')
    git(work, 'push', '-q', str(origin), f'{pr_head}:refs/pull/7/head')
    git(work, 'checkout', '-q', 'main')
    main_head = commit(work, 'later main')
    git(work, 'push', '-q', str(origin), 'main')
    assert len({base, pr_head, main_head}) == 3
    tree = runner.GitTree(clone)
    tree.fetch(7, pr_head)                                                      # the PR head, not main
    assert git(clone, 'rev-parse', 'origin/main') == main_head
    assert tree.changed(pr_head) == ['declaration']
    with pytest.raises(LoopError, match='differs'):
        tree.fetch(7, main_head)
    git(work, 'checkout', '-q', 'pr')
    newer = commit(work, 'pushed after review')
    git(work, 'push', '-q', '-f', str(origin), f'{newer}:refs/pull/7/head')
    with pytest.raises(LoopError, match='differs'):
        tree.fetch(7, pr_head)                                                  # stale head still refuses
    tree.fetch(7, newer)


def test_tmux_poll_rereads_the_rc_after_the_session_ends(monkeypatch):
    """c01 launch 2026-12-19 03:50 ET: a fast prepare wrote its rc and exited between the runner's rc read and its
    has-session check, and was recorded lost. The rc is read again once the session is gone."""
    import subprocess
    ex = runner.TmuxExecutor({'ultra': {'ssh': None, 'home': '/h', 'tmux': 'tmux'}}, 'mini')
    handle = {'host': 'ultra', 'session': 's', 'rc_file': '/h/.cache/catan-loop/s.rc'}
    gone = lambda host, cmd, check=True: subprocess.CompletedProcess(cmd, 1, '', '')  # noqa: E731
    monkeypatch.setattr(ex, 'sh', gone)
    reads = iter([None, '0\n'])                                             # rc written just after the first read
    monkeypatch.setattr(ex, 'read', lambda host, path: next(reads))
    assert ex.poll(handle) == 0
    reads2 = iter([None, None])                                             # truly gone without an rc: lost
    monkeypatch.setattr(ex, 'read', lambda host, path: next(reads2))
    assert ex.poll(handle) == 'lost'
    monkeypatch.setattr(ex, 'read', lambda host, path: None)               # still running
    monkeypatch.setattr(ex, 'sh', lambda host, cmd, check=True: subprocess.CompletedProcess(cmd, 0, '', ''))
    assert ex.poll(handle) is None


def test_tmux_session_checks_survive_a_zsh_login_shell(tmp_path, monkeypatch):
    """c01 2026-12-19: Ultra's ssh shell is zsh, which expands a bare ``=NAME`` (EQUALS), so has-session always failed
    and a running training job read as lost. Run the executor's own commands through zsh with a recording tmux."""
    import shutil
    import subprocess
    if not shutil.which('zsh'):
        pytest.skip('zsh not installed')
    fake = tmp_path / 'tmux'
    log = tmp_path / 'argv'
    fake.write_text(f'#!/bin/sh\necho "$@" >> {log}\n[ "$1 $2 $3" = "has-session -t =live-s1" ]\n')
    fake.chmod(0o755)
    ex = runner.TmuxExecutor({'ultra': {'ssh': None, 'home': str(tmp_path), 'tmux': str(fake)}}, 'mini')

    def zsh(host, command, check=True):   # the remote login shell, as ssh runs it on Ultra
        return subprocess.run(['zsh', '-c', command], capture_output=True, text=True)
    monkeypatch.setattr(ex, 'sh', zsh)
    monkeypatch.setattr(ex, 'read', lambda host, path: None)
    assert ex.poll({'host': 'ultra', 'session': 'live-s1', 'rc_file': str(tmp_path / 'live-s1.rc')}) is None
    assert ex.poll({'host': 'ultra', 'session': 'gone-s1', 'rc_file': str(tmp_path / 'gone-s1.rc')}) == 'lost'
    assert log.read_text().splitlines() == ['has-session -t =live-s1', 'has-session -t =gone-s1']
    with pytest.raises(LoopError, match='not'):
        runner.exact_target("x'; rm -rf /")


# ------------------------------------------------- offline gate verdict records (c01 gate_value stop, 2026-12-19)

GATE_A1 = json.loads((ROOT / 'tests' / 'fixtures' / 'loop-c01-gate-value-a1.json').read_text())


def test_the_real_value_gate_record_is_a_computed_pass():
    """Ultra's loop-c01-value-a2/gate-a1.json (value_stream_gate's record: pass + checks, no 'verdict' key)."""
    assert 'verdict' not in GATE_A1 and GATE_A1['kind'] == 'value-candidate-run-gate'
    assert runner.gate_verdict('gate_value', 'gate-a1.json', GATE_A1) == 'PASS'
    failed = dict(GATE_A1, checks=dict(GATE_A1['checks'], fixed=False), **{'pass': False})
    assert runner.gate_verdict('gate_value', 'g', failed) == 'FAIL'
    head = {'kind': 'search-head-gate', 'checks': {'value_identity': True, 'search_agreement': False},
            'pass': False, 'smoke': False}   # search_head.py --gate's shape
    assert runner.gate_verdict('gate_head', 'g', head) == 'FAIL'
    partial = dict(head, checks={'value_identity': True}, **{'pass': True})   # search_agreement omitted
    with pytest.raises(runner.Ambiguous, match='not the declared set'):
        runner.gate_verdict('gate_head', 'g', partial)
    tests = read_json(ROOT / render.LOOP_DIR / 'templates' / 'value.template.json')['gate']['tests']
    assert runner.GATE_CHECKS['gate_value'] == set(tests)                    # the locked template's tests


@pytest.mark.parametrize('edit,match', [
    (lambda d: dict(d, **{'pass': 'true'}), 'pass is not a boolean'),
    (lambda d: dict(d, **{'pass': None}), 'pass is not a boolean'),
    (lambda d: {k: v for k, v in d.items() if k != 'pass'}, 'pass is not a boolean'),
    (lambda d: dict(d, checks=dict(d['checks'], fixed=False)), 'disagrees with its checks'),
    (lambda d: dict(d, checks=dict(d['checks'], fixed=None)), 'object of booleans'),
    (lambda d: dict(d, checks={}), 'object of booleans'),
    (lambda d: dict(d, checks={'new_test': True, 'gs_table': True}), 'not the declared set'),
    (lambda d: dict(d, checks=dict(d['checks'], extra=True)), 'not the declared set'),
    (lambda d: dict(d, smoke=True), 'smoke'),
    (lambda d: {k: v for k, v in d.items() if k != 'smoke'}, 'smoke'),
    (lambda d: dict(d, kind='search-head-gate'), 'is not gate_value'),
    (lambda d: dict(d, verdict='FAIL'), 'disagrees with pass'),
])
def test_tampered_gate_records_refuse(edit, match):
    with pytest.raises(runner.Ambiguous, match=match):
        runner.gate_verdict('gate_value', 'g', edit(GATE_A1))


def _refused_by_the_old_parser(tmp_path, monkeypatch):
    run = make_runner(tmp_path, fake.Scenario())
    real = runner.gate_verdict

    def old(stage, path, data):   # the validator that stopped c01: it required a 'verdict' key
        raise runner.Ambiguous(f'verdict {path}: no computed PASS/FAIL')
    monkeypatch.setattr(runner, 'gate_verdict', old)
    run.bind('open', 101)
    assert run.run() == 'stopped'
    entry = run.load()['stages']['gate_value']
    assert entry['status'] == 'refused' and entry['reason'].endswith(': no computed PASS/FAIL')
    assert run.run() == 'stopped' and 'refused for good' in lines(run)[-2]   # terminal until recovered
    monkeypatch.setattr(runner, 'gate_verdict', real)
    return run


def test_resume_recovers_a_gate_refused_only_by_the_old_parser_without_rerunning(tmp_path, monkeypatch):
    run = _refused_by_the_old_parser(tmp_path, monkeypatch)
    gates = [s for s in run.executor.started if s['stage'] == 'gate_value']
    loc = run.load()['stages']['gate_value']['results']['1']
    digest = runner.sha256_bytes(run.executor.files[(loc['host'], loc['path'])].encode())
    assert run.recover_old_gate_refusals() == [('gate_value', 'PASS', digest)]
    entry = run.load()['stages']['gate_value']
    assert entry['status'] == 'stopped' and entry['recovered_sha256'] == digest
    assert run.recover_old_gate_refusals() == []                               # once
    assert run.run() == 'await'                                                 # sealed, head trained, review_pins next
    assert [s for s in run.executor.started if s['stage'] == 'gate_value'] == gates   # the gate never re-ran
    receipt = read_json(run.dir / 'gate_value.json')
    assert receipt['outcome'] == 'PASS' and receipt['preserved_from_stopped_attempt']
    assert receipt['seal_sha256'] == digest and 'recovered attempt 1' in '\n'.join(lines(run))


@pytest.mark.parametrize('tamper,why', [
    (lambda d: dict(d, candidate={'model_sha256': '0' * 64}), 'model'),
    (lambda d: dict(d, declaration_sha256='0' * 64), 'declaration'),
    (lambda d: dict(d, candidate_run='/elsewhere'), 'run dir'),
    (lambda d: dict(d, smoke=None, **{'pass': None}), 'smoke run'),
])
def test_recovery_refuses_a_record_that_is_not_this_cycles_computed_gate(tmp_path, monkeypatch, tamper, why):
    run = _refused_by_the_old_parser(tmp_path, monkeypatch)
    loc = run.load()['stages']['gate_value']['results']['1']
    key = (loc['host'], loc['path'])
    run.executor.files[key] = json.dumps(tamper(json.loads(run.executor.files[key])))
    with pytest.raises(runner.Ambiguous):
        run.recover_old_gate_refusals()
    assert run.load()['stages']['gate_value']['status'] == 'refused', why


def test_other_refusals_stay_terminal(tmp_path, monkeypatch):
    run = _refused_by_the_old_parser(tmp_path, monkeypatch)
    state = run.load()
    state['stages']['gate_value']['reason'] = 'verdict /somewhere/else.json: no computed PASS/FAIL'
    run.save(state)
    assert run.recover_old_gate_refusals() == [] and run.load()['stages']['gate_value']['status'] == 'refused'
    state['stages']['gate_value']['reason'] = '/x unreadable: bad json'
    run.save(state)
    assert run.recover_old_gate_refusals() == [] and run.load()['stages']['gate_value']['status'] == 'refused'


def test_fake_gates_write_the_real_record_shapes(tmp_path):
    run = make_runner(tmp_path, fake.Scenario(outcomes={'gate_head': 'FAIL'}))
    assert drive(run) == 'closed'
    for stage, kind, outcome in (('gate_value', 'value-candidate-run-gate', 'PASS'),
                                 ('gate_head', 'search-head-gate', 'FAIL')):
        rec = read_json(run.dir / f'{stage}.json')['verdict']
        assert 'verdict' not in rec and rec['kind'] == kind and rec['pass'] is (outcome == 'PASS')
        assert rec['smoke'] is False and all(isinstance(v, bool) for v in rec['checks'].values())


def test_a_recovered_gate_seals_only_its_recorded_bytes(tmp_path, monkeypatch):
    """Codex HOLD on #623: between resume and run, a replaced (still valid) record or a deleted one must not seal or
    fall back to a retry; only the recovered sha256 seals."""
    for change in ('fail', 'gone'):
        run = _refused_by_the_old_parser(tmp_path / change, monkeypatch)
        (_, _, digest), = run.recover_old_gate_refusals()
        loc = run.load()['stages']['gate_value']['results']['1']
        key = (loc['host'], loc['path'])
        if change == 'fail':
            rec = json.loads(run.executor.files[key])
            rec['checks']['fixed'] = False
            rec['pass'] = False
            run.executor.files[key] = json.dumps(rec)
        else:
            del run.executor.files[key]
        assert run.run() == 'stopped'
        entry = run.load()['stages']['gate_value']
        assert entry['status'] == 'refused' and 'recovered record' in entry['reason'] and digest in entry['reason']
        assert not (run.dir / 'gate_value.json').exists()
        assert len([s for s in run.executor.started if s['stage'] == 'gate_value']) == 1   # never retried


def test_an_uncomputed_stopped_gate_still_retries(tmp_path):
    scenario = fake.Scenario(rc={('gate_value', 'gate'): 1})
    run = make_runner(tmp_path, scenario)
    run.bind('open', 101)
    assert run.run() == 'stopped' and run.load()['stages']['gate_value']['status'] == 'stopped'
    scenario.rc.clear()
    assert run.run() == 'await'
    assert read_json(run.dir / 'gate_value.json')['attempt'] == 2
