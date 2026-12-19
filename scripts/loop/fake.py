"""Fake executor, review and tree for the dry run and the tests: walk whole cycles without a game or a GPU.

``Scenario`` scripts outcomes: ``outcomes`` maps a stage to the PASS/FAIL its fake verdict records (default PASS),
``rc`` maps (stage, step) to an exit code, ``slow`` maps (stage, step) to polls before the job ends, ``reviews`` maps
a gate to the verdict comment ('PASS', 'HOLD' or None for no verdict yet).
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from . import machine, render
from .common import ReadFailed, read_json


@dataclass
class Scenario:
    outcomes: dict = field(default_factory=dict)
    rc: dict = field(default_factory=dict)
    slow: dict = field(default_factory=dict)
    reviews: dict = field(default_factory=lambda: {'open': 'PASS', 'pins': 'PASS'})
    missing_flags: tuple = ()
    intrusions: list = field(default_factory=list)
    lost: set = field(default_factory=set)              # (stage, step): the session ends without an rc file
    corrupt: set = field(default_factory=set)           # (stage, step): the result file is written unreadable
    unsealed_sessions: dict = field(default_factory=dict)
    unreadable: set = field(default_factory=set)        # (host, path): exists but cannot be read
    bad_slices: set = field(default_factory=set)        # slice paths whose producer --check-seal refuses  # (stage, step): producer sessions ending before the seal
    missing_paths: set = field(default_factory=set)     # paths a host check (test -f) finds absent


class FakeExecutor:
    def __init__(self, scenario: Scenario):
        self.scenario, self.files, self.started, self.handles = scenario, {}, [], {}
        self.gate_identity = None   # Runner.gate_identity, wired by the harness: gate records name the sealed run

    def start(self, host, session, cwd, argv, nice=None, meta=None):
        meta = meta or {}
        self.started.append({'host': host, 'session': session, 'argv': argv, 'stage': meta.get('stage'),
                             'step': meta.get('step')})
        key = (meta.get('stage'), meta.get('step'))
        rc = self.scenario.rc.get(key, 0)
        handle = {'host': host, 'session': session, 'rc_file': f'/fake/{session}.rc', 'log': f'/fake/{session}.log'}
        self.handles[session] = {'rc': rc, 'polls': self.scenario.slow.get(key, 0), 'meta': meta}
        return handle

    def finish(self, session):
        """The job's side effects, written when it ends (a seal, a session seal or a verdict)."""
        info = self.handles[session]
        meta, rc = info['meta'], info['rc']
        job = meta.get('job') or {}
        key = (meta.get('stage'), meta.get('step'))
        if rc == 0 and job.get('session_seal'):
            left = self.scenario.unsealed_sessions.get((key, job['host']), self.scenario.unsealed_sessions.get(key, 0))
            if left > 0:
                self.scenario.unsealed_sessions[(key, job['host'])] = left - 1
            else:
                self.files[(job['host'], job['session_seal'])] = json.dumps(
                    {'kind': 'onpolicy-arena-value-shards-v1', 'host': job['host'], 'fake': 'producer seal'})
        if rc == 0 and meta.get('step') == 'sync':  # rsync -a SRC/ ALIAS:DST/ from the job's host to ALIAS
            argv = [a for a in job.get('argv', []) if isinstance(a, str)]
            src, dst = argv[-2].rstrip('/'), argv[-1]
            alias, dst = dst.split(':', 1)
            dst_host = next(h for h in ('ultra', 'mini') if h != job['host'])
            for (h, path), text in list(self.files.items()):
                if h == job['host'] and path.startswith(src + '/'):
                    self.files[(dst_host, dst.rstrip('/') + path[len(src):])] = text
        result = meta.get('result')
        if rc == 0 and result and key in self.scenario.corrupt:
            self.files[(result['host'], result['path'])] = '{"verdict": "PA'
        elif rc == 0 and result:
            if meta['kind'] == 'seal':
                self.files[(result['host'], result['path'])] = self.seal_for(meta, result)
            else:
                outcome = self.scenario.outcomes.get(meta['stage'], 'PASS')
                body = {'verdict': outcome}
                if result.get('rule') == 'gate':   # the offline gates' own record shape (runner.gate_verdict)
                    from .runner import GATE_CHECKS, GATE_KINDS
                    ident = self.gate_identity(meta['stage']) if self.gate_identity else {}
                    checks = dict.fromkeys(sorted(GATE_CHECKS[meta['stage']]), True)
                    if outcome != 'PASS':
                        checks[sorted(checks)[-1]] = False
                    body = {'kind': GATE_KINDS[meta['stage']], 'checks': checks,
                            'pass': outcome == 'PASS', 'smoke': False,
                            'declaration_sha256': ident.get('declaration_sha256')}
                    if meta['stage'] == 'gate_value':
                        body.update(candidate={'model_sha256': ident.get('model_sha256')}, candidate_run=ident.get('run'))
                    else:
                        body.update(model_sha256=ident.get('model_sha256'), run=ident.get('run'))
                if result.get('rule') == 'screen':
                    body['gates'] = {result['gate']: {'pass': outcome == 'PASS', 'point': 0.0, 'lcb': 0.0}}
                self.files[(result['host'], result['path'])] = json.dumps(body)

    def seal_for(self, meta, result):
        """The artifact each sealing tool writes: MERGED.json binding two host slices, or a trainer's DONE.json."""
        if meta['stage'] == 'datagen':
            base = result['path'].rsplit('/', 1)[0]
            bound = {}
            for name in ('slice-ultra', 'slice-mini'):
                text = json.dumps({'kind': 'onpolicy-arena-value-shards-v1', 'slice': name})
                self.files[(result['host'], f'{base}/{name}/DONE.json')] = text
                bound[name] = hashlib.sha256(text.encode()).hexdigest()
            return json.dumps({'slices': sorted(bound), 'done_sha256': bound})
        argv = (meta.get('job') or {}).get('argv') or []
        flat = [a for a in argv if isinstance(a, str)]
        arm = flat[flat.index('--arm') + 1] if '--arm' in flat else None
        kind = {'train_value': 'value-stream-done', 'train_head': 'search-head-done'}[meta['stage']]
        return json.dumps({'kind': kind, 'arm': arm, 'model_sha256': '5' * 64, 'receipt_sha256': '6' * 64,
                           'smoke': False})

    def poll(self, handle):
        info = self.handles.get(handle['session'])
        if info is None:
            return 'lost'
        if info['polls'] > 0:
            info['polls'] -= 1
            return None
        if not info.get('done'):
            info['done'] = True
            self.finish(handle['session'])
        if (info['meta'].get('stage'), info['meta'].get('step')) in self.scenario.lost:
            return 'lost'
        return info['rc']

    def read(self, host, path):
        if (host, path) in self.scenario.unreadable:
            raise ReadFailed(f'{host}:{path} exists but cannot be read (fake)')
        return self.files.get((host, path))

    def run_check(self, host, cwd, argv):
        if any(a in self.scenario.missing_paths for a in argv):
            return 1, 'fake: missing'
        out = argv[argv.index('--out') + 1] if '--out' in argv else None
        return (1, 'fake: seal refuses') if out in self.scenario.bad_slices else (0, 'ok')

    def verify_root(self, host, cwd, root):
        """row_stream.root_slices' rules on the fake filesystem (normalized paths stand in for resolve())."""
        import posixpath
        doc = json.loads(self.files[(host, f'{root}/MERGED.json')])
        dirs = [posixpath.normpath(x if x.startswith('/') else f'{root}/{x}') for x in doc['slices']]
        if len(set(dirs)) != len(dirs):
            from .runner import Ambiguous
            raise Ambiguous(f'{root}: two slice names point at one directory')
        raw = self.files[(host, f'{root}/MERGED.json')].encode()
        return {'kind': 'MERGED.json', 'seal': hashlib.sha256(raw).hexdigest(), 'dirs': dirs}

    def write_new(self, host, path, text):
        if (host, path) in self.files:
            return False
        self.files[(host, path)] = text
        return True

    def write_marker(self, host, path, text):
        if (host, path) in self.files:
            return False
        self.files[(host, path)] = text
        return True

    def remove_marker(self, host, path, text):
        if self.files.get((host, path)) != text:
            return False
        del self.files[(host, path)]
        return True

    def output(self, host, cwd, argv):
        flags = ['--check-seal', '--host', '--stream', '--pin-root', '--buffer-rows', '--require-all-rows',
                 '--candidate-run', '--search-records', '--trunk-run', '--gate', '--merge-hosts']
        return ' '.join(f for f in flags if f not in self.scenario.missing_flags)


class FakeReview:
    def __init__(self, scenario: Scenario, heads=None):
        self.scenario = scenario
        self.heads = heads or {101: 'a' * 40, 102: 'b' * 40}
        self.gate_of = {101: 'open', 102: 'pins'}

    def pr_head(self, pr):
        return self.heads[pr]

    def comments(self, pr):
        verdict = self.scenario.reviews.get(self.gate_of.get(pr))
        if verdict is None:
            return ['please review']
        return [f'Codex {verdict} at {self.heads[pr]}']


# A generic generating cycle's datagen block (cycle 1 as first templated, before it was declared to train on the
# existing 500k instead): the dry run and the machinery tests exercise the datagen path with it.
GENERIC_DATAGEN = {
    'train_games': 95000, 'test_games': 5000, 'shard_games': 5000, 'stride': 1,
    'lineup_shares': {'self': 5, 'gs3': 3, 'mix_gs2': 1, 'mix_crl2': 1}, 'search': {'kind': 'default'},
    'session_hours': 10, 'host_cycle': 9,
    'hosts': {'ultra': {'slots': [0, 1, 2, 3, 4, 5, 6], 'workers': 28}, 'mini': {'slots': [7, 8], 'workers': 6}}}


def fake_params(source_root: Path, cycle: int, pins: dict | None, datagen: bool = True) -> dict:
    """The templated cycle-1 params made launchable for the dry run: status declared and every null filled.
    ``datagen`` True: a generating cycle (``GENERIC_DATAGEN``, no ``cycle_roots``); False: cycle 1 as declared
    (no datagen; it trains on its pinned host roots)."""
    params = read_json(source_root / render.params_path(1))
    params.update(name=f'loop-c{cycle:02d}', cycle=cycle, status='declared')
    for host in ('ultra', 'mini'):
        params['hosts'][host]['artifact_source'] = f'/fake/{host}/artifacts'
    params['train']['init']['pt_sha256'] = 'e' * 64
    for root in params['train']['roots'].values():
        if 'pin' in root and root['pin'] is None:
            root['pin'] = {'arrays_sha256': 'd' * 64, 'done_sha256': 'c' * 64}
        elif isinstance(root.get('pin'), dict) and root['pin'].get('done_sha256', 0) is None:
            root['pin']['done_sha256'] = 'c' * 64
    if datagen:
        params['datagen'] = json.loads(json.dumps(GENERIC_DATAGEN))
        params['train'].pop('cycle_roots', None)
    params['pins'] = pins
    return params


class FakeTree:
    """Builds the tree a reviewed head would hold: the real templates and seed plan, the cycle's filled params and
    the declarations rendered from them (open, plus pins once ``pins_for`` returns them)."""

    def __init__(self, source_root: Path, scenario: Scenario, pins_for=None, params_for=None):
        self.source, self.scenario = Path(source_root), scenario
        self.pins_for = pins_for or (lambda cycle: None)
        self.params_for = params_for or (lambda cycle, pins: fake_params(self.source, cycle, pins))
        self.cycle = 1

    def fetch(self, pr, head):
        return None

    def changed(self, head):
        tag = f'loop-c{self.cycle:02d}'
        return [str(render.params_path(self.cycle)), f'experiments/loop/c{self.cycle:02d}/{tag}-plan.json']

    def main_pin(self):
        return 'f' * 40, '0' * 16

    def remote_intervals(self):
        return list(self.scenario.intrusions)

    @contextmanager
    def at(self, head):
        tmp = Path(tempfile.mkdtemp(prefix='loop-fake-'))
        try:
            shutil.copytree(self.source / render.LOOP_DIR, tmp / render.LOOP_DIR,
                            ignore=shutil.ignore_patterns('c[0-9][0-9]'))
            pins = self.pins_for(self.cycle)
            params = self.params_for(self.cycle, pins)
            (tmp / render.params_path(self.cycle)).write_text(json.dumps(params, indent=1) + '\n')
            for spec in params['train']['roots'].values():   # host roots' declarations (render reads their splits)
                if spec.get('host'):
                    rel = Path('experiments') / spec['declaration']
                    (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(self.source / rel, tmp / rel)
            rel = render.GS_ACCEL_QUALIFIED   # render reads the qualified accel builds
            (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.source / rel, tmp / rel)
            render.write(tmp, render.render(tmp, self.cycle, 'open'))
            if pins:
                render.write(tmp, render.render(tmp, self.cycle, 'pins'))
            yield tmp
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def pins_from_state(runner):
    """What an honest pin-fill commit would carry, read from the runner's sealed state (dry run only)."""
    runner.executor.gate_identity = runner.gate_identity

    def pins_for(cycle):
        state = runner.load()
        outcomes = runner.outcomes(state)
        if outcomes.get('gate_value') != 'PASS' or (state.get('head_enabled') and 'gate_head' not in outcomes):
            return None
        comp = machine.composition(outcomes, state.get('head_enabled'), state.get('head_screen', False))
        tag = f'loop-c{cycle:02d}'
        pins = {'composition': comp,
                'value': {'stem': f'checkpoints/{tag}-value', 'npz_sha256': '1' * 64, 'meta_sha256': '2' * 64,
                          'pt': f'{tag}-value-a{state["stages"]["train_value"]["attempt"]}/'
                                f'{(state.get("params_open") or {}).get("train", {}).get("value_arm", "")}.pt',
                          'pt_sha256': '5' * 64,   # the fake value DONE.json's model_sha256
                          'train_seal_sha256': state['stages']['train_value']['seal_sha256']},
                'head': None,
                'artifacts': {'value': {'stem': f'checkpoints/{tag}-value', 'npz_sha256': '1' * 64,
                                        'meta_sha256': '2' * 64}}}
        if comp['head']:
            pins['head'] = {'stem': f'checkpoints/{tag}-head', 'npz_sha256': '3' * 64,
                            'train_seal_sha256': state['stages']['train_head']['seal_sha256']}
        return pins
    return pins_for
