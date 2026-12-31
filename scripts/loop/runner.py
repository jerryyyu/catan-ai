"""Run one loop cycle: guards, stage execution in tmux on each host, sealed receipts, automatic transitions.

The runner holds no training or generation logic. Each compute stage is the rendered plan's argv lists
(experiments/loop/cKK/loop-cKK-plan.json, read from the reviewed head), started one tmux session per job on its
host with the exit code written to a file. A restarted runner re-attaches to live sessions, so stopping the runner
never stops work, and every stage resumes:

* a sealed stage (receipt in ``<root>/cycles/cKK/<stage>.json``) is never run again;
* an operational stop (guard refusal, non-zero rc, lost session, missing seal or verdict) leaves the stage
  unsealed; the next run retries it as attempt 2 (fresh output directory where the tool needs one; data
  generation resumes shard by shard in place) and refuses after ``MAX_ATTEMPTS``; a guard refusal before any job
  started does not use an attempt;
* a computed verdict (PASS or FAIL) is final: one run, no re-test.

Review gates (``review_open``, ``review_pins``) seal only when the bound PR's latest Codex verdict is a PASS naming
its current head, the PR's diff stays inside the gate's ``delta_allow`` paths, and the committed declarations
re-render byte for byte from the locked templates. Every compute stage re-checks the PASS and the PR head right
before it starts.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time

from . import machine, propose, render, seedplan
from .common import EventLog, LoopError, ReadFailed, canonical, now_et, read_json, sha256_bytes, write_new, write_replace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import screen_launch

MAX_ATTEMPTS = 2
PRODUCER_DONE_KIND = 'onpolicy-arena-value-shards-v1'  # scripts/onpolicy_rows.DONE_KIND
MERGED_KIND = 'loop-merged-hosts'
# The offline gates' own verdict records (rule 'gate'): scripts/value_stream_gate.py (via value_v3_gate.py
# --candidate-run) and scripts/search_head.py --gate. Neither writes a 'verdict' key: the outcome is their 'pass'.
GATE_KINDS = {'gate_value': 'value-candidate-run-gate', 'gate_head': 'search-head-gate'}
# The exact check sets: the locked value template's gate.tests, and search_head's gate checks.
GATE_CHECKS = {'gate_value': {'new_test', 'gs_table', 'fixed'}, 'gate_head': {'value_identity', 'search_agreement'}}
# Executed on a host to read one result path: exit 44 only on FileNotFoundError from lstat.
READ_CHECK = (
    "import os, stat, sys\n"
    "p = sys.argv[1]\n"
    "try:\n"
    "    st = os.lstat(p)\n"
    "except FileNotFoundError:\n"
    "    sys.exit(44)\n"
    "except OSError as error:\n"
    "    print(f'lstat: {error}', file=sys.stderr); sys.exit(46)\n"
    "if stat.S_ISLNK(st.st_mode):\n"
    "    try:\n"
    "        st = os.stat(p)\n"
    "    except OSError as error:\n"
    "        print(f'link target: {error}', file=sys.stderr); sys.exit(47)\n"
    "if not stat.S_ISREG(st.st_mode):\n"
    "    print('not a regular file', file=sys.stderr); sys.exit(45)\n"
    "try:\n"
    "    with open(p, 'rb') as handle:\n"
    "        data = handle.read()\n"
    "except OSError as error:\n"
    "    print(f'read: {error}', file=sys.stderr); sys.exit(48)\n"
    "sys.stdout.write(data.decode())\n"
)
# Executed on the artifact host from the stage's clone: main's row_stream decides what a sealed root is.
ROOT_CHECK = (
    "import json, sys\n"
    "sys.path.insert(0, 'scripts')\n"
    "import row_stream\n"
    "try:\n"
    "    dirs, seal, kind = row_stream.root_slices(sys.argv[1])\n"
    "except ValueError as error:\n"
    "    print(json.dumps({'error': str(error)})); sys.exit(3)\n"
    "print(json.dumps({'kind': kind, 'seal': seal, 'dirs': [str(d.resolve()) for d in dirs]}))\n"
)
HEX64 = re.compile(r'[0-9a-f]{64}')
REPO = 'jerryyyu/catan-ai'


def flatten(argv) -> list[str]:
    out = []
    for item in argv:
        if isinstance(item, list):
            out.extend(flatten(item))
        elif isinstance(item, (str, int, float)) and not isinstance(item, bool):
            out.append(str(item))
        else:
            raise LoopError(f'argv element {item!r} is not a string')
    if any('{{' in a for a in out):
        raise LoopError(f'unresolved placeholder in argv: {[a for a in out if "{{" in a]}')
    return out


def fill_run(obj, run: dict):
    """Substitute the launch-time ``{{run.*}}`` values (the only placeholders a rendered plan may still hold)."""
    if isinstance(obj, dict):
        return {k: fill_run(v, run) for k, v in obj.items()}
    if isinstance(obj, list):
        return [fill_run(v, run) for v in obj]
    if isinstance(obj, str) and '{{run.' in obj:
        def one(match):
            name = match.group(1)
            if not name.startswith('run.') or name[4:] not in run or run[name[4:]] is None:
                raise LoopError(f'launch value {{{{{name}}}}} is not available for this stage')
            return str(run[name[4:]])
        return render.PLACEHOLDER.sub(one, obj)
    return obj


# ============================================================================================ executors

SESSION_NAME = re.compile(r'[A-Za-z0-9_.-]+')


def exact_target(session: str) -> str:
    """tmux's exact-match target ``=NAME``, always single-quoted. ``shlex.quote`` leaves ``=NAME`` bare, and a zsh
    login shell (Ultra's, over ssh) expands a leading ``=`` as a command path (EQUALS), so every has-session check
    failed there and every running job read as lost (c01 train_value, 2026-12-19)."""
    if not SESSION_NAME.fullmatch(session):
        raise LoopError(f'tmux session name {session!r} is not [A-Za-z0-9_.-]+')
    return f"'={session}'"


class TmuxExecutor:
    """Jobs as tmux sessions on local or ssh hosts; rc and log files under ``<home>/.cache/catan-loop``."""

    def __init__(self, hosts: dict, runner_host: str):
        self.hosts, self.runner_host = hosts, runner_host

    def set_hosts(self, hosts: dict):
        self.hosts = hosts

    def _host(self, name):
        if name not in self.hosts or not isinstance(self.hosts[name], dict):
            raise LoopError(f'host {name!r} is not declared in the plan')
        return self.hosts[name]

    def sh(self, host: str, command: str, check=True) -> subprocess.CompletedProcess:
        h = self._host(host)
        argv = ['ssh', '-o', 'BatchMode=yes', h['ssh'], command] if h.get('ssh') else ['sh', '-c', command]
        result = subprocess.run(argv, capture_output=True, text=True)
        if h.get('ssh') and result.returncode == 255:  # ssh itself failed: never read as a lost or failed job
            raise LoopError(f'{host} unreachable over ssh ({h["ssh"]}): {result.stderr.strip()[-200:]}')
        if check and result.returncode:
            raise LoopError(f'{host}: {command[:120]!r} failed rc {result.returncode}: {result.stderr.strip()[-200:]}')
        return result

    def files(self, host, session):
        base = f'{self._host(host)["home"]}/.cache/catan-loop'
        return base, f'{base}/{session}.log', f'{base}/{session}.rc'

    def start(self, host, session, cwd, argv, nice=None, meta=None) -> dict:
        tmux = self._host(host).get('tmux', 'tmux')
        base, log, rc = self.files(host, session)
        if self.sh(host, f'{tmux} has-session -t {exact_target(session)}', check=False).returncode == 0:
            raise LoopError(f'{host}: tmux session {session} already exists')
        prefix = f'nice -n {int(nice)} ' if nice else ''
        inner = f'cd {shlex.quote(cwd)} && {prefix}{shlex.join(argv)} > {shlex.quote(log)} 2>&1; echo $? > {shlex.quote(rc)}'
        self.sh(host, f'mkdir -p {shlex.quote(base)} && rm -f {shlex.quote(rc)} && '
                      f'{tmux} new-session -d -s {shlex.quote(session)} {shlex.quote("sh -c " + shlex.quote(inner))}')
        return {'host': host, 'session': session, 'rc_file': rc, 'log': log}

    def poll(self, handle):
        """rc (int) when finished, None while running, 'lost' when the session ended without an rc.

        The rc file is read again after the session is seen gone: a job that writes its rc and exits between the
        first read and the session check (a fast step, e.g. an idempotent clone prep) is finished, not lost."""
        def rc_of(text):
            try:
                return int(text.strip())
            except ValueError:
                return 'lost'
        text = self.read(handle['host'], handle['rc_file'])
        if text is not None:
            return rc_of(text)
        tmux = self._host(handle['host']).get('tmux', 'tmux')
        alive = self.sh(handle['host'], f'{tmux} has-session -t {exact_target(handle["session"])}',
                        check=False).returncode == 0
        if alive:
            return None
        text = self.read(handle['host'], handle['rc_file'])
        return 'lost' if text is None else rc_of(text)

    def read(self, host, path) -> str | None:
        """File text; None only when ``lstat`` on the host raises FileNotFoundError (the path is confirmed absent).
        Any other stat or read error (EACCES on a parent, I/O), a directory, a dangling link or a non-regular file
        raises ReadFailed: evidence that could not be read is never mistaken for no evidence."""
        result = self.sh(host, f'python3 -I -c {shlex.quote(READ_CHECK)} {shlex.quote(path)}', check=False)
        if result.returncode == 44:
            return None
        if result.returncode:
            raise ReadFailed(f'{host}:{path} exists or may exist but cannot be read (rc {result.returncode}): '
                             f'{result.stderr.strip()[-200:]}')
        return result.stdout

    def run_check(self, host, cwd, argv) -> tuple[int, str]:
        result = self.sh(host, f'cd {shlex.quote(cwd)} && {shlex.join(argv)}', check=False)
        return result.returncode, (result.stdout + result.stderr).strip()

    def verify_root(self, host, cwd, root) -> dict:
        """Run main's ``row_stream.root_slices`` on the artifact host itself (resolved paths, symlink aliases,
        exact slice binding, each DONE.json re-hashed), so the loop seals only a root the trainer can read."""
        h = self._host(host)
        python = h.get('uv_python') or ['python3']
        argv = [*python, '-c', ROOT_CHECK, root]
        result = self.sh(host, f'cd {shlex.quote(cwd)} && {shlex.join(argv)}', check=False)
        if result.returncode == 3:
            raise Ambiguous(f'{host}:{root}: row_stream refuses the root: {result.stdout.strip()[-300:]}')
        if result.returncode:
            raise LoopError(f'{host}:{root}: root check failed rc {result.returncode}: {result.stderr.strip()[-200:]}')
        return json.loads(result.stdout.strip().splitlines()[-1])

    def write_new(self, host, path, text) -> bool:
        """Create ``path`` with ``text`` only if absent (noclobber, parent created); True if this call created it."""
        q = shlex.quote(path)
        return self.sh(host, f'mkdir -p "$(dirname {q})" && set -C && printf %s {shlex.quote(text)} > {q}',
                       check=False).returncode == 0

    def write_marker(self, host, path, text) -> bool:
        """Create ``path`` with ``text`` only if absent (noclobber); True if this call created it."""
        return self.sh(host, f'set -C; printf %s {shlex.quote(text)} > {shlex.quote(path)}', check=False).returncode == 0

    def remove_marker(self, host, path, text) -> bool:
        """Remove ``path`` only if it still holds exactly ``text`` (never someone else's hold)."""
        current = self.read(host, path)
        if current != text:
            return False
        self.sh(host, f'rm -f {shlex.quote(path)}')
        return True

    def output(self, host, cwd, argv) -> str:
        return self.sh(host, f'cd {shlex.quote(cwd)} && {shlex.join(argv)}').stdout


# ========================================================================================= review / tree

class GitHubReview:
    """PR head and comment bodies through ``gh``."""

    def pr_head(self, pr: int) -> str:
        out = subprocess.run(['gh', 'pr', 'view', str(pr), '--repo', REPO, '--json', 'headRefOid'],
                             capture_output=True, text=True)
        if out.returncode:
            raise LoopError(f'gh pr view {pr}: {out.stderr.strip()[-200:]}')
        return json.loads(out.stdout)['headRefOid']

    def comments(self, pr: int) -> list[str]:
        """Issue-comment bodies in API order (each JSON-encoded by --jq, so multi-line bodies stay whole)."""
        out = subprocess.run(['gh', 'api', '--paginate', f'repos/{REPO}/issues/{pr}/comments', '--jq', '.[].body | @json'],
                             capture_output=True, text=True)
        if out.returncode:
            raise LoopError(f'gh api comments {pr}: {out.stderr.strip()[-200:]}')
        return [json.loads(line) for line in out.stdout.splitlines() if line.strip()]


class GitTree:
    """The repo the runner lives in: fetch a PR head, list its changed paths, check it out read-only."""

    def __init__(self, repo: Path):
        self.repo = Path(repo)

    def git(self, *args) -> str:
        out = subprocess.run(['git', '-C', str(self.repo), *args], capture_output=True, text=True)
        if out.returncode:
            raise LoopError(f'git {" ".join(args)}: {out.stderr.strip()[-200:]}')
        return out.stdout.strip()

    def fetch(self, pr: int, head: str) -> None:
        """Fetch origin main and the PR head into explicit refs and require the PR ref to be exactly ``head``.

        Never ``rev-parse FETCH_HEAD``: a combined fetch lists main first there, so the old check compared main with the
        PR head (Codex HOLD on #618). A head the PR has moved past (stale) still refuses."""
        ref = f'refs/loop/pr-{int(pr)}'
        self.git('fetch', '-q', 'origin', '+refs/heads/main:refs/remotes/origin/main', f'+refs/pull/{int(pr)}/head:{ref}')
        got = self.git('rev-parse', '--verify', '--quiet', f'{ref}^{{commit}}')
        if got != head:
            raise LoopError(f'fetched PR #{pr} head {got[:12]} differs from {head}')

    def changed(self, head: str) -> list[str]:
        base = self.git('merge-base', 'origin/main', head)
        return [p for p in self.git('diff', '--name-only', base, head).splitlines() if p]

    def main_pin(self) -> tuple[str, str]:
        self.git('fetch', '-q', 'origin', 'main')
        main = self.git('rev-parse', 'origin/main')
        return main, screen_launch.contract_digest(self.git('show', f'{main}:docs/CONTRACT.md'))

    @contextmanager
    def at(self, head: str):
        tmp = Path(tempfile.mkdtemp(prefix='loop-review-'))
        path = tmp / 'tree'
        self.git('worktree', 'add', '-q', '--detach', str(path), head)
        try:
            yield path
        finally:
            self.git('worktree', 'remove', '--force', str(path))
            tmp.rmdir()

    def remote_intervals(self):
        from scripts import check_seed_blocks
        return check_seed_blocks.intervals()


# ================================================================================================ runner

class Runner:
    def __init__(self, root: Path, cycle: int, *, executor=None, review=None, tree=None, log: EventLog | None = None,
                 poll_s: float = 120.0, sleep=time.sleep, clock=now_et):
        self.root, self.cycle = Path(root), cycle
        self.tag = f'loop-c{cycle:02d}'
        self.dir = self.root / 'cycles' / f'c{cycle:02d}'
        self.review, self.tree, self.executor = review, tree, executor
        self.log = log or EventLog(self.root / 'loop.log', events=None)
        self.poll_s, self.sleep, self.clock = poll_s, sleep, clock

    # ---------------------------------------------------------------------------------------- state
    def state_path(self):
        return self.dir / 'state.json'

    def load(self) -> dict:
        path = self.state_path()
        if path.exists():
            return read_json(path)
        return {'cycle': self.cycle, 'reviews': {}, 'stages': {}, 'closed': None}

    def save(self, state):
        write_replace(self.state_path(), state)
        write_replace(self.root / 'status.json', {
            'cycle': self.cycle, 'heartbeat': self.clock().isoformat(timespec='seconds'), 'pid': os.getpid(),
            'stage': state.get('current'), 'stages': {k: v.get('status') for k, v in state['stages'].items()},
            'closed': (state.get('closed') or {}).get('outcome')})

    def outcomes(self, state) -> dict:
        return {k: v['outcome'] for k, v in state['stages'].items() if v.get('status') == 'sealed'}

    def loop_state(self) -> dict:
        path = self.root / 'loop.json'
        return read_json(path) if path.exists() else {'best': None, 'data_roots': [], 'closed': []}

    def held(self) -> str | None:
        path = self.root / 'hold'
        return path.read_text().strip() or 'shard' if path.exists() else None

    # ---------------------------------------------------------------------------------------- plan
    def plan(self, state) -> dict:
        path = self.dir / 'plan.json'
        if not path.exists():
            raise LoopError('no sealed plan: review_open has not passed')
        return read_json(path)

    def head_enabled(self, state) -> bool:
        return bool(state.get('head_enabled'))

    def datagen_enabled(self, state) -> bool:
        """False only for a cycle whose sealed plan has no datagen stage (it trains on its declared roots)."""
        return state.get('datagen_enabled', True)

    # ---------------------------------------------------------------------------------------- review
    def bind(self, gate: str, pr: int):
        state = self.load()
        if gate in state['reviews'] and state['reviews'][gate].get('sealed'):
            raise LoopError(f'review {gate} already sealed for {self.tag}')
        state['reviews'][gate] = {'pr': int(pr)}
        self.save(state)

    def check_review(self, state, gate: str) -> dict:
        bound = state['reviews'].get(gate)
        if not bound:
            raise AwaitReview(f'no PR bound (loop.py bind --cycle {self.cycle} --gate {gate} --pr N)')
        pr = bound['pr']
        head = self.review.pr_head(pr)
        ok, line = screen_launch.verdict_ok(self.review.comments(pr), head)
        if not ok:
            raise AwaitReview(f'#{pr} @{head[:12]}: {line}')
        return {'pr': pr, 'head': head, 'verdict_line': line}

    def seal_review(self, state, stage: str):
        gate = 'open' if stage == 'review_open' else 'pins'
        info = self.check_review(state, gate)
        self.tree.fetch(info['pr'], info['head'])
        changed = self.tree.changed(info['head'])
        with self.tree.at(info['head']) as tree:
            manifest = render.check(tree, self.cycle, gate)
            plan_rel = render.out_name(self.cycle, 'plan')
            plan = read_json(tree / plan_rel)
            params = read_json(tree / render.params_path(self.cycle))
        if manifest.get('draft'):
            raise LoopError(f'{render.params_path(self.cycle)} is still a template at #{info["pr"]}')
        allow = plan['stages'][stage]['delta_allow']
        outside = [p for p in changed if not any(p == a or (a.endswith(('/', '-')) and p.startswith(a)) for a in allow)]
        if outside:
            raise LoopError(f'#{info["pr"]} changes paths outside the {gate} delta {allow}: {outside}')
        if gate == 'open':
            if hasattr(self.executor, 'set_hosts'):
                self.executor.set_hosts(plan['hosts'])
            self.check_source_repos(plan)
            write_new(self.dir / 'plan.json', plan)
            state['head_enabled'] = bool(params['train']['head'])
            state['datagen_enabled'] = 'datagen' in plan['stages']
            state['head_screen'] = bool(params['train']['head_screen'])
            state['params_open_sha256'] = manifest['params_sha256']
            state['best'] = {'arm': params['best']['arm'], 'seat': params['best']['seat'],
                             'init': params['train']['init']}
            state['params_open'] = params
        else:
            sealed_open = self.plan(state)
            if canonical(sealed_open) != canonical(plan):
                raise LoopError('the pin-fill head renders a different plan than the reviewed cycle-open head')
            self.check_pins(state, params)
            pins = params['pins']
            state['candidate'] = {'cycle': self.cycle, 'arm': params['train']['value_arm'],
                                  'seat': render.candidate_seat(params['best']['seat'], pins),
                                  'init': {'arm': params['train']['value_arm'], 'declaration': f'loop/c{self.cycle:02d}/{self.tag}-value.json',
                                           'pt': pins['value'].get('pt'), 'pt_sha256': pins['value'].get('pt_sha256')}}
        receipt = {**info, 'gate': gate, 'changed_paths': changed, 'render_manifest': manifest,
                   'sealed_at': self.clock().isoformat(timespec='seconds')}
        sha = write_new(self.dir / f'{stage}.json', receipt)
        state['reviews'][gate].update(info, sealed=True)
        return 'PASS', sha

    def check_source_repos(self, plan):
        """Every host's declared source_repo must exist (its prepare_screen_clone.py runs every clone step)."""
        for host, h in plan['hosts'].items():
            if not isinstance(h, dict) or not h.get('source_repo'):
                continue
            path = f'{h["source_repo"].rstrip("/")}/scripts/prepare_screen_clone.py'
            rc, out = self.executor.run_check(host, h.get('home') or '/', ['test', '-f', path])
            if rc:
                raise LoopError(f'{host}: hosts.{host}.source_repo has no {path} (create that clone before declaring)')

    def check_pins(self, state, params):
        """The pin-fill must change nothing but ``pins``, and name this cycle's sealed value (and head) artifacts, the
        gated composition and, for the value net, the checkpoint the sealed train_value DONE.json binds."""
        opened = state.get('params_open')
        if opened is not None:
            changed = sorted(k for k in set(opened) | set(params) if k != 'pins' and opened.get(k) != params.get(k))
            if changed or canonical({k: v for k, v in params.items() if k != 'pins'}) != \
                    canonical({k: v for k, v in opened.items() if k != 'pins'}):
                raise LoopError(f'the pin-fill params change {changed} outside pins (the reviewed cycle-open params '
                                'are fixed; a changed declaration, comparator included, needs its own review)')
        pins = params.get('pins') or {}
        comp = machine.composition(self.outcomes(state), self.head_enabled(state), state.get('head_screen', False))
        if (pins.get('composition') or {}) != comp:
            raise LoopError(f'pins.composition {pins.get("composition")} differs from the gated composition {comp}')
        for part in ('value', 'head') if comp['head'] else ('value',):
            receipt = read_json(self.dir / f'train_{part}.json')
            want = receipt.get('seal_sha256')
            pin = pins.get(part) or {}
            if pin.get('train_seal_sha256') != want:
                raise LoopError(f'pins.{part}.train_seal_sha256 does not name the sealed train_{part} receipt {want}')
            host = self.plan(state)['stages'][f'train_{part}']['seal']['host']
            text = self.executor.read(host, receipt['result_path'])
            if text is None or sha256_bytes(text.encode()) != want:
                raise LoopError(f'{host}:{receipt["result_path"]} is missing or its bytes differ from the sealed '
                                f'train_{part} sha256 {want}')
            if part == 'value':
                done = json.loads(text)
                arm = params['train']['value_arm']
                expect = f'{self.tag}-value-a{receipt["attempt"]}/{arm}.pt'
                if not pin.get('pt_sha256') or pin['pt_sha256'] != done.get('model_sha256'):
                    raise LoopError(f'pins.value.pt_sha256 {pin.get("pt_sha256")} is not the sealed DONE.json '
                                    f'model_sha256 {done.get("model_sha256")}')
                if pin.get('pt') != expect:
                    raise LoopError(f'pins.value.pt {pin.get("pt")!r} is not the sealed attempt\'s checkpoint {expect!r}')

    # ---------------------------------------------------------------------------------------- guards
    def guards(self, state, stage):
        if self.held():
            raise Held(f'hold file {self.root / "hold"}')
        gate = machine.REVIEW_OF[stage]
        bound = state['reviews'].get(gate) or {}
        info = self.check_review(state, gate)
        if info['head'] != bound.get('head'):
            raise LoopError(f'#{info["pr"]} head moved {bound.get("head", "")[:12]} -> {info["head"][:12]} after its '
                            'review sealed (a pushed commit needs a new review and a new cycle declaration)')
        bad = seedplan.intrusions(self.seed_plan(), self.tree.remote_intervals())
        if bad:
            raise LoopError(f'seed reservation intruded: {bad[:3]}')
        return info

    def seed_plan(self):
        return seedplan.load_plan(Path(__file__).resolve().parents[2] / render.LOOP_DIR / 'seed-plan.json')

    # ---------------------------------------------------------------------------------------- stages
    def run_values(self, state, stage, info, attempt) -> dict:
        main, contract = self.tree.main_pin()
        run = {'head': info['head'], 'pr': info['pr'], 'main': main, 'contract': contract, 'attempt': attempt,
               'log_dir': str(Path.home() / '.cache' / 'catan-loop' / self.tag), 'events': str(self.log.path)}
        for prior in ('datagen', 'train_value', 'train_head'):
            s = state['stages'].get(prior) or {}
            if s.get('status') == 'sealed':
                run[f'{prior}_attempt'] = s['attempt']
                if prior == 'datagen':
                    run['datagen_pin'] = s['seal_sha256']
        return run

    def run_stage(self, state, stage) -> str:
        raw = self.plan(state)['stages'][stage]
        entry = state['stages'].setdefault(stage, {'status': 'pending', 'attempt': 0})
        if entry.get('status') == 'refused':
            raise LoopError(f'{stage} refused for good: {entry.get("reason")}')
        if entry.get('status') == 'stopped':
            # A stopped attempt may still have produced its result (lost rc, crash after the verdict was written).
            # A computed result is preserved and sealed; ambiguous evidence refuses; only absence allows a retry.
            preserved = self.recover_result(state, stage, entry, raw)
            if preserved:
                return preserved
            if entry['attempt'] >= MAX_ATTEMPTS:
                raise LoopError(f'{stage}: {MAX_ATTEMPTS} attempts used without a sealed result; '
                                'a further run needs a new cycle declaration')
        info = self.guards(state, stage)
        if entry.get('status') != 'running':
            entry.update(status='running', attempt=entry['attempt'] + 1, started=self.clock().isoformat(timespec='seconds'),
                         started_any=False)
            entry.setdefault('jobs', {})
            entry.setdefault('results', {})
        attempt = entry['attempt']
        run = self.run_values(state, stage, info, attempt)
        spec = fill_run({k: v for k, v in raw.items() if k != 'steps'}, run)
        result = spec.get('seal') or spec.get('verdict')
        if result:
            entry['results'][str(attempt)] = result
        state['current'] = stage
        self.save(state)
        self.log(f'START {self.tag}-{stage}: attempt {attempt} #{info["pr"]} @{info["head"][:12]} main {run["main"][:12]}')
        t0 = time.monotonic()
        if spec['kind'] == 'record':
            return self.seal_release(state, stage, entry, info)
        rcs = {}
        for i, step in enumerate(raw['steps']):
            last = i == len(raw['steps']) - 1
            if step.get('internal'):
                rcs[step['name']] = self.run_internal(state, stage, fill_run(step, run))
                continue
            rcs[step['name']] = self.run_step(state, stage, entry, step, run, result=result if last else None)
        found = self.result_at(spec['kind'], result, stage=stage, state=state)
        if found is None:
            raise LoopError(f'{"seal" if spec["kind"] == "seal" else "verdict"} {result["path"]} missing on '
                            f'{result["host"]} after a zero exit')
        return self.seal_stage(state, stage, entry, spec, found, info, run, rcs, t0)

    def seal_stage(self, state, stage, entry, spec, found, info, run, rcs, t0=None, preserved=False) -> str:
        outcome, path, data = found
        entry.update(status='sealed', outcome=outcome, seal_sha256=sha256_bytes(data),
                     ended=self.clock().isoformat(timespec='seconds'))
        receipt = {'stage': stage, 'cycle': self.cycle, 'outcome': outcome, 'attempt': entry['attempt'],
                   'started': entry.get('started'), 'ended': entry['ended'],
                   'elapsed_s_this_session': None if t0 is None else round(time.monotonic() - t0, 1),
                   'review': info, 'run': run,
                   'jobs': {k: {'argv': v.get('argv'), 'rc': v.get('rc'), 'sessions': v.get('sessions')}
                            for k, v in (entry.get('jobs') or {}).items()},
                   'rcs': rcs, 'result_path': path, 'seal_sha256': entry['seal_sha256'],
                   'preserved_from_stopped_attempt': preserved,
                   'params_open_sha256': state.get('params_open_sha256')}
        if spec['kind'] in ('gate', 'screen'):
            receipt['verdict'] = json.loads(data)
        write_new(self.dir / f'{stage}.json', receipt)
        state['current'] = None
        self.save(state)
        self.log(f'END {self.tag}-{stage}: {outcome} ({path}, sha {entry["seal_sha256"][:16]})'
                 + (' preserved from a stopped attempt' if preserved else ''))
        return outcome

    def recover_result(self, state, stage, entry, raw) -> str | None:
        found = None
        for attempt, loc in sorted((entry.get('results') or {}).items(), key=lambda x: int(x[0])):
            got = self.result_at(raw['kind'], loc, stage=stage, state=state)  # Ambiguous on malformed evidence
            if got is not None:
                if found is not None:
                    raise Ambiguous(f'{stage}: results from more than one attempt ({found[0]} and {attempt})')
                found = (attempt, got)
        want = entry.get('recovered_sha256')
        if want:   # recovered from an old-parser refusal: only those exact bytes may seal (never a retry instead)
            attempt = str(entry.get('attempt'))
            if found is None or found[0] != attempt or sha256_bytes(found[1][2]) != want:
                got = 'absent' if found is None else f'attempt {found[0]} sha256 {sha256_bytes(found[1][2])}'
                raise Ambiguous(f'{stage}: recovered record attempt {attempt} sha256 {want} is {got}')
        if found is None:
            return None
        entry['attempt'] = int(found[0])
        return self.seal_stage(state, stage, entry, raw, found[1], (state['reviews'].get(machine.REVIEW_OF[stage]) or {}),
                               {'attempt': entry['attempt']}, {}, preserved=True)

    def run_internal(self, state, stage, step) -> str:
        if step['internal'] != 'write_merged':
            raise LoopError(f'{stage}/{step["name"]}: unknown internal step {step["internal"]!r}')
        if self.held():
            raise Held(f'hold before {stage}/{step["name"]}')
        self.guards(state, stage)
        return self.write_merged(step)

    def expected_merged(self, step) -> str:
        """The exact MERGED.json the locked merge step implies, recomputed from the hosts' sealed evidence.

        For every slice, in the step's order: the producer's own seal checker (``onpolicy_rows.py --check-seal``
        against this cycle's declaration and that slice's host, run on the artifact host) must pass, so a mirror
        missing a shard behind an unchanged DONE.json never merges; the DONE.json must be the producer's seal; a
        mirror must be byte-identical to its origin's DONE.json on the origin host.
        """
        host = step['host']
        slices, bound = [], {}
        for sl in step['slices']:
            path = sl['path'].rstrip('/')
            if not path.startswith('/'):
                raise LoopError(f'merge slice {path} must be absolute')
            if path in bound:
                raise Ambiguous(f'merge slice {path} listed twice in the locked step')
            check = sl.get('check')
            if not check:
                raise Ambiguous(f'merge slice {path}: the locked step names no producer seal check')
            rc, out = self.executor.run_check(host, check['cwd'], flatten(check['argv']))
            if rc != 0:
                raise Ambiguous(f'{host}:{path}: the producer seal check refuses the slice (rc {rc}): {out[-200:]}')
            text = self.executor.read(host, f'{path}/DONE.json')
            if text is None:
                raise Ambiguous(f'{host}:{path}/DONE.json missing: the slice is not sealed')
            try:
                done = json.loads(text)
            except ValueError as error:
                raise Ambiguous(f'{host}:{path}/DONE.json unreadable: {error}') from error
            if not isinstance(done, dict) or done.get('kind') != PRODUCER_DONE_KIND:
                raise Ambiguous(f'{host}:{path}/DONE.json is not a producer seal ({PRODUCER_DONE_KIND})')
            origin = sl.get('origin') or {'host': host, 'path': path}
            if (origin['host'], origin['path'].rstrip('/')) != (host, path):
                original = self.executor.read(origin['host'], f'{origin["path"].rstrip("/")}/DONE.json')
                if original is None or original != text:
                    raise Ambiguous(f'{host}:{path}/DONE.json differs from its origin {origin["host"]}:{origin["path"]}')
            slices.append(path)
            bound[path] = sha256_bytes(text.encode())
        merged = {'kind': MERGED_KIND, 'cycle': self.cycle, 'slices': slices, 'done_sha256': bound}
        return json.dumps(merged, indent=1) + '\n'

    def write_merged(self, step) -> str:
        """Publish the expected MERGED.json once (noclobber). An existing file is accepted only if byte-identical."""
        host, out = step['host'], step['out']
        text = self.expected_merged(step)
        if not self.executor.write_new(host, out, text):
            if self.executor.read(host, out) != text:
                raise Ambiguous(f'{host}:{out} exists and differs from the merge of the sealed slices')
        bound = json.loads(text)['done_sha256']
        self.log(f'NOTE {self.tag}-datagen: MERGED.json binds {len(bound)} slices '
                 f'({", ".join(v[:12] for v in bound.values())})')
        return 'written'

    def merge_step(self, state=None):
        """The locked (reviewed, sealed) plan's merge step; refuses when there is none."""
        path = self.dir / 'plan.json'
        if not path.exists():
            raise Ambiguous('no sealed plan: the expected merge cannot be recomputed')
        for step in read_json(path)['stages']['datagen']['steps']:
            if step.get('internal') == 'write_merged':
                return step
        raise Ambiguous('the sealed plan has no merge step')

    def start_job(self, state, stage, entry, key, job_raw, rec, meta):
        """Every new session (first or a producer's next) re-checks hold, review, head and seeds, and reads main and
        CONTRACT fresh, so no session starts on an obsolete approval or source pin."""
        if self.held():
            raise Held(f'hold before {stage}/{key} started')
        info = self.guards(state, stage)
        run = self.run_values(state, stage, info, entry['attempt'])
        job = fill_run(job_raw, run)
        argv = flatten(job['argv'])
        session = f'{self.tag}-{stage}-{key}-a{entry["attempt"]}-s{rec.get("sessions", 0) + 1}'
        rec['handle'] = self.executor.start(job['host'], session, job['cwd'], argv, job.get('nice'), dict(meta, job=job))
        rec['sessions'] = rec.get('sessions', 0) + 1
        rec['argv'] = argv
        rec.pop('rc', None)
        rec.pop('paused', None)
        entry['started_any'] = True
        self.save(state)
        self.log(f'NOTE {self.tag}-{stage}: started {key} ({job["host"]}, session {session}, '
                 f'#{info["pr"]} @{info["head"][:12]} main {run["main"][:12]})')

    def run_step(self, state, stage, entry, step, run, result=None) -> dict:
        raw_jobs = {f'{step["name"]}-{j["host"]}': j for j in step['jobs']}
        jobs = {k: fill_run({f: v for f, v in j.items() if f != 'argv'}, run) for k, j in raw_jobs.items()}
        for key, job in jobs.items():
            if job.get('requires_flags'):
                if not job.get('help_argv'):
                    raise LoopError(f'{stage}/{key}: requires_flags without help_argv')
                rec = entry['jobs'].get(key) or {}
                if not rec.get('flags_ok'):
                    text = self.executor.output(job['host'], job['cwd'], flatten(job['help_argv']))
                    missing = [f for f in job['requires_flags'] if f not in text]
                    if missing:
                        raise LoopError(f'{stage}/{key}: prerequisite missing: {flatten(job["help_argv"])[-2]} lacks {missing}')
                    entry['jobs'].setdefault(key, {})['flags_ok'] = True
        meta = {'stage': stage, 'kind': machine.KIND[stage], 'step': step['name'], 'result': result}
        while True:
            running = False
            for key, job in jobs.items():
                rec = entry['jobs'].setdefault(key, {})
                if rec.get('done'):
                    continue
                if 'handle' not in rec:
                    if self.held():
                        continue  # paused or not yet started: never start a session under a hold
                    self.start_job(state, stage, entry, key, raw_jobs[key], rec, meta)
                rc = self.executor.poll(rec['handle'])
                if rc is None:
                    running = True
                    self.pause_producer(state, job, rec)
                    continue
                rec['rc'] = rc
                if rc == 'lost':
                    if result is not None and self.result_at(machine.KIND[stage], result, stage=stage, state=state) is not None:
                        rec['done'] = True  # the result exists: never re-run a job that produced it
                        self.save(state)
                        continue
                    raise LoopError(f'{stage}/{key}: session {rec["handle"]["session"]} ended without an rc')
                if 'session_seal' in job:  # a resumable producer: sessions repeat until its seal appears
                    sealed = self.executor.read(job['host'], job['session_seal']) is not None
                    if rc == 0 and sealed:
                        rec['done'] = True
                    elif rc in (0, 4) and self.held():
                        rec['paused'] = True  # completed under the hold: relaunch on resume, same attempt
                        rec.pop('handle')
                    elif rc == 0 and rec['sessions'] < job.get('max_sessions', 1):
                        rec.pop('handle')
                    else:
                        raise LoopError(f'{stage}/{key}: rc {rc}, seal {"present" if sealed else "absent"} '
                                        f'after {rec["sessions"]} sessions')
                elif rc != 0:
                    raise LoopError(f'{stage}/{key}: rc {rc} (log {rec["handle"]["log"]} on {job["host"]})')
                else:
                    rec['done'] = True
                self.save(state)
            if all(entry['jobs'][k].get('done') for k in jobs):
                return {k: entry['jobs'][k].get('rc') for k in jobs}
            if not running:
                if self.held():
                    paused = sorted(k for k in jobs if entry['jobs'][k].get('paused'))
                    self.save(state)
                    raise Held(f'{stage} paused; producers stopped after their shard: {paused or "none started"}')
                continue  # a producer needs its next session: start it now (guards run per session)
            state['heartbeat'] = self.clock().isoformat(timespec='seconds')
            self.save(state)
            self.sleep(self.poll_s)

    def pause_producer(self, state, job, rec):
        hold = self.held()
        if hold and job.get('hold_file') and not rec.get('hold_marker'):
            marker = f'{"now" if hold == "now" else "shard"} {self.tag} runner pause {self.clock():%Y-%m-%d %H:%M}'
            if hold == 'now':
                marker = 'now'
            if self.executor.write_marker(job['host'], job['hold_file'], marker):
                rec['hold_marker'] = marker
                self.save(state)
                self.log(f'HOLD {self.tag}-datagen: producer hold written on {job["host"]}')

    def release_producer_holds(self, state):
        for stage in state['stages'].values():
            for key, rec in (stage.get('jobs') or {}).items():
                marker = rec.pop('hold_marker', None)
                if marker:
                    job = self.find_job(state, key)
                    if job and self.executor.remove_marker(job['host'], job['hold_file'], marker):
                        self.log(f'NOTE {self.tag}-datagen: producer hold removed on {job["host"]}')
                    # a live handle is kept (re-attached on resume); a paused job has none and relaunches
        self.save(state)

    def find_job(self, state, key):
        for stage in self.plan(state)['stages'].values():
            for step in stage.get('steps', []):
                for job in step['jobs']:
                    if f'{step["name"]}-{job["host"]}' == key and job.get('hold_file'):
                        return job
        return None

    def result_at(self, kind, loc, stage=None, state=None):
        """(outcome, path, bytes) of a stage result; None when the file is absent; Ambiguous when it exists but is
        not the expected artifact (fail closed: never seal or retry over malformed evidence). Seals are validated
        as the artifact their stage's tool writes (``validate_seal``), verdicts as computed PASS/FAIL records."""
        text = self.executor.read(loc['host'], loc['path'])
        if text is None:
            return None
        try:
            data = json.loads(text)
        except ValueError as error:
            raise Ambiguous(f'{loc["path"]} unreadable: {error}') from error
        if not isinstance(data, dict):
            raise Ambiguous(f'{loc["path"]}: not a JSON object')
        if kind == 'seal':
            self.validate_seal(state or {}, stage, loc, data, text.encode())
            return 'DONE', loc['path'], text.encode()
        if loc.get('rule') == 'gate':
            verdict = gate_verdict(stage, loc['path'], data)
            self.check_gate_identity(stage, loc['path'], data)
            return verdict, loc['path'], text.encode()
        verdict = data.get('verdict')
        if verdict not in ('PASS', 'FAIL'):
            raise Ambiguous(f'verdict {loc["path"]}: no computed PASS/FAIL')
        if loc.get('rule') == 'screen':
            gates = data.get('gates')
            gate = gates.get(loc['gate']) if isinstance(gates, dict) else None
            if not isinstance(gate, dict):
                raise Ambiguous(f'verdict {loc["path"]}: gate {loc["gate"]} is not a gate record')
            if not isinstance(gate.get('pass'), bool):
                raise Ambiguous(f'verdict {loc["path"]}: gate {loc["gate"]} pass is not a boolean')
            if (verdict == 'PASS') != gate['pass']:
                raise Ambiguous(f'verdict {loc["path"]}: overall {verdict} disagrees with {loc["gate"]}')
        return verdict, loc['path'], text.encode()

    def validate_seal(self, state, stage, loc, data, raw=b''):
        """The seal must be its stage's artifact, for this cycle, with every mandatory digest present and true."""
        path = loc['path']
        if stage == 'datagen':
            # row_stream.root_slices' MERGED.json: every listed slice bound by the sha256 of its DONE.json
            if data.get('kind') != MERGED_KIND or data.get('cycle') != self.cycle:
                raise Ambiguous(f'{path}: not this cycle\'s runner-written MERGED.json')
            slices, bound = data.get('slices'), data.get('done_sha256')
            if not (isinstance(slices, list) and slices and all(isinstance(x, str) and x for x in slices)
                    and len(set(slices)) == len(slices)):
                raise Ambiguous(f'{path}: slices must be a non-empty list of distinct names')
            if not isinstance(bound, dict) or set(bound) != set(slices) or not all(
                    isinstance(v, str) and HEX64.fullmatch(v) for v in bound.values()):
                raise Ambiguous(f'{path}: done_sha256 must bind every slice with a sha256')
            base = path.rsplit('/', 1)[0]
            for name in slices:
                done = f'{name if name.startswith("/") else base + "/" + name}/DONE.json'
                text = self.executor.read(loc['host'], done)
                if text is None or sha256_bytes(text.encode()) != bound[name]:
                    raise Ambiguous(f'{path}: slice {name} DONE.json missing or differs from its bound sha256')
            # the exact ordered slices, origins and digests the locked step implies (normal and recovery path)
            step = self.merge_step(state)
            if step['out'] != path or step['host'] != loc['host']:
                raise Ambiguous(f'{path}: not the locked merge step\'s output {step["host"]}:{step["out"]}')
            if raw != self.expected_merged(step).encode():
                raise Ambiguous(f'{path}: differs from the merge the locked step implies (slices, order or digests)')
            if not loc.get('cwd'):
                raise Ambiguous(f'{path}: the plan names no clone to verify the root from')
            checked = self.executor.verify_root(loc['host'], loc['cwd'], base)
            if checked.get('kind') != 'MERGED.json' or checked.get('seal') != sha256_bytes(raw):
                raise Ambiguous(f'{path}: row_stream sealed {checked.get("kind")} {str(checked.get("seal"))[:16]}, '
                                'not this MERGED.json')
            if len(set(checked.get('dirs') or [])) != len(slices):
                raise Ambiguous(f'{path}: slices resolve to fewer distinct directories than listed')
            return
        expect = {'train_value': ('value-stream-done', 'value_arm'), 'train_head': ('search-head-done', 'head_arm')}
        if stage not in expect:
            raise Ambiguous(f'{path}: no seal schema for stage {stage!r}')
        kind, arm_key = expect[stage]
        arm = ((state.get('params_open') or {}).get('train') or {}).get(arm_key)
        if data.get('kind') != kind:
            raise Ambiguous(f'{path}: kind {data.get("kind")!r}, expected {kind!r}')
        if not arm or data.get('arm') != arm:
            raise Ambiguous(f'{path}: arm {data.get("arm")!r}, expected this cycle\'s {arm!r}')
        for key in ('model_sha256', 'receipt_sha256'):
            if not (isinstance(data.get(key), str) and HEX64.fullmatch(data[key])):
                raise Ambiguous(f'{path}: {key} missing or not a sha256')
        if data.get('smoke') is not False:
            raise Ambiguous(f'{path}: smoke must be false (a smoke run never seals a loop stage)')

    def seal_release(self, state, stage, entry, info) -> str:
        records = {s: read_json(self.dir / f'{s}.json') for s in ('review_pins', 'dev', 'heldout')}
        record = {'name': f'{self.tag}-release-candidate', 'cycle': self.cycle,
                  'pins_review': records['review_pins'], 'dev_sha256': records['dev']['seal_sha256'],
                  'heldout_sha256': records['heldout']['seal_sha256'],
                  'note': 'Release candidate only: the release PR, promotion, merge of a release and any OpenHex '
                          'ladder change are Jerry\'s call. The next cycle generates with this seat.'}
        sha = write_new(self.dir / 'release.json', record)
        entry.update(status='sealed', outcome='DONE', seal_sha256=sha, ended=self.clock().isoformat(timespec='seconds'))
        self.save(state)
        self.log(f'END {self.tag}-release: DONE release candidate recorded (Jerry decides promotion)')
        return 'DONE'

    @staticmethod
    def mark_stopped(entry, error):
        """Operational stop: unsealed, retried later. Failed or lost jobs relaunch; finished and live ones keep
        their record so a retry re-attaches instead of starting a duplicate. Ambiguous evidence refuses for good."""
        if not entry or entry.get('status') not in ('running', 'stopped'):
            return
        if isinstance(error, Ambiguous):
            entry['status'] = 'refused'
            entry['reason'] = str(error)
            return
        if entry.get('status') != 'running':
            entry['reason'] = str(error)
            return
        entry['status'] = 'stopped'
        entry['reason'] = str(error)
        if not entry.get('started_any'):
            entry['attempt'] -= 1  # a guard refusal before any job started uses no attempt
        for rec in (entry.get('jobs') or {}).values():
            if rec.get('rc') not in (None, 0) or (rec.get('rc') == 0 and not rec.get('done')):
                rec.pop('handle', None)
                rec.pop('rc', None)

    def gate_identity(self, stage) -> dict:
        """What an offline gate's record must name: the sealed train stage's model and run dir, and the reviewed
        declaration's sha256 (the review_open render manifest)."""
        part = {'gate_value': 'value', 'gate_head': 'head'}[stage]
        receipt = read_json(self.dir / f'train_{part}.json')
        host = read_json(self.dir / 'plan.json')['stages'][f'train_{part}']['seal']['host']
        text = self.executor.read(host, receipt['result_path'])
        if text is None or sha256_bytes(text.encode()) != receipt.get('seal_sha256'):
            raise Ambiguous(f'{stage}: the sealed train_{part} DONE.json is missing or changed')
        decl = f'experiments/loop/c{self.cycle:02d}/{self.tag}-{part}.json'
        manifest = read_json(self.dir / 'review_open.json')['render_manifest']['outputs_sha256']
        return {'model_sha256': json.loads(text).get('model_sha256'), 'run': receipt['result_path'].rsplit('/', 1)[0],
                'declaration_sha256': manifest.get(decl)}

    def check_gate_identity(self, stage, path, data):
        """The gate record must be about this cycle's sealed candidate under its reviewed declaration."""
        want = self.gate_identity(stage)
        if stage == 'gate_value':
            got = {'model_sha256': (data.get('candidate') or {}).get('model_sha256'), 'run': data.get('candidate_run'),
                   'declaration_sha256': data.get('declaration_sha256')}
        else:
            got = {'model_sha256': data.get('model_sha256'), 'run': data.get('run'),
                   'declaration_sha256': data.get('declaration_sha256')}
        bad = {k: (got[k], want[k]) for k in want if not want[k] or got[k] != want[k]}
        if bad:
            raise Ambiguous(f'verdict {path}: not this cycle\'s candidate/declaration: {bad}')

    OLD_GATE_PARSER = 'no computed PASS/FAIL'   # the pre-fix refusal of every offline gate record (runner < #623)

    def recover_old_gate_refusals(self) -> list:
        """On resume: a gate stage refused only because the old validator wanted a 'verdict' key becomes 'stopped' if
        its single recorded attempt's file now validates (kind, smoke false, typed pass, consistent checks, sealed
        model, run dir and reviewed declaration). The next ``run`` seals that preserved record (no gate re-run).
        The refusal reason must be exactly the old parser's message for that recorded path; every other refusal
        stays terminal."""
        state = self.load()
        done = []
        for stage in GATE_KINDS:
            entry = state['stages'].get(stage) or {}
            results = entry.get('results') or {}
            if entry.get('status') != 'refused' or len(results) != 1:
                continue
            (attempt, loc), = results.items()
            if entry.get('reason') != f'verdict {loc["path"]}: {self.OLD_GATE_PARSER}' or int(attempt) != entry.get('attempt'):
                continue
            got = self.result_at(machine.KIND[stage], loc, stage=stage, state=state)   # Ambiguous: stays refused
            if got is None:
                continue
            digest = sha256_bytes(got[2])
            old = entry['reason']
            entry.update(status='stopped', reason=f'recovered attempt {attempt} ({got[0]}, sha256 {digest}) '
                                                  f'refused by the old gate parser: {old}', recovered_sha256=digest)
            self.save(state)
            self.log(f'NOTE {self.tag}-{stage}: recovered attempt {attempt}: computed {got[0]} in {loc["path"]} '
                     f'(sha256 {digest[:16]}), refused only by the old gate parser; the next run seals it')
            done.append((stage, got[0], digest))
        return done

    # ---------------------------------------------------------------------------------------- close
    def close(self, state, verdict: machine.Close):
        loop = self.loop_state()
        outcomes = self.outcomes(state)
        data_root = None
        if outcomes.get('datagen') == 'DONE':
            data_root = {'name': self.tag, 'shards': f'{self.tag}-datagen',
                         'declaration': f'loop/c{self.cycle:02d}/{self.tag}-datagen.json',
                         'pin': {'merged_sha256': state['stages']['datagen']['seal_sha256']}}
        candidate = None
        if verdict.outcome == 'PASS':
            candidate = dict(state['candidate'], release=str(self.dir / 'release.json'))
        record = machine.close_record(self.cycle, outcomes, self.head_enabled(state), state.get('best'), candidate,
                                      data_root, self.datagen_enabled(state))
        write_new(self.dir / 'closed.json', record)
        if state.get('params_open'):
            proposal = propose.propose(state['params_open'], record, candidate)
            write_new(self.dir / f'proposed-c{self.cycle + 1:02d}.params.json', proposal)
        state['closed'] = record
        loop['best'] = record['best_after']
        if data_root and data_root not in loop['data_roots']:
            loop['data_roots'].append(data_root)
        loop['closed'].append({'cycle': self.cycle, 'outcome': record['outcome'], 'reason': record['reason']})
        write_replace(self.root / 'loop.json', loop)
        self.save(state)
        self.log(f'END {self.tag}: cycle closed {record["outcome"]} ({record["reason"]}); data root '
                 f'{"carried" if data_root else "none"}; next: open cycle {self.cycle + 1} from the best seat')

    # ---------------------------------------------------------------------------------------- drive
    def run(self) -> str:
        """Advance until the cycle closes, waits for a review, holds or stops. Returns that terminal word."""
        state = self.load()
        if state.get('closed'):
            self.log(f'QUEUE DONE {self.tag}')
            return 'closed'
        try:
            while True:
                if self.held():
                    raise Held(f'hold file {self.root / "hold"}')
                step = machine.decide(self.outcomes(state), self.head_enabled(state), self.datagen_enabled(state))
                if isinstance(step, machine.Close):
                    self.close(state, step)
                    self.log(f'QUEUE DONE {self.tag}')
                    return 'closed'
                stage = step.stage
                if machine.KIND[stage] == 'review':
                    try:
                        outcome, sha = self.seal_review(state, stage)
                    except AwaitReview as wait:
                        self.save(state)
                        self.log(f'AWAIT {self.tag}-{stage}: {wait}')
                        return 'await'
                    state['stages'][stage] = {'status': 'sealed', 'outcome': outcome, 'attempt': 1, 'seal_sha256': sha}
                    self.save(state)
                    self.log(f'END {self.tag}-{stage}: PASS')
                    continue
                try:
                    self.run_stage(state, stage)
                except Held as hold:
                    self.save(state)
                    self.log(f'HOLD {self.tag}-{stage}: {hold}; resume with loop.py resume')
                    self.log(f'QUEUE STOPPED {self.tag}')
                    return 'held'
                except LoopError as error:
                    self.mark_stopped(state['stages'].get(stage), error)
                    self.save(state)
                    raise
        except Held as hold:
            self.save(state)
            self.log(f'HOLD {self.tag}: {hold}; resume with loop.py resume')
            self.log(f'QUEUE STOPPED {self.tag}')
            return 'held'
        except AwaitReview as wait:  # a compute stage's re-check found no PASS on the head
            self.save(state)
            self.log(f'STOP {self.tag}: {wait}')
            self.log(f'QUEUE STOPPED {self.tag}')
            return 'stopped'
        except LoopError as error:
            self.save(state)
            self.log(f'STOP {self.tag}: {error}')
            self.log(f'QUEUE STOPPED {self.tag}')
            return 'stopped'


def gate_verdict(stage, path, data) -> str:
    """PASS or FAIL of an offline gate's own record: its stage's ``kind``, ``smoke`` false, ``pass`` a real bool and
    ``checks`` a non-empty dict of bools whose all() is ``pass`` (and a ``verdict`` key, if any, agreeing). Anything
    else is Ambiguous (a smoke, an incomplete gate with None checks, a tampered or foreign record)."""
    want = GATE_KINDS.get(stage)
    if want is None or data.get('kind') != want:
        raise Ambiguous(f'verdict {path}: kind {data.get("kind")!r} is not {stage}\'s gate record {want!r}')
    if data.get('smoke') is not False:
        raise Ambiguous(f'verdict {path}: a smoke (or unmarked) gate record never seals')
    passed, checks = data.get('pass'), data.get('checks')
    if not isinstance(passed, bool):
        raise Ambiguous(f'verdict {path}: pass is not a boolean (no computed PASS/FAIL)')
    if not (isinstance(checks, dict) and checks and all(isinstance(v, bool) for v in checks.values())):
        raise Ambiguous(f'verdict {path}: checks must be a non-empty object of booleans')
    if set(checks) != GATE_CHECKS[stage]:
        raise Ambiguous(f'verdict {path}: checks {sorted(checks)} are not the declared set {sorted(GATE_CHECKS[stage])}')
    if all(checks.values()) != passed:
        raise Ambiguous(f'verdict {path}: pass {passed} disagrees with its checks {checks}')
    verdict = 'PASS' if passed else 'FAIL'
    if 'verdict' in data and data['verdict'] != verdict:
        raise Ambiguous(f'verdict {path}: verdict {data["verdict"]!r} disagrees with pass {passed}')
    return verdict


class AwaitReview(LoopError):
    pass


class Held(LoopError):
    pass


class Ambiguous(LoopError):
    """A result file exists but is not a well-formed result: never retried, never sealed."""
