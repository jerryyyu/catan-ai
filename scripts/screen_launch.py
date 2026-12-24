"""Standard, fail-closed launch path for a predeclared OpenHex arena screen (docs/SCREEN_LAUNCH.md).

    python scripts/screen_launch.py guards --pr N --head H40 --config experiments/x.json --out runs/x-v1 \
        [--main M --contract C16] [--log-dir DIR] [--hold FILE ...] [--skip GUARD ...]
    python scripts/screen_launch.py run    --pr N --head H40 --config experiments/x.json --out runs/x-v1 \
        --workers 8 [--main M --contract C16] [--log-dir DIR] [--events FILE]
    python scripts/screen_launch.py wait-for --tmux NAME --log FILE --done-line 'QUEUE DONE x'
    python scripts/screen_launch.py wait-for --verdict runs/x-v1/verdict.json [--gate F-crl]

``guards`` runs every check below in order and stops at the first refusal (exit 1). ``run`` runs the guards
(no ``--skip``), then the config's declared arena command on Cython, then ``--verdict`` when the arena exits 0,
or exits 1 with ``summary.json`` written (the counted-crash class). ``wait-for`` blocks on an exact tmux session
and an exact done-line, or on a verdict file that must PASS (conditional launches).

The script runs from, and checks, the worktree it lives in (``--worktree`` overrides). Logs go to ``--log-dir``,
which must be outside the worktree, so no ``nohup.out`` or log ever dirties the clean-tree guard.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import check_seed_blocks  # noqa: E402
import prepare_screen_clone  # noqa: E402
import run_step  # noqa: E402

REPO = 'jerryyyu/catan-ai'
ET = ZoneInfo('America/New_York')
UV_PYTHON = ('uv', 'run', '-q', '--group', 'native', '--with', 'numpy', '--with', 'torch==2.15.0', 'python')
RUN_LOCK = Path.home() / '.cache/catan-screen-launch/run.lock'  # one screen at a time on a host
ROTATIONS = 4  # the arena plays every seed in 4 seat rotations: block [s, s + 4n - 1]
HEX40 = re.compile(r'[0-9a-f]{40}')
# A peer arena (games or admission) or a training job on this host. Matched against full command lines; the
# launcher's own process tree (ancestors and descendants) is excluded, so a wrapper shell never matches itself.
PEER_PATTERNS = (
    r'openhex_arena\.py\b.*\s--(config|admit-only)\b',
    r'parallel_search_eval\.py\b',
    r'\b(train_value|train_value_v2|finetune_value_v2|joint_fit|train_[A-Za-z0-9_]+)\.py\b',
)
GUARDS = ('python', 'head', 'clean', 'pr-head', 'holds', 'verdict', 'fetch', 'main-contract', 'artifacts',
          'seeds', 'peers', 'ram', 'out-absent', 'admit')


class GuardError(RuntimeError):
    pass


def run_checked(cmd, cwd, what, env=None) -> str:
    try:
        result = subprocess.run(list(cmd), cwd=cwd, env=env, capture_output=True, text=True)
    except OSError as error:
        raise GuardError(f'{what}: {error}') from error
    if result.returncode:
        tail = (result.stderr.strip().splitlines() or ['(no stderr)'])[-1]
        raise GuardError(f'{what} failed (rc {result.returncode}): {tail}')
    return result.stdout.strip()


# ---------------------------------------------------------------------------------------------- pure checks

def verdict_ok(bodies, head) -> tuple[bool, str]:
    """The latest ``Codex PASS``/``Codex HOLD`` comment must be a PASS whose first line names the full head."""
    if not HEX40.fullmatch(head or ''):
        return False, 'head is not a full 40-hex sha'
    verdicts = [b for b in bodies if isinstance(b, str) and b.startswith(('Codex PASS', 'Codex HOLD'))]
    if not verdicts:
        return False, 'no Codex verdict found'
    last = verdicts[-1]
    first = last.split('\n', 1)[0]
    if not last.startswith('Codex PASS'):
        return False, f'latest verdict is not a PASS: {first[:100]}'
    if head not in first:
        return False, f'latest PASS does not name {head}: {first[:100]}'
    return True, first[:100]


def contract_digest(text: str) -> str:
    """sha256[:16] of docs/CONTRACT.md as the shell launchers pinned it (``printf '%s\\n' "$(git show ...)"``)."""
    return hashlib.sha256((text.rstrip('\n') + '\n').encode()).hexdigest()[:16]


def own_block(config) -> list[tuple[int, int]]:
    """Seed intervals this config uses, arena blocks widened to all seat rotations."""
    out = [(a, z) for a, z, _ in check_seed_blocks.declared(config, [], '')]
    out += widened(config)
    return sorted(set(out))


def widened(config) -> list[tuple[int, int]]:
    seeds = config.get('seeds') if isinstance(config, dict) else None
    if config.get('kind') == 'openhex-arena' and isinstance(seeds, list) and len(seeds) == 2 \
            and all(isinstance(x, int) for x in seeds) and seeds[0] >= check_seed_blocks.MIN_SEED:
        return [(seeds[0], seeds[0] + ROTATIONS * seeds[1] - 1)]
    return []


def seed_hits(config, name, remote) -> tuple[int, int, list]:
    """Remote intervals (arena blocks widened x4) overlapping this config's widened block.

    Only an identical interval from a same-named config counts as our own declaration; anything else overlapping
    is a hit. Refuses when our own declaration is not visible on any remote ref (the PR head is not pushed).
    """
    mine = own_block(config)
    if not mine:
        raise GuardError('config declares no seed block')
    seen, own_seen, hits = 0, False, set()
    for other, source in remote:
        theirs = [(a, z) for a, z, _ in check_seed_blocks.declared(other, [], source)]
        theirs += widened(other) if isinstance(other, dict) else []
        for a, z in set(theirs):
            seen += 1
            if source == name and (a, z) in mine:
                own_seen = True
                continue
            if any(a <= hi and z >= lo for lo, hi in mine):
                hits.add((a, z, source))
    if not own_seen:
        raise GuardError(f'own declaration {name} with block {mine} is not on any remote ref')
    return seen, len(mine), sorted(hits)


def process_table() -> list[tuple[int, int, str]]:
    out = run_checked(['ps', '-axww', '-o', 'pid=,ppid=,command='], None, 'ps')
    rows = []
    for line in out.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            rows.append((int(parts[0]), int(parts[1]), parts[2] if len(parts) > 2 else ''))
    if not rows:
        raise GuardError('empty process table')
    return rows


def own_tree(rows, me) -> set[int]:
    parent = {pid: ppid for pid, ppid, _ in rows}
    tree, pid = {me}, me
    while pid in parent and parent[pid] not in tree and parent[pid] > 1:
        pid = parent[pid]
        tree.add(pid)
    frontier = [me]
    while frontier:
        nxt = [pid for pid, ppid, _ in rows if ppid in frontier and pid not in tree]
        tree.update(nxt)
        frontier = nxt
    return tree


def peers(rows, me, patterns=PEER_PATTERNS) -> list[tuple[int, str]]:
    mine = own_tree(rows, me)
    return [(pid, cmd) for pid, _, cmd in rows
            if pid not in mine and any(re.search(p, cmd) for p in patterns)]


def free_inactive_gb() -> float:
    if sys.platform == 'darwin':
        out = run_checked(['vm_stat'], None, 'vm_stat')
        page = int(re.search(r'page size of (\d+) bytes', out).group(1))
        pages = sum(int(m.group(2)) for m in re.finditer(r'^Pages (free|inactive):\s+(\d+)\.', out, re.M))
        return pages * page / 1e9
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024 / 1e9
    raise GuardError('cannot read free memory')


def strip_stamp(line: str) -> str:
    return re.sub(r'^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d [A-Z]{2,5} ', '', line.rstrip('\n'))


# ------------------------------------------------------------------------------------------- commands

def admit_command(py, config) -> list[str]:
    """``--admit-only`` takes the config as its own argument (there is no separate config flag here)."""
    return [*py, 'scripts/cython_run.py', '--', 'env', 'CATAN_TILES_ACCEL=1', *py,
            'scripts/openhex_arena.py', '--admit-only', str(config)]


def arena_command(py, config, out, workers, tiles_accel=True) -> list[str]:
    inner = [*py, 'scripts/openhex_arena.py', '--' + 'config', str(config), '--out', str(out),
             '--workers', str(workers), '--quiet']
    return [*py, 'scripts/cython_run.py', '--', *(['env', 'CATAN_TILES_ACCEL=1'] if tiles_accel else []), *inner]


def verdict_command(py, config, out) -> list[str]:
    return [*py, 'scripts/openhex_arena.py', '--verdict', str(config), str(out), '--out', str(Path(out) / 'verdict.json')]


def reading_command(py, config, out) -> list[str]:
    """A measurement (``measurement`` instead of gates) ends in a reading, never a verdict."""
    return [*py, 'scripts/second_table.py', str(config), str(out), '--out', str(Path(out) / 'reading.json')]


def resolve_python(worktree: Path, override=None) -> tuple[list[str], dict]:
    """The interpreter command and an environment in which a bare ``python`` resolves to the worktree venv."""
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    venv = worktree / '.venv' / 'bin'
    if venv.is_dir():
        env['PATH'] = os.pathsep.join([str(venv), env.get('PATH', '')])
    if override:
        return [override], env
    if shutil.which('uv', path=env.get('PATH')):
        return list(UV_PYTHON), env
    if (venv / 'python').exists():
        return [str(venv / 'python')], env
    raise GuardError('neither uv nor the worktree .venv/bin/python is available')


# ------------------------------------------------------------------------------------------- the guards

class Launch:
    def __init__(self, args):
        self.args = args
        self.worktree = Path(args.worktree).absolute()
        self.config_path = Path(args.config)
        self.out = Path(args.out)
        self.name = args.name or self.config_path.stem
        self.log_dir = Path(args.log_dir or Path.home() / '.cache/catan-screen-launch' / self.name).absolute()
        try:
            self.log_dir.resolve().relative_to(self.worktree.resolve())
        except ValueError:
            pass
        else:
            raise GuardError(f'--log-dir {self.log_dir} is inside the worktree')
        cfg = self.worktree / self.config_path
        if not cfg.is_file():
            raise GuardError(f'{self.config_path} not found in {self.worktree}')
        self.config = json.loads(cfg.read_text())
        self.py, self.env = resolve_python(self.worktree, args.python)
        self.events = Path(args.events) if getattr(args, 'events', None) else None
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def log(self, msg):
        now = datetime.now(ET)
        with (self.log_dir / 'queue.log').open('a') as handle:
            handle.write(f"{now:%Y-%m-%d %H:%M:%S} ET {msg}\n")
        if self.events:
            with self.events.open('a') as handle:
                handle.write(f"{now:%m-%d %H:%M} QUEUE {msg}\n")
        print(msg, flush=True)

    def git(self, *args, what=None):
        return run_checked(['git', *args], self.worktree, what or f'git {" ".join(args)}')

    # -- each returns a short detail string or raises GuardError
    def g_python(self):
        # A nested bare ``python`` (cython_run's inner command, a config's checks) must resolve too.
        code = ('import shutil, sys, numpy, torch; bare = shutil.which("python"); '
                'sys.exit("bare python is not on PATH") if not bare else print(sys.executable, bare, torch.__version__)')
        probe = run_checked([*self.py, '-c', code], self.worktree, 'python probe', self.env)
        return probe.splitlines()[-1]

    def g_head(self):
        if not HEX40.fullmatch(self.args.head):
            raise GuardError('--head must be the full 40-hex sha')
        head = self.git('rev-parse', 'HEAD')
        if head != self.args.head:
            raise GuardError(f'HEAD {head} != pin {self.args.head}')
        return head[:12]

    def g_clean(self):
        status = self.git('status', '--porcelain', '--untracked-files=all')
        if status:
            raise GuardError(f'tree not clean: {status.splitlines()[:3]}')
        return 'clean'

    def g_pr_head(self):
        got = run_checked(['gh', 'pr', 'view', str(self.args.pr), '-R', REPO, '--json', 'headRefOid',
                           '-q', '.headRefOid'], self.worktree, 'gh pr view')
        if got != self.args.head:
            raise GuardError(f'PR #{self.args.pr} head {got} != pin')
        return f'#{self.args.pr}'

    def g_holds(self):
        found = [str(p) for p in [self.worktree / 'hold', self.log_dir / 'hold', *map(Path, self.args.hold or [])]
                 if p.exists()]
        if found:
            raise GuardError(f'hold file present: {found}')
        return 'none'

    def g_verdict(self):
        raw = run_checked(['gh', 'api', '--paginate', f'repos/{REPO}/issues/{self.args.pr}/comments',
                           '--jq', '.[] | .body | @json'], self.worktree, 'gh api comments')
        try:
            bodies = [json.loads(line) for line in raw.splitlines() if line.strip()]
        except ValueError as error:
            raise GuardError(f'cannot parse comments: {error}') from error
        ok, msg = verdict_ok(bodies, self.args.head)
        if not ok:
            raise GuardError(msg)
        return msg[:60]

    def g_fetch(self):
        self.git('fetch', '-q', 'origin', what='git fetch origin')
        return 'fetched'

    def g_main_contract(self):
        line = self.git('ls-remote', 'origin', 'refs/heads/main', what='ls-remote main')
        main = line.split()[0] if line else ''
        if not HEX40.fullmatch(main):
            raise GuardError(f'cannot read origin main: {line!r}')
        if self.git('rev-parse', 'origin/main') != main:
            raise GuardError('origin/main differs from the remote main after fetch')
        if self.args.main and not (len(self.args.main) >= 7 and main.startswith(self.args.main)):
            raise GuardError(f'main moved to {main[:12]} (pin {self.args.main})')
        text = self.git('show', f'{main}:docs/CONTRACT.md', what='read CONTRACT')
        if not text.strip():
            raise GuardError('CONTRACT is empty')
        digest = contract_digest(text)
        if self.args.contract and digest != self.args.contract:
            raise GuardError(f'CONTRACT {digest} != pin {self.args.contract}')
        return f'main {main[:8]} CONTRACT {digest}'

    def g_artifacts(self):
        try:
            manifest = prepare_screen_clone.prepare(self.worktree, None, str(self.config_path),
                                                    ref=self.args.head, write=False)
        except (prepare_screen_clone.PrepareError, OSError, ValueError, KeyError) as error:
            raise GuardError(str(error)) from error
        return (f"{len(manifest['checkpoints'])} npz, {len(manifest['critics'])} critics, "
                f"identity {sorted(manifest['identity'])}")

    def g_seeds(self):
        cwd = os.getcwd()
        os.chdir(self.worktree)
        try:
            seen, mine, hits = seed_hits(self.config, self.config_path.name, check_seed_blocks.remote_configs())
        except (subprocess.CalledProcessError, RuntimeError, ValueError) as error:
            raise GuardError(f'seed scan: {error}') from error
        finally:
            os.chdir(cwd)
        if hits:
            raise GuardError(f'{len(hits)} seed overlaps, e.g. {hits[:3]}')
        return f'{seen} remote intervals, 0 overlaps with {own_block(self.config)}'

    def g_peers(self):
        found = peers(process_table(), os.getpid())
        if found:
            raise GuardError('peer arena/training running: ' + '; '.join(f'{p} {c[:120]}' for p, c in found[:3]))
        return 'none'

    def g_ram(self):
        gb = free_inactive_gb()
        if gb < self.args.min_ram_gb:
            raise GuardError(f'free+inactive RAM {gb:.1f} GB < {self.args.min_ram_gb}')
        return f'{gb:.1f} GB'

    def g_out_absent(self):
        if (self.worktree / self.out).exists() or (self.worktree / self.out).is_symlink():
            raise GuardError(f'{self.out} exists')
        return 'absent'

    def g_admit(self):
        if self.config.get('kind') != 'openhex-arena':
            raise GuardError(f"unsupported config kind {self.config.get('kind')!r} (openhex-arena only)")
        path = self.log_dir / 'admit.out'
        with path.open('w') as handle:
            rc = subprocess.run(admit_command(self.py, self.config_path), cwd=self.worktree, env=self.env,
                                stdout=handle, stderr=subprocess.STDOUT).returncode
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        if rc:
            raise GuardError(f'admit-only rc {rc} (see {path})')
        return f'rc 0, {path} sha {digest}'

    def guards(self, skip=()):
        unknown = set(skip) - set(GUARDS)
        if unknown:
            raise GuardError(f'unknown guards to skip: {sorted(unknown)}')
        done = []
        for name in GUARDS:
            if name in skip:
                self.log(f'  guard {name}: SKIPPED')
                continue
            try:
                detail = getattr(self, 'g_' + name.replace('-', '_'))()
            except GuardError as error:
                raise GuardError(f'{name}: {error}') from error
            except Exception as error:  # noqa: BLE001 - any unexpected failure is a refusal, never a pass
                raise GuardError(f'{name}: unexpected {type(error).__name__}: {error}') from error
            self.log(f'  guard {name}: ok ({detail})')
            done.append(name)
        return done


def cmd_guards(args) -> int:
    launch = Launch(args)
    launch.log(f'GUARDS {launch.name}: #{args.pr} @ {args.head[:12]} {args.config} -> {args.out}')
    try:
        launch.guards(args.skip or ())
    except GuardError as error:
        launch.log(f'STOP: {error}')
        return 1
    launch.log(f'GUARDS OK {launch.name}')
    return 0


def cmd_run(args) -> int:
    try:
        lock = run_step.claim(RUN_LOCK)   # the peer and out-absent guards look before they start; two launches can both pass
    except run_step.StepError as error:
        raise GuardError(str(error)) from error
    with lock:
        return run_locked(args)


def run_locked(args) -> int:
    launch = Launch(args)
    stop = f'QUEUE STOPPED {launch.name}'
    launch.log(f'START {launch.name}: #{args.pr} @ {args.head[:12]} {args.config} -> {args.out}, {args.workers} workers')
    try:
        launch.guards()
    except GuardError as error:
        launch.log(f'STOP: {error}')
        launch.log(stop)
        return 1
    accel = launch.config.get('tiles_accel') is True
    cmd = arena_command(launch.py, launch.config_path, launch.out, args.workers, accel)
    with (launch.log_dir / 'arena.out').open('w') as out, (launch.log_dir / 'arena.err').open('w') as err:
        rc = subprocess.run(cmd, cwd=launch.worktree, env=launch.env, stdout=out, stderr=err).returncode
    summary = launch.worktree / launch.out / 'summary.json'
    launch.log(f'END {launch.name} arena rc={rc} (summary.json {"present" if summary.exists() else "absent"})')
    for line in (launch.log_dir / 'arena.err').read_text(errors='replace').splitlines():
        if line.startswith('ARENA STALLED'):   # names the stuck seeds, never a result
            launch.log(line)
    if not (rc == 0 or (rc == 1 and summary.exists())):
        launch.log(f'VERDICT skipped (arena rc={rc})')
        launch.log(stop)
        return 1
    if 'measurement' in launch.config:
        with (launch.log_dir / 'reading.out').open('w') as out, (launch.log_dir / 'reading.err').open('w') as err:
            rc = subprocess.run(reading_command(launch.py, launch.config_path, launch.out), cwd=launch.worktree,
                                env=launch.env, stdout=out, stderr=err).returncode
        made = (launch.worktree / launch.out / 'reading.json').exists()
        launch.log(f'READING rc={rc} ({"written" if made else "absent, see " + str(launch.log_dir / "reading.err")})')
        launch.log(f'QUEUE DONE {launch.name}' if rc == 0 and made else stop)
        return 0 if rc == 0 and made else 1
    with (launch.log_dir / 'verdict.out').open('w') as out, (launch.log_dir / 'verdict.err').open('w') as err:
        vrc = subprocess.run(verdict_command(launch.py, launch.config_path, launch.out), cwd=launch.worktree,
                             env=launch.env, stdout=out, stderr=err).returncode
    verdict = launch.worktree / launch.out / 'verdict.json'
    launch.log(f'VERDICT rc={vrc} {summarize_verdict(verdict)}')
    # DONE means a computed verdict (a scientific FAIL included). A failed or invalid verdict computation stops the
    # queue, so a dependent wait-for on the done-line never releases after invalid receipts (Codex HOLD @d55469c).
    if vrc != 0 or computed_verdict(verdict) is None:
        launch.log(f'STOP: verdict not computed (rc={vrc}, see {launch.log_dir / "verdict.err"})')
        launch.log(stop)
        return 1
    launch.log(f'QUEUE DONE {launch.name}')
    return 0


def computed_verdict(path: Path) -> str | None:
    """``PASS`` or ``FAIL`` from a well-formed verdict.json with gates; None for anything else."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get('verdict') not in ('PASS', 'FAIL') \
            or not isinstance(data.get('gates'), dict) or not data['gates']:
        return None
    return data['verdict']


def summarize_verdict(path: Path) -> str:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return 'no verdict.json'
    parts = [f"{k} pass={x.get('pass')} point={x.get('point')} lcb={x.get('lcb')}"
             for k, x in (data.get('gates') or {}).items()]
    parts += [f"{k} point={x.get('point')} lcb={x.get('lcb')}" for k, x in (data.get('reported') or {}).items()]
    return f"overall={data.get('verdict')}; " + '; '.join(parts)


def tmux_alive(name) -> bool:
    if not shutil.which('tmux'):
        raise GuardError('tmux is not installed')
    return subprocess.run(['tmux', 'has-session', '-t', f'={name}'], capture_output=True).returncode == 0


def last_line(path: Path) -> str:
    lines = [line for line in Path(path).read_text().splitlines() if line.strip()]
    return lines[-1] if lines else ''


def verdict_passes(path: Path, gate=None) -> tuple[bool, str]:
    data = json.loads(Path(path).read_text())
    if data.get('verdict') != 'PASS':
        return False, f"verdict {data.get('verdict')!r}"
    if gate is not None and (data.get('gates') or {}).get(gate, {}).get('pass') is not True:
        return False, f'gate {gate} did not pass'
    return True, 'PASS' + (f' ({gate})' if gate else '')


def cmd_wait_for(args) -> int:
    deadline = time.monotonic() + args.timeout_h * 3600
    try:
        if args.verdict:
            path = Path(args.verdict)
            while True:
                try:
                    ok, msg = verdict_passes(path, args.gate)
                    break
                except (OSError, ValueError):
                    pass  # absent or still being written
                if time.monotonic() > deadline:
                    print(f'timeout waiting for {path}')
                    return 1
                time.sleep(args.poll_s)
            print(msg)
            return 0 if ok else 1
        if not (args.tmux and args.log and args.done_line):
            print('wait-for needs --verdict, or --tmux, --log and --done-line')
            return 2
        while tmux_alive(args.tmux):
            if time.monotonic() > deadline:
                print(f'timeout waiting for tmux ={args.tmux}')
                return 1
            time.sleep(args.poll_s)
        line = last_line(Path(args.log))
        if strip_stamp(line) != args.done_line:
            print(f'session ={args.tmux} ended; last line is not the done-line: {line!r}')
            return 1
        print(f'session ={args.tmux} ended with {args.done_line!r}')
        return 0
    except GuardError as error:
        print(f'wait-for: {error}')
        return 1


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)
    for name in ('guards', 'run'):
        p = sub.add_parser(name)
        p.add_argument('--pr', type=int, required=True)
        p.add_argument('--head', required=True, help='full 40-hex head the Codex PASS names')
        p.add_argument('--config', required=True, help='experiments/<name>.json, relative to the worktree')
        p.add_argument('--out', required=True, help='receipt directory, relative to the worktree; must not exist')
        p.add_argument('--main', help='origin main prefix pin (>= 7 hex)')
        p.add_argument('--contract', help='sha256[:16] pin of docs/CONTRACT.md on main')
        p.add_argument('--worktree', default=str(ROOT))
        p.add_argument('--name', help='queue name for log lines (default: config stem)')
        p.add_argument('--log-dir', help='outside the worktree (default ~/.cache/catan-screen-launch/<name>)')
        p.add_argument('--events', help='also append one-line events here')
        p.add_argument('--hold', action='append', help='extra hold-file path(s); any that exists stops the launch')
        p.add_argument('--min-ram-gb', type=float, default=6.0)
        p.add_argument('--python', help='interpreter override (default: uv run --group native ... python)')
        if name == 'guards':
            p.add_argument('--skip', action='append', choices=GUARDS, help='dry runs only; run never skips')
        else:
            p.add_argument('--workers', type=int, required=True)
    p = sub.add_parser('wait-for')
    p.add_argument('--tmux', help='exact tmux session name (matched as =NAME)')
    p.add_argument('--log', help='queue log whose last line must be the done-line')
    p.add_argument('--done-line', help="exact line, timestamp prefix stripped (e.g. 'QUEUE DONE r17')")
    p.add_argument('--verdict', help='verdict.json that must exist and PASS')
    p.add_argument('--gate', help='also require this gate to pass')
    p.add_argument('--poll-s', type=float, default=120)
    p.add_argument('--timeout-h', type=float, default=48)
    return ap


def main(argv=None) -> int:
    if sys.version_info < (3, 11):
        print('screen_launch: REFUSED: needs Python >= 3.11 (run it with uv run python)', file=sys.stderr)
        return 1
    args = parser().parse_args(argv)
    try:
        if args.command == 'guards':
            return cmd_guards(args)
        if args.command == 'run':
            return cmd_run(args)
        return cmd_wait_for(args)
    except GuardError as error:
        print(f'screen_launch: REFUSED: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
