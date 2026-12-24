"""The one command to run before asking Codex to review a run. It repeats the checks that caused most HOLDs.

    uv run --group native python scripts/preflight.py --smoke 'scripts/my_run.sh --tiny'

It checks the branch against ``--base``, cheapest first, and stops at the first problem:

1. committed and pushed; run scripts that carry on after a failure or reuse a file because it exists; decisions made
   on rounded numbers; lint;
2. if a declaration changed: its seeds against every remote branch, freshly fetched, as ``screen_launch.py`` does;
3. every test that mentions a changed file, as CI runs it: plain Python in a fresh clone with CI's packages, so no
   local weights, builds or torch;
4. the changed tests, and those named after a changed file, on the native engine with local weights (``cython_run.py``,
   with CATAN_TILES_ACCEL=1 on a Mac);
5. the whole run, first step to final report, on tiny data.

From step 3 on it holds ``--slots`` Mini slots (scripts/mini_slot.py), taken once. It prints how long each step took and
the lines to paste into the ask, or exits 1. Tests stop after three failures.

Left out to stay under ten minutes: tests that only mention a changed file and need local weights, mostly replays of old
releases (47 minutes for #670, 2026-12-23). CI skips them too. The output counts their files; ``--all`` runs them, and
is required when shared code changes: the engine, policies, encodings or a release's identity (``SHARED``).
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import check_seed_blocks  # noqa: E402
import cython_run  # noqa: E402
import screen_launch  # noqa: E402
REUSE = re.compile(r'\[ +-[sef] [^]]*\]+ *\|\|(?! *(die|exit|return|continue|mkdir|touch|say|log|date|\{ *(echo|log|say))\b)')


SHARED = re.compile(r'src/catan_ai/|tools/openhex/|checkpoints/|scripts/(encoding_v3|tiles_v3|tiles_value_v3|_tiles_accel_v3'
                    r'|value_swap_seat|r20_closer_dc|two_nets|openhex_daemon)\.')


def shell_problems(text) -> list[str]:
    options = ' '.join(re.findall(r'^\s*set (-.*)$', text, re.M))
    out = []
    if not (re.search(r'-[a-z]*e', options) and 'pipefail' in options):
        out.append('1: needs "set -euo pipefail"; write "|| rc=$?" where a failure is expected')
    out += [f'{i}: reuses a file because it exists; use scripts/run_step.py'
            for i, line in enumerate(text.splitlines(), 1) if not line.lstrip().startswith('#') and REUSE.search(line)]
    return out


def rounding_problems(text) -> list[str]:
    """Comparisons with a value that came from round(...), directly, by name, or out of a local function."""
    tree, makers, out = ast.parse(text), {'round'}, set()

    def rounded(node, names):
        if isinstance(node, ast.Name):
            return node.id in names
        if isinstance(node, ast.Call):   # round(x), bound(x), abs(rounded), rounded.values()
            if isinstance(node.func, ast.Name) and node.func.id in makers:
                return True
            return any(rounded(n, names) for n in ([node.func.value] if isinstance(node.func, ast.Attribute) else node.args))
        parts = {ast.List: 'elts', ast.Tuple: 'elts', ast.ListComp: 'elt', ast.DictComp: 'value', ast.Subscript: 'value',
                 ast.BinOp: 'left', ast.UnaryOp: 'operand'}.get(type(node))
        found = getattr(node, parts) if parts else []
        return any(rounded(n, names) for n in (found if isinstance(found, list) else [found]))

    functions = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    makers |= {f.name for f in functions for n in ast.walk(f) if isinstance(n, ast.Return) and rounded(n.value, set())}
    for scope in functions or [tree]:
        names = set()
        for _ in range(2):   # a loop variable may be read before the walk meets its loop
            for node in ast.walk(scope):
                if isinstance(node, ast.Assign) and rounded(node.value, names):
                    names |= {t.id for t in node.targets if isinstance(t, ast.Name)}
                elif isinstance(node, ast.comprehension) and rounded(node.iter, names):
                    names |= {n.id for n in ast.walk(node.target) if isinstance(n, ast.Name)}
        out |= {n.lineno for n in ast.walk(scope) if isinstance(n, ast.Compare)
                and any(isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in n.ops)
                and any(rounded(side, names) for side in (n.left, *n.comparators))}
    return [f'{line}: compares a rounded number; round only for display' for line in sorted(out)]


def stems(changed) -> set[str]:
    """Names to look for in tests. Headers are left out: names such as ``search.h`` match unrelated tests."""
    return {Path(p).name.split('.')[0] for p in changed
            if p.endswith(('.py', '.sh', '.json', '.c', '.cpp', '.pyx')) and not p.startswith('tests/')}


def tests_for(changed, tests) -> list[str]:
    """The tests close to the change, tests that name a changed file, and tests that read every declaration if one changed."""
    names = stems(changed)
    words = re.compile(r'\b(' + '|'.join(map(re.escape, sorted(names))) + r')\b') if names else None
    every = any(p.startswith('experiments/') for p in changed)
    near = set(close_to(changed, tests))
    return sorted(p for p, text in tests.items() if p in near or (words and words.search(text))
                  or (every and 'experiments' in text and 'glob(' in text))


def close_to(changed, tests) -> list[str]:
    """The changed tests among ``tests``, and those named after a changed file: test_<name>*.py."""
    names = tuple('tests/test_' + name.replace('-', '_') for name in stems(changed))
    return [t for t in tests if t in changed or t.startswith(names)]


def file_problems(path) -> list[str]:
    path = Path(path)
    if path.suffix not in ('.sh', '.py') or path.name.startswith('test_') or not path.exists():
        return []
    text = path.read_text()
    if path.suffix == '.py':
        return [f'{path}:{p}' for p in rounding_problems(text)]
    shell = 'zsh' if 'zsh' in text.split('\n', 1)[0] else 'bash'
    parsed = subprocess.run([shell, '-n', str(path)], capture_output=True, text=True)
    return [parsed.stderr.strip()] * bool(parsed.returncode) + [f'{path}:{p}' for p in shell_problems(text)]


def git(*args) -> str:
    return subprocess.run(['git', *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def seed_problems(changed) -> list[str]:
    """Overlaps of the changed declarations with any remote branch. A valid control-bank replay has its own check."""
    configs = [(p, json.loads((ROOT / p).read_text())) for p in changed
               if re.fullmatch(r'experiments/[^/]+\.json', p) and (ROOT / p).exists()]
    configs = [(p, c) for p, c in configs if isinstance(c, dict) and not check_seed_blocks.replay_source(c)
               and (c.get('kind') == 'openhex-arena' or screen_launch.own_block(c))]
    if not configs:
        return []
    git('fetch', '-q', 'origin')
    remote, out = list(check_seed_blocks.remote_configs()), []
    for path, config in configs:
        try:
            hits = screen_launch.seed_hits(config, Path(path).name, remote)[2]
        except screen_launch.GuardError as error:
            out.append(f'{path}: {error}')
            continue
        hits = [h for h in hits if batch_of(h[2]) != batch_of(Path(path).name)]
        out += [f'{path}: seeds overlap {first}-{last} of {name}' for first, last, name in hits[:3]]
    return out


def batch_of(name) -> str:
    """The declaration whose games ``name`` holds: its own, or the batch it names when it only takes rows from recorded games."""
    path = ROOT / 'experiments' / name
    config = json.loads(path.read_text()) if path.exists() else {}
    return config.get('kind') != 'openhex-arena' and config.get('producer_declaration') or name


def native_command() -> list[str]:
    """How to run on the native engine here, or [] without weights (``cython_run`` binds them) or a build."""
    if not list((ROOT / 'checkpoints').glob('*.npz')):
        return []
    env = dict(os.environ, CATAN_ENGINE='cython', PYTHONPATH=str(ROOT / 'src'))
    if sys.platform == 'darwin':
        env['CATAN_TILES_ACCEL'] = '1'
    if not importlib.util.find_spec('Cython') and not cython_run.engine_ready(env):
        return []
    accel = ['env', 'CATAN_TILES_ACCEL=1'] if sys.platform == 'darwin' else []
    return [*accel, sys.executable, 'scripts/cython_run.py', '--']


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', default='origin/main')
    smoke = ap.add_mutually_exclusive_group(required=True)
    smoke.add_argument('--smoke', help='the real run, first step to final report, on tiny data')
    smoke.add_argument('--no-smoke', metavar='REASON')
    smoke.add_argument('--files', nargs='+', help='only read these scripts, in any repository, and report problems')
    ap.add_argument('--slots', type=int, default=1, choices=(1, 2, 3), help='test workers, and busy processes of the tiny run')
    ap.add_argument('--all', action='store_true', help='step 4 for every test that mentions a changed file; slow')
    args = ap.parse_args(argv)
    if args.files:
        problems = [p for path in args.files for p in file_problems(path)]
        print('\n'.join(problems) or 'no problems found')
        return bool(problems)
    os.chdir(ROOT)
    began, took = time.monotonic(), []
    head = git('rev-parse', 'HEAD')
    changed = git('diff', '--name-only', '--no-renames', f'{args.base}...HEAD').splitlines()
    problems = []
    if git('status', '--porcelain', '--untracked-files=no'):
        problems.append('tracked files are not committed')
    if not git('branch', '-r', '--contains', head):
        problems.append('HEAD is not pushed')
    problems += [p for path in changed for p in file_problems(ROOT / path)]
    native, shared = native_command(), [p for p in changed if SHARED.match(p) and not p.endswith('.md')]
    if shared and not args.all:
        problems.append(f'shared code changed ({shared[0]}): run with --all')
    if args.all and not native:
        problems.append('--all needs the native engine and local weights: run it where they are')
    tests = {str(p.relative_to(ROOT)): p.read_text() for p in (ROOT / 'tests').glob('test_*.py')}
    problems += [f'no test mentions {p}, which is shared code: nothing would check it' for p in shared
                 if (ROOT / p).exists() and not tests_for([p], tests)]
    problems = problems or seed_problems(changed)
    if not problems and subprocess.run([sys.executable, '-m', 'ruff', 'check', 'src', 'tests', 'scripts']).returncode:
        problems.append('ruff failed')
    if not problems and not os.environ.get('MINI_SLOT_HELD'):   # queue once, then start again inside the slots
        return subprocess.run([sys.executable, 'scripts/mini_slot.py', '-n', str(args.slots),
                               *([] if args.all else ['--short']), '--',
                               sys.executable, 'scripts/preflight.py', *argv]).returncode
    tests = tests_for(changed, tests)
    near = tests if args.all else close_to(changed, tests)
    pytest = ['pytest', '-q', '--maxfail=3', '-p', 'no:cacheprovider', '--durations=5']
    if importlib.util.find_spec('xdist'):   # uv sync --group ci
        pytest += ['-n', str(args.slots), '--dist', 'loadfile']
    steps = []
    if tests:
        steps.append((f'{len(tests)} test files as in CI', [
            'bash', '-euc', 'd=$(mktemp -d); trap \'rm -rf "$d"\' EXIT; git -c advice.detachedHead=false clone -q --shared . "$d/clone"; cd "$d/clone"; '
            'env -u CATAN_TILES_ACCEL -u VIRTUAL_ENV -u PYTHONPATH CATAN_ENGINE=python '
            'uv run -q --locked --group ci python -m "$@"', 'ci', *pytest, *tests]))
    if near:
        where = 'the native engine with local weights' if native else 'plain Python ONLY: no local weights or native build'
        steps.append((f'{len(near)} test files on {where}', [*native, sys.executable, '-m', *pytest, *near]))
    if args.smoke:
        steps.append(('tiny run', ['bash', '-euo', 'pipefail', '-c', args.smoke]))
    for name, command in steps:
        if problems:
            break
        start = time.monotonic()
        if subprocess.run(command).returncode:
            problems.append(f'{name} failed')
        took.append(f'{name}: {time.monotonic() - start:.0f} s')
    total = f'preflight took {(time.monotonic() - began) / 60:.1f} minutes, without the wait for a slot'
    if len(near) < len(tests):
        took.append(f'{len(tests) - len(near)} of these test files did not run with local weights (--all runs them)')
    if problems:
        print('PREFLIGHT STOPPED\n' + '\n'.join(f'- {p}' for p in [*problems, *took, total]))
        return 1
    print('\n'.join([f'PREFLIGHT PASSED at {head}', *(f'- {t}' for t in took), f'- {total}', '- tiny run: '
                     + (f'`{args.smoke}`' if args.smoke else f'none ({args.no_smoke})')]))
    return 0


if __name__ == '__main__':
    sys.exit(main())
