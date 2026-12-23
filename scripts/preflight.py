"""The one command to run before asking Codex to review a run. It repeats the checks that caused most HOLDs.

    uv run python scripts/preflight.py --smoke 'scripts/my_run.sh --tiny'

It checks the branch against ``--base``: committed and pushed, lint, run scripts that carry on after a failure or
reuse a file because it exists, decisions made on rounded numbers, the tests that mention a changed file, and the
whole run from first step to final report on tiny data. It prints the lines to paste into the ask, or stops with exit 1.
Tests and the tiny run wait for a slot on the Mini (scripts/mini_slot.py).
"""
from __future__ import annotations

import argparse
import ast
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REUSE = re.compile(r'\[ +-[sef] [^]]*\]+ *\|\|(?! *(die|exit|return|continue|mkdir|touch|say|log|date|\{ *(echo|log|say))\b)')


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


def tests_for(changed, tests) -> list[str]:
    """Changed tests, tests that name a changed file, and tests that read every declaration if one changed."""
    names = {Path(p).stem for p in changed if p.endswith(('.py', '.sh', '.json')) and not p.startswith('tests/')}
    words = re.compile(r'\b(' + '|'.join(map(re.escape, sorted(names))) + r')\b') if names else None
    every = any(p.startswith('experiments/') for p in changed)
    return sorted(p for p, text in tests.items() if p in changed or (words and words.search(text))
                  or (every and 'experiments' in text and 'glob(' in text))


def file_problems(path) -> list[str]:
    path = Path(path)
    if path.suffix not in ('.sh', '.py') or path.name.startswith('test_'):
        return []
    text = path.read_text()
    if path.suffix == '.py':
        return [f'{path}:{p}' for p in rounding_problems(text)]
    shell = 'zsh' if 'zsh' in text.split('\n', 1)[0] else 'bash'
    parsed = subprocess.run([shell, '-n', str(path)], capture_output=True, text=True)
    return [parsed.stderr.strip()] * bool(parsed.returncode) + [f'{path}:{p}' for p in shell_problems(text)]


def git(*args) -> str:
    return subprocess.run(['git', *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', default='origin/main')
    smoke = ap.add_mutually_exclusive_group(required=True)
    smoke.add_argument('--smoke', help='the real run, first step to final report, on tiny data')
    smoke.add_argument('--no-smoke', metavar='REASON')
    smoke.add_argument('--files', nargs='+', help='only read these scripts, in any repository, and report problems')
    ap.add_argument('--slots', default='1', help='busy processes the tiny run starts at once')
    args = ap.parse_args(argv)
    if args.files:
        problems = [p for path in args.files for p in file_problems(path)]
        print('\n'.join(problems) or 'no problems found')
        return bool(problems)
    head = git('rev-parse', 'HEAD')
    changed = git('diff', '--name-only', '--diff-filter=d', f'{args.base}...HEAD').splitlines()
    problems = []
    if git('status', '--porcelain', '--untracked-files=no'):
        problems.append('tracked files are not committed')
    if not git('branch', '-r', '--contains', head):
        problems.append('HEAD is not pushed')
    problems += [p for path in changed for p in file_problems(ROOT / path)]
    tests = tests_for(changed, {str(p.relative_to(ROOT)): p.read_text() for p in (ROOT / 'tests').glob('test_*.py')})
    slot = [sys.executable, 'scripts/mini_slot.py', '-n']
    steps = [('ruff', [sys.executable, '-m', 'ruff', 'check', 'src', 'tests', 'scripts'])]
    if tests:
        steps.append((f'{len(tests)} test files', [*slot, '1', '--', sys.executable, '-m', 'pytest', '-q', *tests]))
    if args.smoke:
        steps.append(('tiny run', [*slot, args.slots, '--', 'bash', '-euo', 'pipefail', '-c', args.smoke]))
    for name, command in steps:
        if problems:
            break   # cheap findings first; do not spend a slot on a branch that needs an edit
        if subprocess.run(command, cwd=ROOT).returncode:
            problems.append(f'{name} failed')
    if problems:
        print('PREFLIGHT STOPPED\n' + '\n'.join(f'- {p}' for p in problems))
        return 1
    print(f'PREFLIGHT PASSED at {head}\n- {", ".join(name for name, _ in steps)}\n- tiny run: '
          + (f'`{args.smoke}`' if args.smoke else f'none ({args.no_smoke})'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
