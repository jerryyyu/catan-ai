from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import preflight  # noqa: E402


def test_shell_rules_catch_the_held_forms():
    held = 'set -uo pipefail\n[ -s "$W/order.json" ] || $PY order\n[[ -e checkpoints/$f ]] || cp $f checkpoints/\n'
    assert [p.split(':')[0] for p in preflight.shell_problems(held)] == ['1', '2', '3']
    fine = 'set -euo pipefail\n[ -s in ] || die "no input"\n[ -d out ] || mkdir out\n[[ -e x ]] || { echo no; exit 1; }\n'
    assert preflight.shell_problems(fine) == []


def test_a_bound_rounded_inside_a_helper_is_caught_at_the_comparison():
    held = '''
def bound(mean, se):
    return [round(float(v), 6) for v in (mean, mean + 2.3263 * se)]
def check(rows):
    kept = {k: bound(*v) for k, v in rows.items()}
    return all(v[1] <= 0.0003 for v in kept.values())
'''
    assert [p.split(':')[0] for p in preflight.rounding_problems(held)] == ['6']
    assert preflight.rounding_problems(held.replace('round(float(v), 6)', 'float(v)')) == []
    shown = 'def show(x):\n    ok = x <= 0.5\n    return {"x": round(x, 2), "pass": ok}\n'
    assert preflight.rounding_problems(shown) == []


def test_a_changed_declaration_selects_the_tests_that_read_every_declaration():
    tests = {'tests/test_a.py': "(ROOT / 'experiments').glob('*.json')", 'tests/test_b.py': 'import td_actions',
             'tests/test_c.py': 'nothing'}
    assert preflight.tests_for(['experiments/new-gs.json'], tests) == ['tests/test_a.py']
    assert preflight.tests_for(['scripts/td_actions.py', 'tests/test_c.py'], tests) == ['tests/test_b.py', 'tests/test_c.py']
