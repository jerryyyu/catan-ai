"""The run script of the one-net plan (scripts/one_net_ultra.sh), really run: its producers are stand-ins, ``run_step.py`` is not."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not shutil.which('zsh') or not shutil.which('shasum'), reason='the script is zsh')
# Stands in for uv: "uv run ... python SCRIPT ARGS". run_step.py runs for real; a producer writes what it was given.
UV = f'''#!{sys.executable}
import json, os, pathlib, sys
args = sys.argv[sys.argv.index('python') + 1:]   # what follows the first python
name, get = args[0].split('/')[-1], lambda flag: args[args.index(flag) + 1]
if name == 'run_step.py':
    os.execv(sys.executable, [sys.executable, *args])
with open(os.environ['HOME'] + '/ran', 'a') as f:
    f.write(' '.join([name, *(get(k) for k in ('--arm', '--plan') if k in args)]) + '\\n')
if name == 'value_arms.py':
    out = pathlib.Path(get('--out'))
    for kind in (get('--arm') + '.pt', 'DONE.json'):
        (out / kind).write_text('trained')
elif name == 'tiles_v3.py':
    for k in ('--npz', '--meta'):
        pathlib.Path(get(k)).write_text('exported')
elif name == 'cython_run.py':   # ... -- env NAME=VALUE uv run ... python SCRIPT ARGS
    os.execv(sys.executable, [sys.executable, __file__, *args[args.index('env') + 2:]])
elif name == 'opening_duel.py':
    if os.path.exists(os.environ['HOME'] + '/break'):
        sys.exit(3)
    tiny = (json.dumps(dict(setup_s=[1.5, 2.5])) + '\\n') * 2
    pathlib.Path(get('--out')).write_text(tiny if '--tiny' in args else get('--version') if '--version' in args else 'size' if '--decide' in args else 'verdict')
elif name == 'one_net_check.py':
    pathlib.Path(get('--out')).write_text(pathlib.Path(get('--turn') + '.npz').read_text())
'''


class Bench:
    def __init__(self, tmp):
        self.home, self.repo = tmp / 'home', tmp / 'repo'
        self.runs = self.home / 'catan-rank/runs'
        for folder in ('.local/bin', 'catan-rank/runs/vt-nets'):
            (self.home / folder).mkdir(parents=True)
        for root in ('value-data-r22-500k', 'turn-rows-r22-100k', 'opening-rows-r22-370k', 'opening-playouts-62k', 'value-data-r20-500k-ultra'):
            (self.runs / root).mkdir()
            (self.runs / root / 'DONE.json').write_text(root)
        (self.runs / 'playout-ends-r22.npz').write_text('ends')
        for name in ('value-c02v.npz', 'value-c02m.npz', 'fastroll-1m.bin'):
            (self.runs / 'vt-nets' / name).write_text(name)
        for name, text in (('uv', UV), ('pgrep', '#!/bin/sh\nexit 1\n')):
            (self.home / '.local/bin' / name).write_text(text)
            (self.home / '.local/bin' / name).chmod(0o755)
        for name in ('scripts/one_net_ultra.sh', 'scripts/run_step.py', 'experiments/valtargets/c03.json', 'experiments/valtargets/c03o.json',
                     'experiments/setup-lookahead-duel.json'):
            (self.repo / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / name, self.repo / name)
        for name in ('src/a', 'tools/a', 'checkpoints/a'):
            (self.repo / name).parent.mkdir(exist_ok=True)
            (self.repo / name).write_text('a')
        self.git('init', '-q')
        self.commit()

    def git(self, *args):
        return subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', *args], cwd=self.repo, check=True, capture_output=True,
                              text=True).stdout.strip()

    def commit(self):
        self.git('add', '-A')
        self.git('commit', '-qm', 'x', '--allow-empty')

    def pin(self, name, roots):
        path = self.repo / f'experiments/valtargets/{name}.json'
        plan = json.loads(path.read_text())
        for root in roots:
            plan['roots'][root]['pin']['done_sha256'] = '0' * 64
        path.write_text(json.dumps(plan))
        self.commit()

    def run(self, *stage):
        (self.home / 'ran').write_text('')
        done = subprocess.run(['zsh', '-f', 'scripts/one_net_ultra.sh', self.git('rev-parse', 'HEAD'), *stage], cwd=self.repo, text=True,
                              capture_output=True, env={'HOME': str(self.home), 'PATH': '/usr/bin:/bin:/usr/sbin:/sbin'})
        return done.returncode, done.stdout + done.stderr, (self.home / 'ran').read_text().split('\n')[:-1]


@pytest.fixture
def bench(tmp_path):
    return Bench(tmp_path)


def test_the_openings_net_is_trained_later_and_alone(bench):
    code, said, ran = bench.run('train')
    assert code == 1 and 'not filled in' in said and not ran
    bench.pin('c03', ('r22_500k', 'r22_turns'))
    code, said, ran = bench.run('train')
    assert code == 0, said
    assert [r for r in ran if r.startswith('value_arms')] == ['value_arms.py c03n', 'value_arms.py c03v', 'value_arms.py c03m']
    made = {p: p.read_bytes() for p in bench.runs.rglob('*.step.json')}
    assert len(made) == 6
    for stage in (('train', 'open'), ('check', 'open'), ('openings',), ('spots',)):       # stopped by check 1
        code, said, ran = bench.run(*stage)
        assert code == 1 and 'on hold' in said and not ran
    plan = bench.repo / 'experiments/valtargets/c03o.json'
    plan.write_text(json.dumps({**json.loads(plan.read_text()), 'status': 'prepared, not run'}))
    bench.commit()
    code, said, ran = bench.run('train', 'open')
    assert code == 1 and 'c03o.json are not filled in' in said and not ran
    bench.pin('c03o', ('r22_500k', 'r22_turns', 'r22_open', 'r20_spots'))
    code, said, ran = bench.run('train', 'open')
    assert code == 0 and ran == ['value_arms.py c03o', 'tiles_v3.py'], said
    assert {p: p.read_bytes() for p in made} == made                # the first three receipts are as they were


def test_training_may_start_beside_games_but_not_beside_other_training(bench):
    bench.pin('c03', ('r22_500k', 'r22_turns'))
    pgrep = bench.home / '.local/bin/pgrep'
    for other, starts in (('value_arms', False), ('onpolicy_rows', False), ('openhex_arena', True)):
        pgrep.write_text(f'#!/bin/sh\necho "$2" | grep -q {other} && echo "1 python scripts/{other}" || exit 1\n')
        code, said, ran = bench.run('train')
        assert (code == 0 and len(ran) == 6) is starts and ('else is live' in said) is not starts, said


def test_a_changed_turn_net_cannot_inherit_the_pairs_check(bench):
    nets = bench.runs / 'vt-nets'
    for net in ('c03n', 'c03v', 'c03m'):
        for kind in ('npz', 'meta.json'):
            (nets / f'value-{net}.{kind}').write_text(f'{net} A')
    code, said, ran = bench.run('check')
    assert code == 0 and len(ran) == 2 and (nets / 'check-c03-pair.json').read_text() == 'c03m A', said
    code, said, ran = bench.run('check')
    assert code == 0 and not ran                                    # finished, nothing differs
    for kind in ('npz', 'meta.json'):
        (nets / f'value-c03m.{kind}').write_text('c03m B')
        code, said, ran = bench.run('check')
        assert code != 0 and not ran, said
        (nets / f'value-c03m.{kind}').write_text('c03m A')


def test_the_duel_plays_both_versions_once_beside_training_but_not_beside_other_games(bench):
    pgrep = bench.home / '.local/bin/pgrep'
    live = '#!/bin/sh\necho "$2" | grep -q %s && echo "1 python scripts/%s" || exit 1\n'
    for other in ('openhex_arena', 'onpolicy_rows', 'opening_rows'):
        pgrep.write_text(live % (other, other))
        code, said, ran = bench.run('duel')
        assert code == 1 and 'something else is live' in said and not ran
    pgrep.write_text(live % ('value_arms', 'value_arms'))
    code, said, ran = bench.run('clock')
    assert code == 1 and 'not a quiet machine' in said and not ran
    folder = bench.runs / 'setup-lookahead-duel'
    pgrep.write_text('#!/bin/sh\nexit 1\n')
    code, said, ran = bench.run('duel')
    assert code == 1 and 'not decided' in said and not ran          # the timing comes first
    code, said, ran = bench.run('clock')
    assert code == 0 and 'slowest 2.50 s' in said and (folder / 'size.json').read_text() == 'size', said
    pgrep.write_text(live % ('value_arms', 'value_arms'))
    assert not (folder / 'log.txt').exists()                                      # a refused start writes no line
    (bench.home / 'break').write_text('')
    code, said, ran = bench.run('duel')                             # training is live
    log = (folder / 'log.txt').read_text().splitlines()
    assert code == 3 and [line.split()[:2] for line in log] == [['DUEL', 'START'], ['DUEL', 'STOPPED']] and log[1].endswith('rc 3'), said
    (bench.home / 'break').unlink()
    (folder / 'alone.jsonl.step.json').unlink()
    code, said, ran = bench.run('duel')
    log = (folder / 'log.txt').read_text().splitlines()
    assert [line.split()[1] for line in log[2:]] == ['START', 'DONE'] and log[3].endswith('rc 0'), said
    assert code == 0 and [(folder / f'{v}.jsonl').read_text() for v in ('alone', 'combined')] == ['alone', 'combined'], said
    assert (folder / 'verdict.json').read_text() == 'verdict' and ran.count('opening_duel.py') == 3
    code, said, ran = bench.run('duel')
    assert code == 0 and 'opening_duel.py' not in ran, said
    (folder / 'size.json').write_text('another size')               # the games are bound to the decision they were played under
    code, said, ran = bench.run('duel')
    assert code != 0 and 'opening_duel.py' not in ran, said
