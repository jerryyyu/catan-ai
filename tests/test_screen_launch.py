import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import check_seed_blocks  # noqa: E402
import prepare_screen_clone as prep  # noqa: E402
import screen_launch as sl  # noqa: E402

HEAD = 'a' * 40
ARENA = 'openhex_arena' + '.py'


def git(cwd, *args):
    return subprocess.check_output(['git', '-C', str(cwd), *args], text=True).strip()


def commit_all(cwd, msg='c'):
    git(cwd, 'add', '-A')
    git(cwd, '-c', 'user.email=t@example.org', '-c', 'user.name=T', 'commit', '-qm', msg)


# ------------------------------------------------------------------------------------------- verdict_ok

def test_verdict_ok_needs_latest_pass_naming_full_head():
    passed = f'Codex PASS @{HEAD}\nbody'
    assert sl.verdict_ok(['hi', passed], HEAD)[0]
    assert not sl.verdict_ok([passed, f'Codex HOLD @{HEAD}\nno'], HEAD)[0]          # HOLD after PASS
    assert not sl.verdict_ok([f'Codex PASS @{"b" * 40}'], HEAD)[0]                 # stale head
    assert not sl.verdict_ok([f'Codex PASS @{HEAD[:12]}'], HEAD)[0]                # short sha in the verdict
    assert not sl.verdict_ok([f'Codex PASS\n{HEAD}'], HEAD)[0]                     # head only in the body
    assert not sl.verdict_ok(['no verdict here'], HEAD)[0]
    assert not sl.verdict_ok([passed], HEAD[:12])[0]                               # pin must be full 40-hex


def test_contract_digest_matches_the_shell_pin_form():
    text = 'contract\n\n'
    shell = subprocess.run(['sh', '-c', 'printf "%s\\n" "$(cat)" | shasum -a256 | cut -c1-16'], input=text,
                           capture_output=True, text=True, check=True).stdout.strip()
    assert sl.contract_digest(text) == shell


# ------------------------------------------------------------------------------------------- commands

def test_admit_only_takes_the_config_as_its_argument():
    cmd = sl.admit_command(['py'], 'experiments/x.json')
    assert cmd[-2:] == ['--admit-only', 'experiments/x.json']
    assert '--config' not in cmd and cmd[:3] == ['py', 'scripts/cython_run.py', '--']
    assert cmd[cmd.index('--') + 1:cmd.index('--') + 3] == ['env', 'CATAN_TILES_ACCEL=1']


def test_arena_and_verdict_commands():
    cmd = sl.arena_command(['py'], 'experiments/x.json', 'runs/x', 8)
    tail = cmd[cmd.index('scripts/' + ARENA):]
    assert tail == ['scripts/' + ARENA, '--config', 'experiments/x.json', '--out', 'runs/x', '--workers', '8',
                    '--quiet']
    assert 'env' not in sl.arena_command(['py'], 'c', 'o', 1, tiles_accel=False)
    assert sl.verdict_command(['py'], 'c.json', 'runs/x')[-5:] == ['--verdict', 'c.json', 'runs/x', '--out',
                                                                   'runs/x/verdict.json']


# ------------------------------------------------------------------------------------------- peers

def test_peer_check_excludes_its_own_process_tree():
    rows = [
        (1, 0, 'launchd'),
        (100, 1, f'bash -c "python scripts/{ARENA} --config experiments/x.json"'),   # our wrapper shell
        (200, 100, 'python scripts/screen_launch.py run --config experiments/x.json'),  # us
        (300, 200, f'python scripts/{ARENA} --config experiments/x.json'),            # our child
        (400, 1, 'python scripts/train_value_v2.py --data d'),
        (500, 1, f'uv run python scripts/{ARENA} --admit-only experiments/y.json'),
        (600, 1, 'vim notes.txt'),
    ]
    assert sl.own_tree(rows, 200) == {100, 200, 300}
    assert [p for p, _ in sl.peers(rows, 200)] == [400, 500]
    assert sl.peers([row for row in rows if row[0] not in (400, 500)], 200) == []


def test_peer_check_does_not_match_itself_live():
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(5)', ARENA, '--config', 'experiments/self.json'])
    try:
        rows = sl.process_table()
        assert child.pid in {pid for pid, _, _ in rows}
        assert child.pid not in {pid for pid, _ in sl.peers(rows, os.getpid())}
        assert child.pid in {pid for pid, _ in sl.peers(rows, -1)}  # seen from outside the tree, it is a peer
    finally:
        child.kill()
        child.wait()


# ------------------------------------------------------------------------------------------- seeds

def arena(seed, n, **extra):
    return {'kind': 'openhex-arena', 'seeds': [seed, n], **extra}


def test_seed_scan_widens_arena_blocks_to_four_rotations():
    mine = arena(18_400_000, 100)
    assert sl.own_block(mine)[-1] == (18_400_000, 18_400_399)
    remote = [(mine, 'mine.json'), (arena(18_400_350, 10), 'other.json')]  # inside the 4x block only
    _, _, hits = sl.seed_hits(mine, 'mine.json', remote)
    assert hits == [(18_400_350, 18_400_359, 'other.json'), (18_400_350, 18_400_389, 'other.json')]
    # another arena whose own 4x block reaches into ours
    _, _, hits = sl.seed_hits(mine, 'mine.json', [(mine, 'mine.json'), (arena(18_399_800, 60), 'low.json')])
    assert [h[2] for h in hits] == ['low.json']
    _, _, hits = sl.seed_hits(mine, 'mine.json', [(mine, 'mine.json'), (arena(18_500_000, 10), 'far.json')])
    assert hits == []


def test_seed_scan_refuses_when_own_declaration_is_not_pushed_or_renamed_copy_differs():
    mine = arena(18_400_000, 100)
    with pytest.raises(sl.GuardError, match='not on any remote ref'):
        sl.seed_hits(mine, 'mine.json', [(arena(18_500_000, 10), 'far.json')])
    # a same-named config on another branch with a different block is still a hit
    _, _, hits = sl.seed_hits(mine, 'mine.json', [(mine, 'mine.json'), (arena(18_400_010, 5), 'mine.json')])
    assert hits and all(h[2] == 'mine.json' for h in hits)


def test_seed_guard_fails_closed_on_git_failure(tmp_path, monkeypatch):
    launch = make_launch(tmp_path)

    def broken(*args, **kwargs):
        raise subprocess.CalledProcessError(128, ['git', *args])
    monkeypatch.setattr(check_seed_blocks, '_git', broken)
    with pytest.raises(sl.GuardError, match='seed scan'):
        launch.g_seeds()


# ------------------------------------------------------------------------------------------- repo guards

def make_launch(tmp_path, contract='contract\n', head=None, **overrides):
    remote, work = tmp_path / 'remote.git', tmp_path / 'work'
    subprocess.check_call(['git', 'init', '-q', '--bare', '-b', 'main', str(remote)])
    subprocess.check_call(['git', 'init', '-q', '-b', 'main', str(work)])
    (work / 'docs').mkdir()
    (work / 'docs/CONTRACT.md').write_text(contract)
    (work / 'experiments').mkdir()
    (work / 'experiments/x.json').write_text(json.dumps(arena(18_400_000, 10)))
    commit_all(work)
    git(work, 'remote', 'add', 'origin', str(remote))
    git(work, 'push', '-q', 'origin', 'main')
    git(work, 'fetch', '-q', 'origin')
    args = argparse.Namespace(worktree=str(work), config='experiments/x.json', out='runs/x-v1', name=None,
                              log_dir=str(tmp_path / 'logs'), python=sys.executable, events=None,
                              head=head or git(work, 'rev-parse', 'HEAD'), pr=1, main=None, contract=None,
                              hold=None, min_ram_gb=0.0)
    for key, value in overrides.items():
        setattr(args, key, value)
    return sl.Launch(args)


def test_head_clean_holds_out_guards(tmp_path):
    launch = make_launch(tmp_path)
    assert launch.g_head() and launch.g_clean() == 'clean' and launch.g_holds() == 'none'
    assert launch.g_out_absent() == 'absent'
    launch.args.head = 'b' * 40
    with pytest.raises(sl.GuardError, match='!= pin'):
        launch.g_head()
    launch.args.head = 'b' * 12
    with pytest.raises(sl.GuardError, match='40-hex'):
        launch.g_head()
    (launch.worktree / 'nohup.out').write_text('stray')
    with pytest.raises(sl.GuardError, match='not clean'):
        launch.g_clean()
    (launch.log_dir / 'hold').write_text('')
    with pytest.raises(sl.GuardError, match='hold file'):
        launch.g_holds()
    (launch.worktree / 'runs/x-v1').mkdir(parents=True)
    with pytest.raises(sl.GuardError, match='exists'):
        launch.g_out_absent()


def test_main_and_contract_checked_read(tmp_path):
    launch = make_launch(tmp_path)
    detail = launch.g_main_contract()
    assert sl.contract_digest('contract\n') in detail
    launch.args.contract = '0' * 16
    with pytest.raises(sl.GuardError, match='CONTRACT'):
        launch.g_main_contract()
    launch.args.contract, launch.args.main = None, 'f' * 8
    with pytest.raises(sl.GuardError, match='main moved'):
        launch.g_main_contract()


def test_empty_contract_stops(tmp_path):
    launch = make_launch(tmp_path, contract='\n')
    with pytest.raises(sl.GuardError, match='empty'):
        launch.g_main_contract()


def test_missing_contract_stops(tmp_path):
    launch = make_launch(tmp_path)
    git(launch.worktree, 'rm', '-q', 'docs/CONTRACT.md')
    commit_all(launch.worktree)
    git(launch.worktree, 'push', '-q', 'origin', 'main')
    git(launch.worktree, 'fetch', '-q', 'origin')
    with pytest.raises(sl.GuardError, match='read CONTRACT failed'):
        launch.g_main_contract()


def test_log_dir_inside_worktree_is_refused(tmp_path):
    with pytest.raises(sl.GuardError, match='inside the worktree'):
        make_launch(tmp_path, log_dir=str(tmp_path / 'work' / 'logs'))


def test_guard_sequence_stops_at_first_refusal_and_logs_outside_tree(tmp_path):
    launch = make_launch(tmp_path, head='c' * 40)
    with pytest.raises(sl.GuardError, match='^head:'):
        launch.guards(skip=('python',))
    log = (launch.log_dir / 'queue.log').read_text()
    assert 'guard python: SKIPPED' in log and 'guard clean' not in log
    assert git(launch.worktree, 'status', '--porcelain') == ''


# ------------------------------------------------------------------------------------------- wait-for

def test_done_line_must_match_exactly(tmp_path):
    log = tmp_path / 'q.log'
    log.write_text('2026-12-16 10:00:00 ET START x\n2026-12-16 11:00:00 ET QUEUE DONE x\n')
    assert sl.strip_stamp(sl.last_line(log)) == 'QUEUE DONE x'
    log.write_text('2026-12-16 11:00:00 ET QUEUE DONE x2\n')
    assert sl.strip_stamp(sl.last_line(log)) != 'QUEUE DONE x'


def test_wait_for_verdict_requires_pass(tmp_path):
    path = tmp_path / 'verdict.json'
    path.write_text(json.dumps({'verdict': 'FAIL', 'gates': {'F-crl': {'pass': False}}}))
    assert sl.main(['wait-for', '--verdict', str(path), '--poll-s', '0']) == 1
    path.write_text(json.dumps({'verdict': 'PASS', 'gates': {'F-crl': {'pass': True}}}))
    assert sl.main(['wait-for', '--verdict', str(path), '--gate', 'F-crl', '--poll-s', '0']) == 0
    assert sl.main(['wait-for', '--verdict', str(path), '--gate', 'F-prod', '--poll-s', '0']) == 1
    assert sl.main(['wait-for', '--verdict', str(tmp_path / 'absent.json'), '--poll-s', '0',
                    '--timeout-h', '0']) == 1


# ------------------------------------------------------------------------------------------- clone prep

def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fake_clone(tmp_path, stems=('value_tiles_va_t9', 'value_tiles_va_t12s', 'u158', 'value-t15c')):
    clone, source = tmp_path / 'clone', tmp_path / 'source'
    for root in (clone, source):
        (root / 'checkpoints').mkdir(parents=True)
    for stem in stems:
        blob = stem.encode()
        (clone / 'checkpoints' / f'{stem}.meta.json').write_text(json.dumps({'npz_sha256': sha(blob)}))
        (source / 'checkpoints' / f'{stem}.npz').write_bytes(blob)
    critic = b'critic'
    (clone / 'tools/openhex').mkdir(parents=True)
    (clone / 'tools/openhex/catanrl.py').write_text(
        f"LOCAL_CRITIC_SHA256 = '{sha(critic)}'\nLOCAL_GRAPH_CRITIC_SHA256 = '{sha(b'graph')}'\n")
    (source / 'runs/catanrl-local-critics').mkdir(parents=True)
    (source / 'runs/catanrl-local-critics/critic-v1.py').write_bytes(critic)
    return clone, source


CONFIG = {'kind': 'openhex-arena', 'matchups': [{'candidate': 'plugin:scripts.value_swap_seat:make:checkpoints/value-t15c',
                                                 'opponents': ['plugin:tools.openhex.catanrl:make:openhex-v2-tight-batch']}]}


def test_checkpoints_and_critics_copied_and_verified(tmp_path):
    clone, source = fake_clone(tmp_path)
    out = prep.checkpoints(clone, source, CONFIG)
    assert set(out) == {f'checkpoints/{s}.npz' for s in ('value_tiles_va_t9', 'value_tiles_va_t12s', 'u158',
                                                          'value-t15c')}
    assert (clone / 'checkpoints/value-t15c.npz').read_bytes() == b'value-t15c'
    assert all(v['action'] == 'present' for v in prep.checkpoints(clone, None, CONFIG).values())  # verify only
    variants = prep.catanrl_variants(CONFIG)
    assert variants == ['openhex-v2-tight-batch']
    assert list(prep.critics(clone, source, variants)) == ['runs/catanrl-local-critics/critic-v1.py']


def test_missing_npz_refused(tmp_path):
    clone, source = fake_clone(tmp_path)
    (source / 'checkpoints/value_tiles_va_t9.npz').unlink()
    with pytest.raises(prep.PrepareError, match='value_tiles_va_t9.npz is missing'):
        prep.checkpoints(clone, source, CONFIG)
    with pytest.raises(prep.PrepareError, match='missing'):
        prep.checkpoints(clone, None, CONFIG)


def test_npz_without_pin_or_with_wrong_sha_refused(tmp_path):
    clone, source = fake_clone(tmp_path)
    (source / 'checkpoints/u158.npz').write_bytes(b'tampered')
    with pytest.raises(prep.PrepareError, match='sha256'):
        prep.checkpoints(clone, source, CONFIG)
    clone, source = fake_clone(tmp_path / 'b', stems=('value_tiles_va_t9', 'value_tiles_va_t12s', 'u158'))
    with pytest.raises(prep.PrepareError, match='value-t15c has no committed meta'):
        prep.checkpoints(clone, source, CONFIG)
    pinned = dict(CONFIG, artifacts={'value': {'stem': 'checkpoints/value_tiles_va_t9', 'npz_sha256': '0' * 64}})
    with pytest.raises(prep.PrepareError, match='differs from its committed meta'):
        prep.checkpoints(clone, source, pinned)


def test_missing_or_wrong_critic_refused(tmp_path):
    clone, source = fake_clone(tmp_path)
    (source / 'runs/catanrl-local-critics/critic-v1.py').unlink()
    with pytest.raises(prep.PrepareError, match='critic-v1.py is missing'):
        prep.critics(clone, source, ['openhex-v2-tight-batch'])
    (source / 'runs/catanrl-local-critics/critic-v1.py').write_bytes(b'other')
    with pytest.raises(prep.PrepareError, match='sha256'):
        prep.critics(clone, source, ['openhex-v2-tight-batch'])
    assert prep.critics(clone, source, []) == {}  # no catanrl seat: no critic needed


def test_identity_failure_fails_closed(tmp_path):
    clone, _ = fake_clone(tmp_path)
    with pytest.raises(prep.PrepareError, match='identity check failed'):
        prep.identities(clone, ['openhex-v2-tight-batch'], False)


def test_externals_link_and_refuse_mismatch(tmp_path):
    clone, source = fake_clone(tmp_path)
    for name in ('openhex', 'catanrl', 'catanrl-openhex-v1', 'catanrl-openhex-v2'):
        (source / 'runs/external' / name).mkdir(parents=True)
    out = prep.externals(clone, source, ['openhex-v2-tight-batch'], False)
    assert (clone / 'runs/external/catanrl').resolve() == (source / 'runs/external/catanrl').resolve()
    assert len(out) == 4
    with pytest.raises(prep.PrepareError, match='good-settler'):
        prep.externals(clone, source, [], True)
    (clone / 'runs/external/openhex').unlink()
    (clone / 'runs/external/openhex').mkdir()
    with pytest.raises(prep.PrepareError, match='resolves to'):
        prep.externals(clone, source, [], False)


def test_repo_pins_the_always_required_checkpoints():
    for stem in prep.ALWAYS_REQUIRED:
        assert json.loads((ROOT / f'checkpoints/{stem}.meta.json').read_text())['npz_sha256']
    constants = prep.module_constants(ROOT / 'tools/openhex/catanrl.py')
    assert len(constants['LOCAL_CRITIC_SHA256']) == 64
    assert {'SOURCE', 'WEIGHTS'} <= set(prep.module_constants(ROOT / 'tools/openhex/goodsettler.py'))
    assert prep.required_stems({'x': 'see checkpoints/value-t15c.'}) == sorted({*prep.ALWAYS_REQUIRED, 'value-t15c'})


# ------------------------------------------------------------------------------------------- run -> wait-for

@pytest.mark.parametrize('vrc, verdict, released', [
    (2, None, False),                                                         # PairingRefused: no verdict.json
    (0, {'verdict': 'FAIL', 'gates': {'F-crl': {'pass': False}}}, True),      # a computed scientific FAIL
    (0, {'verdict': 'PASS', 'gates': {'F-crl': {'pass': True}}}, True),
    (0, {'oops': 1}, False),                                                  # rc 0 but malformed verdict.json
])
def test_run_releases_dependent_wait_only_on_a_computed_verdict(tmp_path, monkeypatch, vrc, verdict, released):
    monkeypatch.setattr(sl, 'RUN_LOCK', tmp_path / 'run.lock')
    launch = make_launch(tmp_path)
    work, logs = launch.worktree, tmp_path / 'run-logs'
    real_run = subprocess.run

    def fake_run(cmd, *args, **kwargs):
        if 'scripts/' + ARENA not in cmd:
            return real_run(cmd, *args, **kwargs)
        out = work / 'runs/x-v1'
        if '--verdict' in cmd:
            if verdict is not None:
                (out / 'verdict.json').write_text(json.dumps(verdict))
            return subprocess.CompletedProcess(cmd, vrc)
        out.mkdir(parents=True)
        (out / 'summary.json').write_text('{}')
        return subprocess.CompletedProcess(cmd, 0)
    monkeypatch.setattr(sl.Launch, 'guards', lambda self, skip=(): [])
    monkeypatch.setattr(sl.subprocess, 'run', fake_run)
    rc = sl.main(['run', '--worktree', str(work), '--pr', '1', '--head', HEAD, '--config', 'experiments/x.json',
                  '--out', 'runs/x-v1', '--workers', '1', '--python', sys.executable, '--name', 'test',
                  '--log-dir', str(logs)])
    assert rc == (0 if released else 1)
    monkeypatch.setattr(sl, 'tmux_alive', lambda name: False)
    waited = sl.main(['wait-for', '--tmux', 'test', '--log', str(logs / 'queue.log'), '--done-line',
                      'QUEUE DONE test', '--poll-s', '0'])
    assert waited == (0 if released else 1)
    last = sl.strip_stamp(sl.last_line(logs / 'queue.log'))
    assert last == ('QUEUE DONE test' if released else 'QUEUE STOPPED test')


@pytest.mark.parametrize('rrc, written, done', [(0, True, True), (2, False, False), (0, False, False)])
def test_a_measurement_ends_in_a_reading_and_never_asks_for_a_verdict(tmp_path, monkeypatch, rrc, written, done):
    monkeypatch.setattr(sl, 'RUN_LOCK', tmp_path / 'run.lock')
    work, logs = make_launch(tmp_path).worktree, tmp_path / 'run-logs'
    cfg = work / 'experiments/x.json'
    cfg.write_text(json.dumps({**json.loads(cfg.read_text()), 'measurement': {}}))
    real_run = subprocess.run

    def fake_run(cmd, *args, **kwargs):
        out = work / 'runs/x-v1'
        assert '--verdict' not in cmd
        if 'scripts/second_table.py' in cmd:
            if written:
                (out / 'reading.json').write_text('{}')
            return subprocess.CompletedProcess(cmd, rrc)
        if 'scripts/' + ARENA not in cmd:
            return real_run(cmd, *args, **kwargs)
        out.mkdir(parents=True)
        (out / 'summary.json').write_text('{}')
        return subprocess.CompletedProcess(cmd, 1)   # an unhealthy game: the reader judges it
    monkeypatch.setattr(sl.Launch, 'guards', lambda self, skip=(): [])
    monkeypatch.setattr(sl.subprocess, 'run', fake_run)
    rc = sl.main(['run', '--worktree', str(work), '--pr', '1', '--head', HEAD, '--config', 'experiments/x.json', '--out', 'runs/x-v1',
                  '--workers', '1', '--python', sys.executable, '--name', 'test', '--log-dir', str(logs)])
    assert rc == (0 if done else 1)
    assert sl.strip_stamp(sl.last_line(logs / 'queue.log')) == ('QUEUE DONE test' if done else 'QUEUE STOPPED test')


def test_a_second_launch_on_the_host_is_refused_before_any_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(sl, 'RUN_LOCK', tmp_path / 'run.lock')
    monkeypatch.setattr(sl, 'run_locked', lambda args: pytest.fail('a second screen started'))
    with sl.run_step.claim(sl.RUN_LOCK), pytest.raises(sl.GuardError, match='already running'):
        sl.cmd_run(None)
