"""Local arena seat for the pinned public catanrl 4p greedy release."""

import atexit
import hashlib
import json
import os
from pathlib import Path
import select
import subprocess
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]

COMMIT = '03037f56d5337ff14112c8ba5eab026f8ce20433'
CHECKPOINT = Path('runs/ppo-4p/main/checkpoints/e003650.pt')
CHECKPOINT_SHA = '096bbe1af8a6c55c849cf42dd51f7e7612f7425dfb0ff680cd6169eba1187213'
MANIFEST_SHA = {
    'config.json': '459f5053489f0b3eb0322cfc41a23823197654ffb3d8c5132b9b19ff921e333a',
    'run.json': '9d86ee8f23a6edc90160d24a022191a687b0a00f22d3677426cc802a7a02b3db',
}
SPEC = 'POLICY:ckpt=ppo-4p/main@e3650#813b2c61338f'
LABEL = 'POLICY:ppo-4p/main@e3650'
SEAT_SPEC = 'plugin:tools.openhex.catanrl:make'
CPPANATRON = 'ec0792b470b0d42f46dac140bf46cc4b93a44445'
COMPAT_ROOT = ROOT / 'runs/external/catanrl-openhex-v1'
COMPAT_BOARD_SHA = 'b341dcbf4b1bd6b4c7581098a1679a0bb047cb437447d88510033c25c982f2c7'
V2_ROOT = ROOT / 'runs/external/catanrl-openhex-v2'
LOCAL_CRITIC_VARIANTS = ('openhex-v1-value-only', 'openhex-v1-tight-batch', 'openhex-v2-tight-batch')
LOCAL_CRITIC = ROOT / 'runs/catanrl-local-critics/critic-v1.py'
LOCAL_CRITIC_SHA256 = '353ef9e0e3c54544781ab83893252e1e92a3d14bc76e5a264e5614351565ae96'
LOCAL_GRAPH_CRITIC = LOCAL_CRITIC.with_name('critic-graph-local-v2.py')
LOCAL_GRAPH_CRITIC_SHA256 = '8fc98965870e125cca20184d56587b269b2e1a2f83471d91bc682df3a27867d4'
V1_SPARSE_VARIANT = 'openhex-v1-native-graph'
V1_FUSED_VARIANT = 'openhex-v1-fused-residual'
V2_SPARSE_VARIANT = 'openhex-v2-native-graph'
SPARSE_VARIANTS = (V1_SPARSE_VARIANT, V1_FUSED_VARIANT, V2_SPARSE_VARIANT)
V2_SHARED_VARIANT = 'openhex-v2-shared-topology'
GRAPH_CRITIC_VARIANTS = (*SPARSE_VARIANTS, V2_SHARED_VARIANT)
V2_VARIANTS = ('openhex-v2', 'openhex-v2-tight-batch', V2_SHARED_VARIANT, V2_SPARSE_VARIANT)
VARIANTS = (None, 'openhex-v1', 'openhex-v1-value-only', 'openhex-v1-tight-batch',
            V1_SPARSE_VARIANT, V1_FUSED_VARIANT, *V2_VARIANTS)
WORKER = Path(__file__).with_name('catanrl_worker.py')


def verify(root):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()

    if git('rev-parse', 'HEAD') != COMMIT or git('status', '--porcelain', '--untracked-files=no',
                                                '--ignore-submodules=none'):
        raise ValueError('catanrl checkout differs from the pinned release')
    submodules = git('submodule', 'status', '--recursive').splitlines()
    if len(submodules) != 3 or any(line.startswith(('-', '+', 'U')) for line in submodules):
        raise ValueError('catanrl submodules must match the pinned release')
    if hashlib.sha256((root / CHECKPOINT).read_bytes()).hexdigest() != CHECKPOINT_SHA:
        raise ValueError('catanrl checkpoint differs from the pinned release')
    for name, want in MANIFEST_SHA.items():
        if hashlib.sha256((root / CHECKPOINT.parent.parent / name).read_bytes()).hexdigest() != want:
            raise ValueError(f'catanrl release bundle has an unexpected {name}')
    return {'commit': COMMIT, 'checkpoint_sha256': CHECKPOINT_SHA, 'spec': SPEC,
            'trades': True, 'release_files_sha256': MANIFEST_SHA.copy(),
            'submodule_commits': [line.split()[0] for line in submodules]}


def compatibility_core():
    package_dirs = list((COMPAT_ROOT / '.venv/lib').glob('python*/site-packages/cppanatron'))
    libraries = [lib for package in package_dirs for lib in package.glob('_core.*.so')]
    if len(libraries) != 1:
        raise ValueError('install the isolated catanrl OpenHex compatibility environment')
    return libraries[0]


def v2_core():
    libraries = list((V2_ROOT / 'native/cppanatron').glob('_core.*.so'))
    if len(libraries) != 1:
        raise ValueError('build the isolated CatanRL OpenHex v2 compatibility environment')
    return libraries[0]


def verify_v2_overlay(stock: Path, bridge_sha: str) -> str:
    original = stock / 'src/catanrl'
    overlay = V2_ROOT / 'upstream/catanrl'
    expected_paths = sorted(path.relative_to(original) for path in original.rglob('*.py'))
    actual_paths = sorted(path.relative_to(overlay) for path in overlay.rglob('*.py'))
    if actual_paths != expected_paths:
        raise ValueError('CatanRL v2 package file inventory differs from the pinned release')
    hashes = {}
    for path in actual_paths:
        name = path.as_posix()
        expected = bridge_sha if name == 'bridge/openhex.py' else hashlib.sha256(
            (original / path).read_bytes()).hexdigest()
        digest = hashlib.sha256((overlay / path).read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f'unexpected CatanRL v2 package source: {name}')
        hashes[name] = digest
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def identity(root, variant):
    if variant not in VARIANTS:
        raise ValueError(f'unknown catanrl arena variant {variant!r}')
    pin = verify(root)
    if variant in V2_VARIANTS:
        from .catanrl_rules_pin import RULE_SOURCES

        files = {}
        for path, (_, expected) in RULE_SOURCES.items():
            actual = hashlib.sha256((V2_ROOT / path).read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f'unexpected CatanRL v2 compatibility source: {path}')
            files[path] = actual
        pin.update(variant=variant, rule_sources_sha256=files,
                   overlay_sha256=verify_v2_overlay(root, files['upstream/catanrl/bridge/openhex.py']),
                   native_sha256=hashlib.sha256(v2_core().read_bytes()).hexdigest())
    elif variant is not None:
        board = COMPAT_ROOT / 'cppanatron/src/board.cpp'
        if hashlib.sha256(board.read_bytes()).hexdigest() != COMPAT_BOARD_SHA:
            raise ValueError('unexpected catanrl compatibility source')
        pin.update(variant=variant, board_sha256=COMPAT_BOARD_SHA,
                   native_sha256=hashlib.sha256(compatibility_core().read_bytes()).hexdigest())
    if variant in (*LOCAL_CRITIC_VARIANTS, *GRAPH_CRITIC_VARIANTS):
        path, digest = critic_artifact(variant)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError('install the hash-pinned local CatanRL critic')
        pin['local_critic_sha256'] = digest
    if variant in SPARSE_VARIANTS:
        from .catanrl_native_graph import DEFAULT, verify as verify_graph

        _, pin['graph_kernel'] = verify_graph(DEFAULT)
    if variant == V1_FUSED_VARIANT:
        from .catanrl_residual import verify as verify_residual

        _, pin['residual_kernel'] = verify_residual()
    return pin


def critic_artifact(variant):
    if variant in GRAPH_CRITIC_VARIANTS:
        return LOCAL_GRAPH_CRITIC, LOCAL_GRAPH_CRITIC_SHA256
    return LOCAL_CRITIC, LOCAL_CRITIC_SHA256


class Runtime:
    """One upstream Python process per arena worker, retaining one shared network."""

    def __init__(self, root, variant=None):
        self.identity = identity(root, variant)
        interpreter = (COMPAT_ROOT if variant else root) / '.venv/bin/python'
        args = [str(interpreter), '-P', '-s', str(WORKER), SPEC]
        if variant in V2_VARIANTS:
            args.extend([str(v2_core()), variant, str(V2_ROOT)])
        elif variant:
            args.extend([str(compatibility_core()), variant, ''])
        if 'local_critic_sha256' in self.identity:
            artifact, digest = critic_artifact(variant)
            args.extend((str(artifact), digest))
        if variant in SPARSE_VARIANTS:
            from .catanrl_native_graph import DEFAULT

            args.append(str(DEFAULT))
        if variant == V1_FUSED_VARIANT:
            from .catanrl_residual import DEFAULT as RESIDUAL

            args.append(str(RESIDUAL))
        env = {key: value for key, value in os.environ.items() if not key.startswith('PYTHON')}
        env.update(PYTHONHASHSEED='0', OPENBLAS_NUM_THREADS='1',
                   VECLIB_MAXIMUM_THREADS='1', OMP_NUM_THREADS='1')
        if variant in V2_VARIANTS:
            env['CATANRL_RUNS_DIR'] = str(root / 'runs')
        self.process = subprocess.Popen(
            args, cwd=root, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
        )
        atexit.register(self.close)
        try:
            if self.call({'op': 'probe'}) != LABEL:
                raise RuntimeError('catanrl worker loaded an unexpected policy')
        except Exception:
            self.close()
            raise

    def call(self, request):
        self.process.stdin.write(json.dumps(request, separators=(',', ':')) + '\n')
        self.process.stdin.flush()
        if not select.select([self.process.stdout], [], [], 60)[0]:
            self.close()
            raise RuntimeError('catanrl worker timed out')
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError('catanrl worker exited without a reply')
        reply = json.loads(line)
        if 'error' in reply:
            raise RuntimeError(reply['error'])
        return reply['result']

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()
        atexit.unregister(self.close)


def probe(variant=None):
    worker = Runtime(ROOT / 'runs/external/catanrl', variant)
    try:
        return worker.identity
    finally:
        worker.close()


_runtimes = {}


def runtime(variant):
    worker = _runtimes.get(variant)
    if worker is None or worker.process.poll() is not None:
        worker = _runtimes[variant] = Runtime(ROOT / 'runs/external/catanrl', variant)
    return worker


class CatanRLSeat:
    def __init__(self, client, color, seed, worker):
        self.client, self.color, self.worker = client, color, worker
        self.game_id = f'local-{seed}-{color}'
        self.seq = -1
        self.pending_sent = []
        self.started = False
        self.stats = {'errors': 0, 'decisions': 0, 'actions': 0,
                      'native_fallbacks': 0, 'replay_mismatches': 0}
        self.poll_ms, self.upstream_ms = [], []
        client.enable_events()

    def step(self):
        # The local table has a short stall limit. Complete a live offer's
        # bounded wait here while letting the other seats answer each poll.
        for _ in range(24):
            status, current = self._poll()
            if status != 'waiting' or not current:
                return status
            self.client.sleep(1)
        raise RuntimeError('catanrl did not complete its move within the local polling budget')

    def _poll(self):
        reply = self.client.get_state(self.game_id)
        if reply['game']['status'] != 'active':
            return 'over', False
        state = reply['state']
        if not self.started:
            board = self.client.get_board(self.game_id)['board']
            state['board'].update(tiles=board['tiles'], ports=board['ports'])
        events = self.client.get_events(self.seq)
        if events:
            self.seq = events[-1]['seq']
        started = perf_counter()
        result = self.worker.call({'op': 'step', 'id': self.game_id, 'color': self.color, 'state': state,
                                   'events': events, 'sent': self.pending_sent})
        self.poll_ms.append((perf_counter() - started) * 1000)
        self.upstream_ms.append(result['upstream_ms'])
        self.started = True
        self.pending_sent = []
        actions = result['actions']
        self.stats['native_fallbacks'] = result['native_fallbacks']
        self.stats['replay_mismatches'] = result['replay_mismatches']
        if 'placeholder_winner' in result:  # the worker's replay ended on a placeholder win (catanrl_worker.py)
            self.stats['placeholder_winner'] = result['placeholder_winner']
            if result['placeholder_fallbacks']:  # moves OpenHex awaited while the replay was over
                self.stats['placeholder_fallbacks'] = result['placeholder_fallbacks']
        if result['replay_mismatches']:
            self.stats['errors'] += 1
            raise RuntimeError('catanrl replay persistently differs from its OpenHex seat view')
        if not actions:
            return 'waiting', reply['game']['current_player_color'] == self.color
        self.stats['decisions'] += 1
        for action in actions:
            cursor = self.client.event_cursor()
            outcome = self.client.submit_action(self.game_id, action)
            if not outcome['success']:
                self.stats['errors'] += 1
                raise RuntimeError(f'catanrl action rejected: {outcome["error"]}')
            post = self.client.get_events(cursor) if action['type'] == 'proposeTrade' else []
            self.pending_sent.append([action, post])
            self.stats['actions'] += 1
        return 'acted', True

    def close(self):
        if self.started:
            self.worker.call({'op': 'close', 'id': self.game_id})

    def arena_diagnostics(self):
        return {**self.stats, 'poll_ms': self.poll_ms, 'upstream_ms': self.upstream_ms}


def make(*, client, color, seed, arg=None):
    return CatanRLSeat(client, color, seed, runtime(arg))
