"""Single learner with three frozen greedy seats in the native catanrl RL environment.

Run with the stock release environment's Python from its checkout. This uses
native four-player training rules. OpenHex domestic trading is evaluated by
the separate arena adapter.
"""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from operator import index
from pathlib import Path
from subprocess import check_output
import sys
from time import perf_counter

import numpy as np
import torch
from catanrl.bridge.openhex import native_for
from catanrl.envs.puffer import CatanPufferEnv, plan_env

POLICY = 'POLICY:ckpt=ppo-4p/main@e3650#813b2c61338f'
CHECKPOINT = Path('runs/ppo-4p/main/checkpoints/e003650.pt')
CHECKPOINT_SHA = '096bbe1af8a6c55c849cf42dd51f7e7612f7425dfb0ff680cd6169eba1187213'


@dataclass(frozen=True)
class Observation:
    features: np.ndarray
    legal_actions: np.ndarray


@dataclass(frozen=True)
class Transition:
    observation: Observation | None
    reward: float
    terminated: bool
    truncated: bool


class GreedyOpponentEnv:
    """The learner submits one masked action, then opponents play to its next turn."""

    def __init__(self, *, seat: int = 0, pool_seed: int = 134, map_count: int = 128, turn_limit: int = 150):
        if not 0 <= seat < 4:
            raise ValueError('learner seat must be in 0..3')
        if sha256(CHECKPOINT.read_bytes()).hexdigest() != CHECKPOINT_SHA:
            raise ValueError('catanrl native environment requires the pinned release checkpoint')
        self._native, self.label = native_for(POLICY, device='cpu')
        if self._native.level != 'private' or self._native.sample or self._native.needs_memory:
            raise ValueError('the frozen opponent must be the stateless private greedy policy')
        plan = plan_env({'dims': self._native.dims, 'scenarios': [{
            'game': 'base-4p', 'seats': ['learner'] * 4, 'shuffle_seats': False,
            'maps': map_count, 'turn_limit': turn_limit,
        }]}, pool_seed=pool_seed)
        self.map_pool = plan.pool
        self._env = CatanPufferEnv(plan.scenarios, names=['base-4p'], num_envs=1, dims=plan.dims,
                                 level='private', seed=pool_seed)
        self._seat = seat
        self._mask_start = self._native.model.mask_offset
        self._action_count = self._native.model.num_actions
        self._observation = None

    def reset(self, *, seed: int) -> Observation:
        self._env.reset(seed=seed)
        self._row, = np.flatnonzero(self._env.seat == self._seat)
        result = self._advance(None)
        if result.observation is None:
            raise RuntimeError('episode ended before the learner received an initial observation')
        return result.observation

    def step(self, action: int) -> Transition:
        action = index(action)
        if self._observation is None:
            raise RuntimeError('reset before stepping a new episode')
        mask = self._masks(self._env.observations[self._row])
        if not (0 <= action < self._action_count and mask[action]):
            raise ValueError('action is outside the learner legal-action mask')
        return self._advance(action)

    def _advance(self, action: int | None) -> Transition:
        for _ in range(5000):
            live = np.flatnonzero(self._env.acting)
            if self._row in live and action is None:
                row = self._env.observations[self._row]
                self._observation = Observation(row.copy(), self._masks(row).copy())
                return Transition(self._observation, 0.0, False, False)

            opponents = live[live != self._row]
            actions = np.full(self._env.num_agents, self._native.model.noop, dtype=np.int32)
            if len(opponents):
                rows = self._env.observations[opponents]
                masks = self._masks(rows)
                chosen = self._native.act(rows, masks, np.zeros(len(rows), dtype=np.uint64))
                if not masks[np.arange(len(rows)), chosen].all():
                    raise RuntimeError('frozen opponent chose an illegal action')
                actions[opponents] = chosen
            if self._row in live:
                actions[self._row] = action
                action = None
            _, rewards, terminals, truncations, _ = self._env.step(actions)
            truncated = bool(truncations[self._row])
            if terminals[self._row] or truncated:
                self._observation = None
                # PufferLib uses its terminal flag for both kinds of episode boundary.
                reward = 0.0 if truncated else float(rewards[self._row])
                return Transition(None, reward, not truncated, truncated)
        raise RuntimeError('RL environment failed to reach a learner decision or terminal state')

    def _masks(self, rows):
        return rows[..., self._mask_start:self._mask_start + self._action_count] > 0

    def close(self):
        self._env.close()


def check_truncation(seat):
    env = GreedyOpponentEnv(seat=seat, map_count=1, turn_limit=7)
    try:
        obs = env.reset(seed=134)
        illegal = int(np.flatnonzero(~obs.legal_actions)[0])
        edited_mask = obs.legal_actions.copy()
        obs.legal_actions[illegal] = True
        try:
            env.step(illegal)
        except ValueError:
            pass
        else:
            raise RuntimeError('editing an observation enabled an illegal action')
        obs.legal_actions[:] = edited_mask
        for _ in range(50):
            step = env.step(int(np.flatnonzero(obs.legal_actions)[0]))
            if step.observation is None:
                if not step.truncated or step.terminated:
                    raise RuntimeError('turn-limited episode did not report a distinct truncation')
                if step.reward != 0.0:
                    raise RuntimeError('truncated episode awarded a nonzero reward')
                return {'seat': seat, 'truncated': step.truncated, 'reward': step.reward}
            obs = step.observation
        raise RuntimeError('turn-limited episode failed to truncate')
    finally:
        env.close()


def smoke():
    began = perf_counter()
    project = Path(__file__).resolve().parents[2]
    source = check_output(['git', '-C', str(project), 'rev-parse', 'HEAD'], text=True).strip()
    if check_output(['git', '-C', str(project), 'status', '--porcelain'], text=True).strip():
        raise RuntimeError('the native RL smoke receipt requires clean source')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    env = GreedyOpponentEnv(map_count=1)
    runs = []
    try:
        for _ in range(2):
            start = perf_counter()
            obs = env.reset(seed=134)
            trace = sha256(obs.features.tobytes())
            for tick in range(5000):
                chosen = env._native.act(obs.features[None], obs.legal_actions[None], np.zeros(1, dtype=np.uint64))
                trace.update(chosen.astype('<i4').tobytes())
                result = env.step(int(chosen[0]))
                if result.observation is None:
                    if not result.terminated or result.truncated:
                        raise RuntimeError('seeded smoke episode did not reach a game winner')
                    runs.append({'decisions': tick + 1, 'terminated': result.terminated,
                                 'truncated': result.truncated, 'reward': result.reward,
                                 'trace_sha256': trace.hexdigest(), 'seconds': perf_counter() - start})
                    break
                obs = result.observation
                trace.update(obs.features.tobytes())
            else:
                raise RuntimeError('smoke episode exceeded its learner decision cap')
        if {k: v for k, v in runs[0].items() if k != 'seconds'} != {
                k: v for k, v in runs[1].items() if k != 'seconds'}:
            raise RuntimeError('seeded native RL reset failed trace parity')
        truncations = [check_truncation(seat) for seat in range(4)]
        return {
            'kind': 'catanrl-native-rl-smoke-v1', 'source': source, 'policy': env.label,
            'checkpoint_sha256': CHECKPOINT_SHA, 'pool': env.map_pool['hash'],
            'config': {'seed': 134, 'pool_seed': 134, 'map_count': 1, 'seat': 0, 'turn_limit': 150,
                       'episode_count': 2, 'truncation_turn_limit': 7, 'device': 'cpu'},
            'runs': runs, 'truncation_checks': truncations, 'elapsed_s': perf_counter() - began,
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='publish a smoke receipt at a fresh path')
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(project), str(project / 'src')]
    from scripts.artifact_guard import publish, refuse_existing
    from tools.openhex.catanrl import verify

    if args.out is not None:
        refuse_existing(args.out)
    release = verify(Path.cwd())
    receipt = {**smoke(), 'release': release}
    raw = json.dumps(receipt, indent=2) + '\n'
    if args.out is not None:
        publish(args.out, lambda path: path.write_text(raw))
    print(raw, end='')


if __name__ == '__main__':
    main()
