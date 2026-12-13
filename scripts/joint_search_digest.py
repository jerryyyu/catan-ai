"""Cache canonical bytes of immutable public board and seat-specific observed events for S1."""
from dataclasses import fields
from hashlib import sha256
import json

from catan_ai.engine import FrozenDict
from catan_ai.observation import Observation


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':')).encode()


FIELDS = [(name, encode(name)+b':') for name in sorted(f.name for f in fields(Observation))]


class ReplayDigest:
    """One instance per reader. Recompute the entire SHA on every observation."""

    def __init__(self, recorder):
        self.recorder = recorder
        self.board = None
        self.history = {}

    def events(self, obs):
        if not obs.events:
            return b'[]'
        previous, data = self.history.get(obs.seat, ((), b''))
        if len(previous) > len(obs.events) or any(a is not b for a, b in zip(previous, obs.events)):
            previous, data = (), b''
        extra = obs.events[len(previous):]
        if any(type(e) is not FrozenDict for e in extra):
            return encode(self.recorder.canonical(obs.events))
        if extra:
            suffix = b','.join(encode(self.recorder.canonical(e)) for e in extra)
            data = data+b','+suffix if data else suffix
            self.history[obs.seat] = obs.events, data
        return b'['+data+b']'

    def __call__(self, obs):
        if type(obs) is not Observation:
            raise TypeError('only actor observations can be hashed')
        if self.board is not obs.board:
            self.board_bytes = encode(self.recorder._board(obs.board))
            self.board = obs.board
            self.history.clear()
        parts = []
        for name, prefix in FIELDS:
            if name == 'board':
                value = self.board_bytes
            elif name == 'events':
                value = self.events(obs)
            else:
                value = encode(self.recorder.canonical(getattr(obs, name)))
            parts.append(prefix+value)
        return sha256(b'{'+b','.join(parts)+b'}').hexdigest()


def benchmark(reader, seeds, recorder):
    """CPU seconds inside each digest on the same replayed observations, with no fitting."""
    from time import process_time
    from catan_ai.engine import Game

    fast = ReplayDigest(recorder)
    seconds = {'cached': 0., 'reference': 0.}
    count = 0
    for seed in seeds:
        record, rows = reader(seed)
        game = Game.new(record['players'], seed)
        for (seat, action, _), row in zip(record['actions'], rows, strict=True):
            obs = Observation.from_game(game, seat)
            for name, fn in [('cached', fast), ('reference', recorder.obs_digest)]:
                start = process_time()
                result = fn(obs)
                seconds[name] += process_time()-start
                if result != row['obs_sha256']:
                    raise ValueError(f'{name} observation mismatch at {seed}/{row["decision_index"]}')
            count += 1
            game.apply(seat, action)
    if not count:
        raise ValueError('empty benchmark')
    return dict(observations=count, cpu_seconds=seconds)
