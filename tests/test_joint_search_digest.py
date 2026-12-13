from dataclasses import fields, replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from catan_ai.engine import Game, freeze  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from scripts.joint_search_digest import ReplayDigest  # noqa: E402


class Codec:
    """A deterministic test codec with the recorder's list representation for tuples."""
    @staticmethod
    def canonical(obj):
        if isinstance(obj, (list, tuple)):
            return [Codec.canonical(x) for x in obj]
        if isinstance(obj, dict):
            return sorted([k, Codec.canonical(v)] for k, v in obj.items())
        return str(obj)

    @staticmethod
    def _board(board):
        return [t.number for t in board.tiles]


def reference(obs):
    data = {f.name: (Codec._board(obs.board) if f.name == 'board' else Codec.canonical(getattr(obs, f.name)))
            for f in fields(obs)}
    return sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def test_history_cache_is_per_actor_and_invalidates_replaced_prefixes():
    game = Game.new(list('abcd'), 172)
    obs = Observation.from_game(game, 0)
    fast = ReplayDigest(Codec)
    a = freeze({'type': 'buy_development', 'drawn_card': 'knight'})
    b = freeze({'type': 'buy_development'})
    c = freeze({'type': 'roll', 'roll': [2, 4]})
    for seat, events in [(0, ()), (0, (a,)), (1, (b,)), (0, (a, c)), (1, (b, c)),
                         (0, (b, c)), (0, (a,)), (0, ()), (0, (c,))]:
        view = replace(obs, seat=seat, events=events)
        assert fast(view) == reference(view)
    new = replace(view, board=Game.new(list('abcd'), 173).board)
    assert fast(new) == reference(new)
    assert set(fast.history) == {0}
    with pytest.raises(TypeError):
        fast(game)


def test_mutable_events_never_cached():
    obs = replace(Observation.from_game(Game.new(list('abcd'), 172), 0), events=({'a': [1]},))
    fast = ReplayDigest(Codec)
    first = fast(obs)
    obs.events[0]['a'].append(2)
    assert first != fast(obs) == reference(obs)
    assert not fast.history


def test_benchmark_checks_both_hashes(monkeypatch):
    from scripts.joint_search_digest import benchmark
    game = Game.new(list('abcd'), 172)
    seat = game.current
    obs = Observation.from_game(game, seat)
    row = dict(obs_sha256=reference(obs), decision_index=0)
    monkeypatch.setattr(Codec, 'obs_digest', staticmethod(reference), raising=False)

    def reader(seed):
        return dict(players=list('abcd'), actions=[(seat, obs.actions[0], {})]), [row]

    assert benchmark(reader, [172], Codec)['observations'] == 1
    row['obs_sha256'] = '0'*64
    with pytest.raises(ValueError, match='mismatch'):
        benchmark(reader, [172], Codec)
