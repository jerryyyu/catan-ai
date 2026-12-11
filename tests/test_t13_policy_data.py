"""Torch-free tests for the T13 replay and information boundary."""

import gzip
import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from catan_ai.bots import make_policy  # noqa: E402
from catan_ai.engine import Game  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from catan_ai.unified_graph_features import decision_inputs  # noqa: E402
from catan_ai.unified_history import HISTORY  # noqa: E402
from scripts import t13_policy_data  # noqa: E402
from scripts.t13_policy_data import _canonical_sha, decisions, records  # noqa: E402


def test_record_reader_checks_seal_and_replay_checks_actor(tmp_path, monkeypatch):
    record = {'seed': 23, 'players': list('abcd'), 'winner': 1, 'turns': 4, 'actions': []}
    raw = gzip.compress(json.dumps(record).encode() + b'\n')
    config = {'split': {'train': [23, 1]}, 'shard_games': 1}
    declaration = tmp_path / 'declaration.json'
    declaration.write_text(json.dumps(config))
    monkeypatch.setattr(t13_policy_data, 'T13_DECLARATION', declaration)
    with pytest.raises(ValueError, match='explicit test access'):
        list(records(tmp_path, 'test', 0))
    outcomes = {'23': {'winner': 1, 'turns': 4}}
    seal = {'config': config, 'config_sha256': _canonical_sha(config),
            'action_record': {'schema': 'catan-action-record-v1'},
            'shard_actions_sha256': {'train-0000': hashlib.sha256(raw).hexdigest()},
            'shard_outcomes_sha256': {'train-0000': _canonical_sha(outcomes)}}
    (tmp_path / 'DONE.json').write_text(json.dumps(seal))
    (tmp_path / 'train-0000.json').write_text(json.dumps({
        'split': 'train', 'seeds': [23, 23], 'outcomes': outcomes,
    }))
    shard = tmp_path / 'train-0000.actions.jsonl.gz'
    shard.write_bytes(raw)
    assert list(records(tmp_path, 'train', 0)) == [record]
    with pytest.raises(ValueError, match='replay outcome mismatch'):
        decisions(record)
    game = Game.new(record['players'], record['seed'])
    with pytest.raises(ValueError, match='unexpected actor'):
        decisions(dict(record, actions=[[(game.current + 1) % 4, {}]]))
    shard.write_bytes(raw + b'changed')
    with pytest.raises(ValueError, match='move-record digest'):
        list(records(tmp_path, 'train', 0))



def test_replayed_rows_use_observation_legal_indices_and_relative_winner():
    seed = 91
    players = list('abcd')
    game = Game.new(players, seed)
    bots = [make_policy('planner_offer', seed * 4 + seat) for seat in range(4)]
    actions, expected = [], []
    for _ in range(4000):
        if game.winner is not None:
            break
        seat = game.current
        view = Observation.for_policy(game, seat, bots[seat])
        action = bots[seat].choose(view, seat)
        public = [event['public'] for event in game.events[-HISTORY:]]
        expected.append((view.actions, decision_inputs(view, public)))
        actions.append((seat, action))
        game.apply(seat, action)
    assert game.winner is not None
    assert any(action['type'] == 'offer_trade' for _, action in actions)
    record = {'seed': seed, 'players': players, 'winner': game.winner, 'turns': game.turn, 'actions': actions}
    replayed = decisions(record, afterstates=True)
    assert len(replayed) == len(actions)
    for (seat, action), (legal, inputs), row in zip(actions, expected, replayed):
        assert row['inputs'] == inputs
        assert row['value_target'] == (game.winner - seat) % 4
        if action['type'] == 'offer_trade':
            assert row['policy_target'] == -100
        else:
            assert row['policy_target'] >= 0
            assert legal[row['policy_target']] == action
