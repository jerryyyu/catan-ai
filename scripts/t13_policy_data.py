"""Read sealed T13 shards and rebuild graph-policy examples without calling a bot."""

import gzip
import hashlib
import io
import json
from pathlib import Path

from catan_ai.engine import Game
from catan_ai.observation import Observation
from catan_ai.unified_graph import HISTORY, decision_inputs, topology


def _canonical_sha(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(raw).hexdigest()


def records(root, split, index):
    """Verify one compressed move shard against the seal and its outcome inventory."""
    root = Path(root)
    seal = json.loads((root / 'DONE.json').read_bytes())
    if _canonical_sha(seal['config']) != seal['config_sha256']:
        raise ValueError('configuration digest does not match the seal')
    start, count = seal['config']['split'][split]
    shard_games = seal['config']['shard_games']
    if not 0 <= index < (count + shard_games - 1) // shard_games:
        raise ValueError(f'{split}: shard index out of range')
    if seal['action_record']['schema'] != 'catan-action-record-v1':
        raise ValueError('unsupported action record schema')
    stem = f'{split}-{index:04d}'
    lo = start + index * shard_games
    hi = min(lo + shard_games, start + count)
    metadata = json.loads((root / f'{stem}.json').read_bytes())
    if metadata['split'] != split or metadata['seeds'] != [lo, hi - 1]:
        raise ValueError(f'{stem}: shard split or seed range disagrees with its seal')
    if _canonical_sha(metadata['outcomes']) != seal['shard_outcomes_sha256'][stem]:
        raise ValueError(f'{stem}: outcome inventory digest does not match the seal')
    raw = (root / f'{stem}.actions.jsonl.gz').read_bytes()
    if hashlib.sha256(raw).hexdigest() != seal['shard_actions_sha256'][stem]:
        raise ValueError(f'{stem}: move-record digest does not match the seal')
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        for seed in range(lo, hi):
            record = json.loads(stream.readline())
            if record['seed'] != seed:
                raise ValueError(f'{stem}: expected seed {seed}')
            outcome = metadata['outcomes'][str(seed)]
            if any(record[key] != outcome[key] for key in ('winner', 'turns')):
                raise ValueError(f'{stem}: outcome mismatch for seed {seed}')
            yield record
        if stream.read(1):
            raise ValueError(f'{stem}: extra move records')


def decisions(record):
    """Return one whole game's verified examples. Open-ended offers are value-only."""
    seat_count = len(record['players'])
    if seat_count != 4:
        raise ValueError('expected a four-player game')
    if record['winner'] is None:
        return []
    seed = record['seed']
    game = Game.new(record['players'], seed)
    examples = []
    for step, (seat, action) in enumerate(record['actions']):
        if game.winner is not None or seat != game.current:
            raise ValueError(f'{seed}: unexpected actor or terminal state at decision {step}')
        view = Observation.from_game(game, seat, include_events=False)
        if action['type'] == 'offer_trade':
            # Engine offers have open-ended payloads; a chosen offer must never be
            # inserted into the inputs as a synthetic legal candidate.
            target = -100
        else:
            try:
                target = view.actions.index(action)
            except ValueError as exc:
                raise ValueError(f'{seed}: recorded action absent from legal set at decision {step}') from exc
        prior = [event['public'] for event in game.events[-HISTORY:]]
        examples.append({
            'inputs': decision_inputs(view, prior),
            'policy_target': target,
            'value_target': (record['winner'] - seat) % seat_count,
            'phase': view.phase,
        })
        game.apply(seat, action)
    if (game.winner, game.turn) != (record['winner'], record['turns']):
        raise ValueError(f'{seed}: replay outcome mismatch')
    return examples


def game_batches(root, split, indices):
    """Yield verified examples by game so callers can keep game-level splits."""
    for index in indices:
        for record in records(root, split, index):
            yield record['seed'], decisions(record)


def board_layout():
    """Canonical topology for constructing a model before it sees its first batch."""
    return topology(Game.new(list('abcd'), 0).board)
