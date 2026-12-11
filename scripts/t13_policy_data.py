"""Read sealed T13 shards and rebuild graph-policy examples without calling a bot."""

import gzip
import hashlib
import io
import json
from pathlib import Path
import random

from catan_ai.engine import Game
from catan_ai.observation import Observation
from catan_ai.unified_graph_features import DETERMINISTIC_PLAN_ACTIONS, decision_inputs, graph_features, topology
from catan_ai.unified_history import HISTORY


def _canonical_sha(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(raw).hexdigest()


T13_DECLARATION = Path(__file__).resolve().parents[1] / 'experiments' / 'value-data-t13.json'


def records(root, split, index, *, allow_test=False):
    """Verify one compressed move shard against the seal and its outcome inventory."""
    if split != 'train' and not (split == 'test' and allow_test):
        raise ValueError('held-out T13 records require explicit test access')
    root = Path(root)
    seal = json.loads((root / 'DONE.json').read_bytes())
    if _canonical_sha(seal['config']) != seal['config_sha256']:
        raise ValueError('configuration digest does not match the seal')
    declared = json.loads(T13_DECLARATION.read_text())
    if seal['config']['split'] != declared['split']:
        raise ValueError('source seed blocks differ from the T13 declaration')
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


SETUP_DECISIONS = 16


def training_indices(record, stride=3):
    """Sample every game with a fixed game-local RNG; never condition on who won."""
    groups = [[], [], [], []]
    end_turns = 0
    for index, (_, action) in enumerate(record['actions']):
        kind = action['type']
        if index < SETUP_DECISIONS:
            groups[0].append(index)
        elif kind == 'end_turn':
            if end_turns % stride == record['seed'] % stride:
                groups[1].append(index)
            end_turns += 1
        elif kind in DETERMINISTIC_PLAN_ACTIONS:
            groups[2].append(index)
        else:
            groups[3].append(index)
    rng = random.Random(record['seed'])
    return sorted(rng.choice(group) for group in groups if group)


def _plan_endpoint(actions, step, seat, phase):
    """The endpoint of up to four observed, deterministic own-turn actions."""
    if phase != 'actions' or actions[step][1]['type'] not in DETERMINISTIC_PLAN_ACTIONS:
        return None
    endpoint = step
    for index in range(step + 1, min(step + 4, len(actions))):
        actor, action = actions[index]
        if actor != seat or action['type'] not in DETERMINISTIC_PLAN_ACTIONS:
            break
        endpoint = index
    return endpoint


def decisions(record, indices=None, *, afterstates=False):
    """Return one whole game's verified examples. Open-ended offers are value-only."""
    seat_count = len(record['players'])
    if seat_count != 4:
        raise ValueError('expected a four-player game')
    if record['winner'] is None:
        return []
    seed = record['seed']
    game = Game.new(record['players'], seed)
    examples = []
    selected = None if indices is None else set(indices)
    pending = {}
    end_turns = 0
    actions = record['actions']
    for step, (seat, action) in enumerate(actions):
        if game.winner is not None or seat != game.current:
            raise ValueError(f'{seed}: unexpected actor or terminal state at decision {step}')
        end_turn = game.phase == 'actions' and action['type'] == 'end_turn'
        value_point = end_turn and end_turns % 3 == seed % 3
        end_turns += int(end_turn)
        if selected is None or step in selected:
            view = Observation.from_game(game, seat, include_events=False)
            if action['type'] == 'offer_trade':
                # Open-ended offers are not a finite candidate in this prototype.
                target = -100
            else:
                try:
                    target = view.actions.index(action)
                except ValueError as exc:
                    raise ValueError(f'{seed}: recorded action absent from legal set at decision {step}') from exc
            prior = [event['public'] for event in game.events[-HISTORY:]]
            example = {
                'inputs': decision_inputs(view, prior),
                'policy_target': target,
                'value_target': (record['winner'] - seat) % seat_count,
                'phase': view.phase,
                'value_point': value_point,
                'step': step,
            }
            examples.append(example)
            if afterstates:
                endpoint = _plan_endpoint(actions, step, seat, view.phase)
                if endpoint is not None:
                    pending.setdefault(endpoint, []).append(example)
        game.apply(seat, action)
        if step in pending:
            after = graph_features(Observation.from_game(game, seat, include_events=False))
            for example in pending.pop(step):
                example['afterstate'] = after
    if (game.winner, game.turn) != (record['winner'], record['turns']):
        raise ValueError(f'{seed}: replay outcome mismatch')
    return examples


def game_batches(root, split, indices, *, allow_test=False):
    """Yield verified examples by game so callers can keep game-level splits."""
    for index in indices:
        for record in records(root, split, index, allow_test=allow_test):
            yield record['seed'], decisions(record)


def board_layout():
    """Canonical topology for constructing a model before it sees its first batch."""
    return topology(Game.new(list('abcd'), 0).board)
