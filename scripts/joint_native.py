"""Replay verified native move records for the joint model. No future inputs."""

from dataclasses import replace

from catan_ai.engine import Game, RESOURCES
from scripts.joint_inputs import joint_inputs
from catan_ai.observation import Observation
from catan_ai.unified_history import HISTORY
from scripts.direct_shards import record_moves


def actor_view(game, seat):
    obs = Observation.from_game(game, seat, include_events=False)
    return replace(obs, events=tuple(event['public'] for event in game.events[-HISTORY:]))


def native_rows(record, indices=None, *, encoder=None):
    """Emit only after the complete game validates. indices selects steps, not winners."""
    if record['winner'] is None:
        return []
    if len(record['players']) != 4 or record['winner'] not in range(4):
        raise ValueError('expected completed four-player game')
    game = Game.new(record['players'], record['seed'])
    rows = []
    for step, (seat, action, flags) in enumerate(record_moves(record)):
        if game.winner is not None or seat != game.current:
            raise ValueError(f'invalid actor or terminal at {step}')
        if flags is not None and flags not in ({}, {'explore': True}):
            raise ValueError('unknown supervision flags')
        selected = indices is None or step in indices
        placement = game.phase == 'setup_settlement'
        if selected:
            view = actor_view(game, seat)
            # T13 lacks exploration flags. Exclude the entire trigger set, since
            # exploration can also result in an offer or a development action.
            ambiguous = (flags is None and view.phase == 'actions'
                         and any(a['type'] in ('build_city', 'build_settlement') for a in view.actions))
            skip = ambiguous or bool(flags) or action['type'] == 'offer_trade' or len(view.actions) < 2
            winner = (record['winner'] - seat) % 4
            labels = dict(value=winner, policy=-100 if skip else view.actions.index(action),
                          belief=[[game.players[(seat + i) % 4].resources[r] for r in RESOURCES]
                                  for i in range(1, 4)])
            rows.append((joint_inputs(view, encoder=encoder), labels))
        game.apply(seat, action)
        if selected and placement:
            after = actor_view(game, seat)
            rows.append((joint_inputs(after, candidates=(), encoder=encoder), dict(placement_value=winner)))
    if (game.winner, game.turn) != (record['winner'], record['turns']):
        raise ValueError('replay outcome mismatch')
    return rows
