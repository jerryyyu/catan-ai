"""Reference reader: every decision of a ``direct_shards.py`` move record, rebuilt with no policy call.

    from decision_rows import decision_rows
    for d in decision_rows(record):          # record: one line of a <split>-NNNN.actions.jsonl.gz side file
        d.game, d.seat, d.legal, d.chosen_index, d.executed_action, d.explore, d.winner, d.observation()

This is a reference for the unified-transformer and graph-encoder work, not a training-format commitment: it shows how
policy, value and belief targets come out of a record (T13 v1 or T14 v2) and what each field means. The training
encoding is chosen by that lane.

Per decision, in game order:

- ``game``: the true engine state just before the action (``Game.new(players, seed)`` plus the earlier recorded
  actions). It is the live object the reader advances: read what you need before the next iteration and never mutate
  it. **It holds every seat's true hand and the development deck.** Those are hidden information: an encoder must
  build its inputs only from ``observation()`` and may use the true hands only as belief targets.
- ``seat``: the acting seat.
- ``legal``: ``game.legal_actions(seat)``, unchanged: the engine's enumerated legal actions in engine order, equal to
  what the acting seat's ``observation().legal_actions(seat)`` exposes (the policy's input slate).
- ``chosen_index``: the index of the recorded action in ``legal`` (edges compared sorted, as the engine does), or
  ``None`` when the recorded action is not in the slate. That happens only for a player trade offer
  (``offer_trade``), an open action the engine validates but does not enumerate. Such a row is **value-only**: mask
  its policy target (e.g. -100, as #121 does) and never add the offer to the slate, which would hand the policy its
  answer and give a target index the inference slate does not have (Codex HOLD on #123 @24840aa).
- ``executed_action``: the recorded action payload, always (for replay, a value target, or a separately supplied
  candidate slate).
- ``explore``: True when the producer's seeded end-turn exploration chose the action (mask it from policy losses),
  False when the policy chose it, None in v1 (T13) records, which did not flag it.
- ``winner``: the game's final winner (None for a truncated game); the value target of seat s is ``winner == s``.
- ``observation()``: ``Observation.for_policy(game, seat, None)``, exactly what a policy at this decision sees:
  public state, event history, and only the acting seat's own hand.
- ``index``: the action's position in the record.
"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from direct_shards import record_moves  # noqa: E402


def _key(action):
    action = dict(action)
    if isinstance(action.get('edge'), list):
        action['edge'] = sorted(action['edge'])
    return json.dumps(action, sort_keys=True)


class Decision:
    __slots__ = ('game', 'seat', 'legal', 'chosen_index', 'executed_action', 'explore', 'winner', 'index')

    def __init__(self, game, seat, legal, chosen_index, executed_action, explore, winner, index):
        self.game, self.seat, self.legal = game, seat, legal
        self.chosen_index, self.executed_action = chosen_index, executed_action
        self.explore, self.winner, self.index = explore, winner, index

    @property
    def policy_target(self):
        """True when the row has a policy target in ``legal`` (False: an offer row, value-only)."""
        return self.chosen_index is not None

    def observation(self):
        """The acting seat's policy view: public state and its own hand only (never other seats' hands)."""
        from catan_ai.observation import Observation
        return Observation.for_policy(self.game, self.seat, None)


def decision_rows(record):
    """Yield one ``Decision`` per recorded action, then check the record ends where the game did."""
    from catan_ai.engine import Game
    seed = record['seed']
    game = Game.new(record['players'], seed)
    for index, (seat, action, flags) in enumerate(record_moves(record)):
        if game.winner is not None:
            raise ValueError(f'seed {seed}: record continues after the game ended')
        if game.current != seat:
            raise ValueError(f'seed {seed}: record seat {seat} at a decision of seat {game.current}')
        legal = game.legal_actions(seat)
        keys = [_key(a) for a in legal]
        want = _key(action)
        if want in keys:
            chosen_index = keys.index(want)
        elif action.get('type') == 'offer_trade':
            chosen_index = None  # open action outside the slate: value-only row, the slate stays the engine's
        else:
            raise ValueError(f'seed {seed} action {index}: recorded {action} is not among the legal actions')
        explore = None if flags is None else bool(flags.get('explore'))
        yield Decision(game, seat, legal, chosen_index, json.loads(json.dumps(action)), explore, record['winner'],
                       index)
        game.apply(seat, json.loads(json.dumps(action)))
    if (game.winner, game.turn) != (record['winner'], record['turns']):
        raise ValueError(f'seed {seed}: the move record does not end where the game did')
