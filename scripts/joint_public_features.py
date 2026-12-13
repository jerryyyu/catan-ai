"""Opt-in #172 replay features. Rebuild from observations, never retag old hashed caches."""

from catan_ai.unified_graph_features import HEXES, PLAYER_START, PLAYERS
from catan_ai.unified_history import HISTORY, history_ids
from scripts.joint_inputs import BoardEncoder


def _steal(actor, victim):
    # Both seats are already relative. Use the existing action vocabulary.
    return history_ids([dict(seat=actor, action=dict(type="steal", victim=victim))], 0)[-1]


_STEALS = {(a, v): _steal(a, v) for a in range(PLAYERS) for v in range(PLAYERS) if a != v}


class PublicEncoder(BoardEncoder):
    """One instance per game. Record schema in any new data or checkpoint declaration.

    Tile column 8 adds dice probability. Player columns 18 and 19 identify
    public award holders. The number and observer's global award flags remain.
    """

    schema = "joint-public-v3"

    def history(self, events, seat):
        tokens = super().history(events, seat)
        for i, event in enumerate(reversed(events[-HISTORY:]), 1):
            action = event["action"]
            field = {"settle": "partner", "offer_trade": "recipient"}.get(action["type"])
            if field and action.get(field) is not None:
                target, actor = action[field], event["seat"]
                if target == actor or any(type(s) is not int or not 0 <= s < PLAYERS
                                          for s in (target, actor, seat)):
                    raise ValueError("invalid trade seats")
                relative = {**action, field: (target - seat) % PLAYERS}
                tokens[-i] = history_ids([dict(event, action=relative)], seat)[-1]
                continue
            if action["type"] != "steal":
                continue
            actor, victim = event["seat"], action["victim"]
            if actor == victim or any(type(s) is not int or not 0 <= s < PLAYERS for s in (actor, victim, seat)):
                raise ValueError("invalid steal seats")
            tokens[-i] = _STEALS[(actor - seat) % PLAYERS, (victim - seat) % PLAYERS]
        return tokens

    def graph(self, view):
        rows = super().graph(view)
        if getattr(self, "_pip_board", None) is not self.board:
            self._pips = tuple((6 - abs(7 - tile.number)) / 36 if tile.number else 0.
                               for tile in self.board.tiles)
            self._pip_board = self.board
        rows[:HEXES, 8] = self._pips
        for col, holder in enumerate((view.longest_road_holder, view.largest_army_holder), 18):
            if holder is not None:
                if type(holder) is not int or not 0 <= holder < PLAYERS:
                    raise ValueError("invalid award seat")
                rows[PLAYER_START + (holder - view.seat) % PLAYERS, col] = 1.
        return rows
