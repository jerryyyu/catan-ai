"""Stack planner layers on a built bot, and hash seeded self-play of the result.

A layer is a mixin placed in front of the class a planner already has: the constructor, RNG draws and weights are
untouched, and ``super()`` reaches the planner below.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import cache
import hashlib
import json
import time
from typing import TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:
    from catan_ai.actions import Action
    from catan_ai.bots import Policy
    from catan_ai.observation import Observation

Record = Callable[[int, float], None]   # (seat, think seconds)

Bot = TypeVar('Bot')


@cache
def layered(mixin: type, base: type) -> type:
    return type(f'{mixin.__name__}_{base.__name__}', (mixin, base), {})


def compose(bot: Bot, mixin: type) -> Bot:
    """Put ``mixin`` in front of ``bot``'s class, in place."""
    bot.__class__ = layered(mixin, type(bot))  # type: ignore[arg-type]  # python/mypy#11470
    return bot


def rebind_choose(bot: Any) -> Any:
    """Route the instance ``choose`` of an encoder-v3 bot through its current class.

    ``tiles_value_v3.bind_planner`` wraps the bound ``choose`` of the class the bot had then (bind the decision's view
    to the v3 net, then decide), so layers added later need the wrapper rebuilt to see every decision."""
    if 'choose' not in vars(bot) or not hasattr(bot.net, 'bind'):
        raise ValueError("expected the v3 serving net's bound choose on the fast seat")
    serving = bot.net

    def bound_choose(view: Observation, seat: int) -> Action:
        serving.bind(view)
        action: Action = type(bot).choose(bot, view, seat)
        return action

    bot.choose = bound_choose
    return bot


def play_digest(names: Sequence[str], bots: Sequence[Policy], seed: int, record: Record | None = None) -> str:
    """SHA-256 of one seeded game's complete action sequence, winner and turn count. Every move is engine-checked."""
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    game = Game.new(list(names), seed)
    digest = hashlib.sha256()
    while game.winner is None and game.turn < 1000:
        seat = game.current
        view = Observation.for_policy(game, seat, bots[seat])
        started = time.perf_counter()
        action = bots[seat].choose(view, seat)
        if record is not None:
            record(seat, time.perf_counter() - started)
        digest.update(json.dumps([seat, action], sort_keys=True).encode())
        game.apply(seat, action)
    digest.update(json.dumps([game.winner, game.turn]).encode())
    return digest.hexdigest()
