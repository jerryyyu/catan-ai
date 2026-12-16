"""Offline qualification only. Replay an entire ordered setup or abort the board."""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
import pickle

_active = ContextVar("setup_decisions", default=None)


class Decisions:
    def __init__(self):
        self.entries = []
        self.rotation = 0

    @contextmanager
    def active(self, rotation):
        if _active.get() is not None or rotation != self.rotation or rotation not in range(4):
            raise ValueError("unexpected setup rotation")
        self.index = 0
        token = _active.set(self)
        try:
            yield
            if self.index != 16:
                raise ValueError("incomplete setup")
        except BaseException:
            self.rotation = -1
            self.entries.clear()
            raise
        else:
            self.rotation += 1
            if self.rotation == 4:
                self.entries.clear()
        finally:
            _active.reset(token)

    def decide(self, key, legal, compute):
        if _active.get() is not self:
            raise ValueError("inactive setup scope")
        if self.index >= 16:
            raise ValueError("extra setup decision")
        if self.rotation == 0:
            action = compute()
            self.entries.append((key, deepcopy(action)))
        else:
            expected, stored = self.entries[self.index]
            if key != expected:
                raise ValueError("setup divergence")
            action = deepcopy(stored)
        if action not in legal:
            raise ValueError("illegal setup action")
        self.index += 1
        return action


def choose(bot, view, seat, params, compute):
    cache = _active.get()
    if cache is None:
        return compute()
    if seat != view.seat or bot.offline_role not in ("vp", "vpto"):
        raise ValueError("unexpected observer")
    legal = view.legal_actions(seat)
    world = bot._world(view)
    world.setup_index = view.setup_index
    world.pending_setup_vertex = view.pending_setup_vertex
    # Only the acting observer's projection, never the game. No deserialization.
    identity = tuple((n.meta["npz_sha256"], n.dtype_name, n._native_mod.forward_f32)
                     for n in (bot.setup_net, bot.net))
    # Both roles call the same fast_choose_setup. The served policy still runs
    # first for its RNG and flip counters. Never partially replay an ordered
    # setup: later cache misses could otherwise see a different P1 batch.
    key = (seat, params, identity, pickle.dumps((world, legal), protocol=5))
    return cache.decide(key, legal, compute)
