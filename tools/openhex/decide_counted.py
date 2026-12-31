"""Opt-in card-counting identity for the OpenHex bridge, wrapping the pinned ``decide.Bridge`` unchanged.

``CountedBridge`` is a ``decide.Bridge`` whose per-game policy is wrapped in ``CountedPolicy``: whenever the
policy is asked on a reconstructed OpenHex observation (its history is the single ``openhex_hands``
snapshot), the snapshot is replaced by ``counting.counted_view``, the native-style per-viewer history built
from our seat's filtered event stream. Any other observation (e.g. the daemon's warm-up on a native game)
passes through unchanged. At a discard decision the view also gets every seat's public discard debt
(``counting.public_debts`` of the decided state; v2). Each reply carries ``card_counting`` (events used, or
the fallback reason).

``strict`` (default): a history that disagrees with the view, or a failed stream read, raises, so the driver
counts a bridge error. With ``strict=False`` (the ladder) the policy falls back to the pinned snapshot for that
step and the reply records the exception class. A fallback on any step of a multi-step reply (a discard asks
once per card) stands for the whole reply.

``policy_seat`` is the arena's constructor for every counted seat of ours (``scripts/seats.py`` parses the specs);
``counting=False`` gives the arena's ``ours:<policy>`` bridge for the same policy.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .counting import CountingError, counted_view, public_debts, reader
from .decide import POLICY, Bridge

if TYPE_CHECKING:
    from .client import SeatDriver

IDENTITY = 'openhex-card-counting-v2'   # v2: public discard debts of every seat
# Opt-in: every seat's discarded cards as public ``resource_deltas`` (the OpenHex rule; native
# ``Game.public_discards``). Default off: served seats keep the v2 view they were recorded with.
PUBLIC_DISCARDS_IDENTITY = 'openhex-card-counting-v3-public-discards'
# Expected failures of a stream read or count: ``LadderClient._ok`` raises RuntimeError on HTTP errors and the
# transport raises OSError. Non-strict seats fall back to the pinned snapshot on these; strict seats raise.
READ_FAILURES = (CountingError, KeyError, ValueError, RuntimeError, OSError)


def is_snapshot(view) -> bool:
    events = view.events
    return bool(events) and (events[-1].get('action') or {}).get('type') == 'openhex_hands'


class CountedPolicy:
    """``inner`` with the OpenHex hand snapshot replaced by the counted history from ``read()``."""

    def __init__(self, inner, read, *, strict: bool = True, identity: str = IDENTITY):
        self.inner, self.read, self.strict, self.identity = inner, read, strict, identity
        self.last: dict | None = None
        self.debts: dict[int, int] | None = None   # public discard debts of the state being decided

    def choose(self, view, seat):
        if not is_snapshot(view):
            return self.inner.choose(view, seat)
        try:
            view = counted_view(view, self.read(), self.debts)
        except READ_FAILURES as exc:
            if self.strict:
                raise
            # Sanitized: the exception class only, never its text (it can carry server payloads).
            self.last = {'identity': self.identity, 'fallback': type(exc).__name__}
        else:
            # A discard asks once per card: a fallback earlier in the same reply stands (reset per decide).
            if self.last is None or 'fallback' not in self.last:
                self.last = {'identity': self.identity, 'events': len(view.events)}
        return self.inner.choose(view, seat)

    def __getattr__(self, name):
        return getattr(self.inner, name)


class CountedBridge(Bridge):
    """``Bridge`` with ``CountedPolicy`` per game. ``events_for(game_id)`` -> (fetch, order, board, me)."""

    def __init__(self, policy: str = POLICY, seed: int = 0, factory=None, *, events_for, strict: bool = True,
                 public_discards: bool = False):
        super().__init__(policy, seed, factory)
        self.events_for, self.strict, self.public_discards = events_for, strict, public_discards
        self.diagnostics: list[dict] = []
        self.reply_fallbacks = 0
        self.counting_fallbacks = 0

    def policy_for(self, game_id: str):
        policy = super().policy_for(game_id)
        if isinstance(policy, CountedPolicy):
            return policy
        state = {}

        def read():
            if 'read' not in state:
                state['read'] = reader(*self.events_for(game_id), public_discards=self.public_discards)
            return state['read']()

        identity = PUBLIC_DISCARDS_IDENTITY if self.public_discards else IDENTITY
        self.policies[game_id] = wrapped = CountedPolicy(policy, read, strict=self.strict, identity=identity)
        return wrapped

    def decide(self, state, me, board, *, game_id, **kw):
        policy = self.policy_for(game_id)
        policy.last = None
        policy.debts = public_debts(state, me)
        reply = super().decide(state, me, board, game_id=game_id, **kw)
        if policy.last is not None:
            reply['card_counting'] = policy.last
            if 'fallback' in policy.last:
                self.counting_fallbacks += 1
        if reply.get('fallback'):
            self.reply_fallbacks += 1
        if policy.last is not None:
            self.diagnostics.append({'decision': reply.get('decision'), 'card_counting': policy.last})
        return reply


def local_events(client):
    """``events_for`` for a ``LocalClient`` (the arena table). Enables the stream; call before any action."""
    client.enable_events()

    def events_for(game_id):
        state = client.get_state(game_id)
        return client.get_events, state['state']['turnOrder'], client.get_board(game_id)['board'], state['your_color']

    return events_for


def ladder_events(client):
    """``events_for`` for a ``LadderClient``: the server's seat-filtered ``GET /api/games/{id}/events``."""
    def events_for(game_id):
        def fetch(after):
            return client._ok('GET', f'/api/games/{game_id}/events', params={'after': after})['events']
        state = client.get_state(game_id)
        return fetch, state['state']['turnOrder'], client.get_board(game_id)['board'], state['your_color']

    return events_for


def policy_seat(policy: str, *, client: Any, color: str, seed: int, counting: bool = True, factory: Any = None,
                public_discards: bool = False) -> SeatDriver:
    """A ``SeatDriver`` for ``policy`` on this seat's client: a strict ``CountedBridge`` (``counting``) or the
    arena's ``ours`` bridge over the pinned ``decide.Bridge`` (``counting=False``). ``factory`` (derived seed ->
    policy) replaces ``bots.make_policy(policy, seed)`` per game, as ``decide.Bridge`` takes it (None: unchanged).
    ``public_discards`` (counted bridge only) reads every seat's discarded cards, as OpenHex publishes them."""
    from .client import SeatDriver
    if counting:
        bridge = CountedBridge(policy, seed=seed, factory=factory, events_for=local_events(client),
                               public_discards=public_discards)
    else:
        if public_discards:
            raise ValueError('public_discards needs the counted bridge')
        from .arena import _recording_bridge   # the bridge an ``ours:<policy>`` arena seat uses
        bridge = _recording_bridge()(policy, seed=seed, factory=factory)
    return SeatDriver(client, bridge, f'counted-{color}-{seed}')
