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

Arena seat (no arena change; ``plugin`` seats are admitted by a declared artifact stem)::

    plugin:tools.openhex.decide_counted:make_seat:checkpoints/value_tiles_va_t9   (T9)
    plugin:tools.openhex.decide_counted:make_seat:checkpoints/u158                (Release 13)

The argument is the artifact stem the policy loads (``STEM_POLICIES`` maps it to the policy name); a bare
policy name is accepted for local runs, which arena admission refuses. ``checkpoints/u158`` runs
``planner_hybrid_158k``, whose loader (``hybrid_serving.resolve``) re-verifies the same npz/meta pins.
"""
from __future__ import annotations

from .counting import CountingError, counted_view, public_debts, reader
from .decide import POLICY, Bridge

IDENTITY = 'openhex-card-counting-v2'   # v2: public discard debts of every seat
# Expected failures of a stream read or count: ``LadderClient._ok`` raises RuntimeError on HTTP errors and the
# transport raises OSError. Non-strict seats fall back to the pinned snapshot on these; strict seats raise.
READ_FAILURES = (CountingError, KeyError, ValueError, RuntimeError, OSError)
STEM_POLICIES = {'checkpoints/value_tiles_va_t9': POLICY, 'checkpoints/u158': 'planner_hybrid_158k'}


def is_snapshot(view) -> bool:
    events = view.events
    return bool(events) and (events[-1].get('action') or {}).get('type') == 'openhex_hands'


class CountedPolicy:
    """``inner`` with the OpenHex hand snapshot replaced by the counted history from ``read()``."""

    def __init__(self, inner, read, *, strict: bool = True):
        self.inner, self.read, self.strict = inner, read, strict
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
            self.last = {'identity': IDENTITY, 'fallback': type(exc).__name__}
        else:
            # A discard asks once per card: a fallback earlier in the same reply stands (reset per decide).
            if self.last is None or 'fallback' not in self.last:
                self.last = {'identity': IDENTITY, 'events': len(view.events)}
        return self.inner.choose(view, seat)

    def __getattr__(self, name):
        return getattr(self.inner, name)


class CountedBridge(Bridge):
    """``Bridge`` with ``CountedPolicy`` per game. ``events_for(game_id)`` -> (fetch, order, board, me)."""

    def __init__(self, policy: str = POLICY, seed: int = 0, factory=None, *, events_for, strict: bool = True):
        super().__init__(policy, seed, factory)
        self.events_for, self.strict = events_for, strict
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
                state['read'] = reader(*self.events_for(game_id))
            return state['read']()

        self.policies[game_id] = wrapped = CountedPolicy(policy, read, strict=self.strict)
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


def make_seat(*, client, color, seed, arg=None):
    """Arena plugin factory: a ``SeatDriver`` over a strict ``CountedBridge`` on this seat's client."""
    from .client import SeatDriver
    policy = STEM_POLICIES.get(arg, arg or POLICY)
    bridge = CountedBridge(policy, seed=seed, events_for=local_events(client))
    return SeatDriver(client, bridge, f'counted-{color}-{seed}')


__all__ = ['CountedBridge', 'CountedPolicy', 'IDENTITY', 'STEM_POLICIES', 'is_snapshot', 'ladder_events',
           'local_events', 'make_seat']
