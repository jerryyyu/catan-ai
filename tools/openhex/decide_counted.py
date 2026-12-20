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

Release 14 candidate seat (opt-in; experiments/r14-heldout.json)::

    plugin:tools.openhex.decide_counted:make_r14_seat:checkpoints/u158

Release 13's checkpoints and pins with the D1+D2 development-card switches (``planner_hybrid_158k_d12``,
``catan_ai.devcard_planner``) behind the same strict ``CountedBridge``. ``policy_seat`` is the one constructor
both factories use: ``make_seat`` is ``policy_seat`` on the stem's policy, ``make_r14_seat`` on ``R14_POLICY``;
``counting=False`` gives the arena's ``ours:<policy>`` bridge (pinned ``decide.Bridge``) for the same policy, the
equivalence tests' control.
"""
from __future__ import annotations

from .counting import CountingError, counted_view, public_debts, reader
from .decide import POLICY, Bridge

IDENTITY = 'openhex-card-counting-v2'   # v2: public discard debts of every seat
# Opt-in: every seat's discarded cards as public ``resource_deltas`` (the OpenHex rule; native
# ``Game.public_discards``). Default off: served seats keep the v2 view they were recorded with.
PUBLIC_DISCARDS_IDENTITY = 'openhex-card-counting-v3-public-discards'
# Expected failures of a stream read or count: ``LadderClient._ok`` raises RuntimeError on HTTP errors and the
# transport raises OSError. Non-strict seats fall back to the pinned snapshot on these; strict seats raise.
READ_FAILURES = (CountingError, KeyError, ValueError, RuntimeError, OSError)
STEM_POLICIES = {'checkpoints/value_tiles_va_t9': POLICY, 'checkpoints/u158': 'planner_hybrid_158k'}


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


def policy_seat(policy: str, *, client, color, seed, counting: bool = True, factory=None,
                public_discards: bool = False):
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


def make_seat(*, client, color, seed, arg=None):
    """Arena plugin factory: a ``SeatDriver`` over a strict ``CountedBridge`` on this seat's client."""
    return policy_seat(STEM_POLICIES.get(arg, arg or POLICY), client=client, color=color, seed=seed)


# Release 14 candidate: Release 13 (same u158 export, meta, picker and hash-pinned dependencies, re-verified by
# hybrid_serving.resolve inside devcard_planner.make) with the D1+D2 dev-card switches, behind the counted bridge.
R14_POLICY = 'planner_hybrid_158k_d12'
R14_STEM = 'checkpoints/u158'


def make_r14_seat(*, client, color, seed, arg=None):
    """Arena plugin factory for the Release 14 candidate; the argument must be the declared Release 13 stem."""
    if arg != R14_STEM:
        raise ValueError(f'make_r14_seat takes the Release 13 stem {R14_STEM!r}, not {arg!r}')
    return policy_seat(R14_POLICY, client=client, color=color, seed=seed)


def seat_policy(factory: str, arg: str | None) -> str | None:
    """The policy name a ``plugin:tools.openhex.decide_counted:<factory>:<arg>`` seat runs (None if unknown)."""
    if factory == 'make_seat':
        return STEM_POLICIES.get(arg, arg or POLICY)
    if factory == 'make_r14_seat':
        return R14_POLICY if arg == R14_STEM else None
    return None


__all__ = ['CountedBridge', 'CountedPolicy', 'IDENTITY', 'PUBLIC_DISCARDS_IDENTITY', 'R14_POLICY', 'R14_STEM', 'STEM_POLICIES', 'is_snapshot',
           'ladder_events', 'local_events', 'make_r14_seat', 'make_seat', 'policy_seat', 'seat_policy']
