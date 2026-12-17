"""Offline strict counted seats only. No changes to snapshot or ladder clients."""

from tools.openhex.client import LocalClient, SeatDriver
from tools.openhex.decide_counted import CountedBridge, CountedPolicy, local_events


class _StrictLocalBridge(CountedBridge):
    def decide(self, state, me, board, *, game_id, **kw):
        policy = self.policy_for(game_id)
        if not self.strict or type(policy) is not CountedPolicy or not policy.strict:
            raise RuntimeError('requires strict counted history')
        # reconstruct uses this tally only to synthesize snapshot trade events.
        # CountedPolicy replaces the entire snapshot before every inner choose,
        # including discard and knight continuations, or raises on a read error.
        # Keep the openhex_hands marker, offer, public debts and stream intact.
        kw.pop('trade_answers', None)
        return super().decide(state, me, board, game_id=game_id, **kw)


def counted_seat(policy, *, client, color, seed, factory):
    """Like policy_seat(counting=True) for local offline games with a strict stream."""
    if type(client) is not LocalClient:
        raise TypeError('requires LocalClient')
    bridge = _StrictLocalBridge(policy, seed=seed, factory=factory, events_for=local_events(client))
    return SeatDriver(client, bridge, f'counted-{color}-{seed}')
