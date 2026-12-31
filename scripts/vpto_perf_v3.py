"""Decision-identical fast R16-VP+TO seat on the encoder-v3 value net (t16v3). Opt-in; nothing served changes.

``make_fast_planner`` is Release 19's planner with the #487 / #489 speedups carried to
encoder v3:

* TO offer rows without cloning games (``offer_batches``). The v3 extension (``encoding_v3.extend``) reads only the
  board blocks (vertex 152:908, edge 908:1196), each player's knights (+7) and development count (+8) and our own
  development cards (1304:1309). A trade moves resource cards only, so it changes exactly the v2 columns #487 patches
  (each trading seat's resource count and per-resource hand, player offsets +9:+15, and the bank estimates
  1319:1324) and no v3 column: every v3 extension column of a child row equals its seat's template row. Each seat's
  template is ``extend`` of its base row under that seat's context, the candidate rows are copies with the hand and
  bank columns recomputed with the encoder's own expressions (``csum`` order kept). ``tests/test_vpto_perf_v3.py``
  checks the patched rows byte for byte against clone + ``encode_world`` + ``extend`` in float64 and float32;
* batching as the stock v3 path (``value_heuristics_r16.probs``): one batch per seat in first-appearance order (us,
  then recipients ascending), each seat's base row first, so the native kernel sees the same chunks;
* the v3 kernel's ``forward_global_f32`` (last layer on the global token only; byte-identical outputs,
  ``tests/test_tiles_accel_v3.py``) in place of ``forward_f32`` for this seat's value net.

Every offer row reads only the seat's card-counted world (public board, our exact hand, public-history estimates of
opponents' hands, placeholder development cards) and the decision's public v3 context.
"""
from __future__ import annotations

import math
import types
from typing import TYPE_CHECKING

from catan_ai import encoding as enc
from catan_ai.numeric import csum
from scripts.compose import compose
from scripts.value_heuristics_r16 import candidates, qualifying_offers
from scripts.value_swap_seat import PINS_V3, RELEASE_18, Dtype, make_planner

if TYPE_CHECKING:
    import random

    from catan_ai.bots import Policy

RESOURCES = (enc._R_BRICK, enc._R_LUMBER, enc._R_WOOL, enc._R_GRAIN, enc._R_ORE)
BANK = enc._G0_OWN_CARDS + 15      # bank estimates, one per resource (encoder v2)
HAND = 9                           # resource count, then per-resource hand, inside a 27-wide player block


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def _patch(rows, hands, perspective, seats):
    """Write ``seats``' hand features and the bank estimates of ``hands`` into ``rows`` (encoder-v2 expressions)."""
    for s in seats:
        hand = hands[s]
        offset = enc._OFF_PLAYERS + 27 * ((s - perspective) % 4) + HAND
        rows[offset:offset + 6] = [csum(hand.values()) / 19, *(hand[r] / 19 for r in RESOURCES)]
    for j, res in enumerate(RESOURCES):
        total = csum(tuple(hand[res] for hand in hands))
        rows[BANK + j] = (19 - total) / 19 if total < 19 else 0.


def offer_batches(world, actor, cands, extend_for):
    """[(seat, [n, 1797] float64 v3 rows)] in ``probs`` batch order: ``actor`` (base row, then one row per candidate),
    then each recipient ascending (base row, then its candidates' rows). ``extend_for(seat, v2 rows)`` is the v3
    mapping under that seat's context (``V3ServingNet.seat_rows``)."""
    import numpy as np

    recs = sorted({rec for _, _, rec in cands})
    if len(world.players) != 4 or actor in recs:
        raise ValueError('expected four seats and distinct trade partners')
    seats = [actor, *recs]
    members = {s: [i for i, c in enumerate(cands) if s == actor or c[2] == s] for s in seats}
    out = []
    base_hands = [p.resources for p in world.players]
    for s in seats:
        template = extend_for(s, [enc.encode_world(world, s)])
        if template.shape != (1, enc.size() + 473) or template.dtype != np.float64:
            raise ValueError('unexpected v3 template')
        rows = np.repeat(template, 1 + len(members[s]), axis=0)
        for k, i in enumerate(members[s], start=1):
            give, get, rec = cands[i]
            hands = list(base_hands)
            hands[actor] = hands[actor].copy()
            hands[rec] = hands[rec].copy()
            for res, count in give.items():
                hands[actor][res] -= count
                hands[rec][res] += count
            hands[actor][get] += 1
            hands[rec][get] -= 1
            _patch(rows[k], hands, s, (actor, rec))
        out.append((s, rows))
    return out


def offer_gains(planner, view, seat, excluded=frozenset()):
    """[(give, get, recipient, our gain, recipient gain)] on an encoder-v3 net, without cloning games; recipients in
    ``excluded`` are never asked."""
    net = planner.net
    world = planner._world(view)
    cands = [c for c in candidates(planner, world, seat) if c[2] not in excluded]
    if not cands:
        return []

    def extend_for(s, rows):
        with net.seat_rows(s):
            return net.rows(rows)

    probs = {s: [_sigmoid(float(x)) for x in net.inner.logits(rows)]
             for s, rows in offer_batches(world, seat, cands, extend_for)}
    before = {s: p[0] for s, p in probs.items()}
    after = {s: iter(p[1:]) for s, p in probs.items()}
    return [(give, get, rec, next(after[seat]) - before[seat], next(after[rec]) - before[rec])
            for give, get, rec in cands]


class OfferMixinV3:
    def rank_offers(self, view, seat):
        return qualifying_offers(offer_gains(self, view, seat))

    def admission_identity(self):
        return {**super().admission_identity(), 'offline_vpto': 'lazy-offer-v3-global-v1'}


def global_forward(inner):
    """Route ``inner``'s native float32 forward through ``forward_global_f32`` (same 128-row chunks, same bytes)."""
    mod = inner._native_mod
    if inner.dtype_name != 'float32' or inner._native_engine is None or not hasattr(mod, 'forward_global_f32'):
        raise ValueError('the fast v3 seat needs the float32 native v3 kernel with forward_global_f32')

    def _native_forward(self, rows, standardize):
        arr = self.np.ascontiguousarray(rows, dtype=self.dtype)
        out = self.np.empty(len(arr), dtype=self.dtype)
        for start in range(0, len(arr), 128):
            chunk = slice(start, start + 128)
            mod.forward_global_f32(self._native_engine, arr[chunk], out[chunk], standardize)
        return out

    inner._native_forward = types.MethodType(_native_forward, inner)
    return inner


class FullPriorMixin:
    """The policy prior on every pick, so recorded search labels hold it; the moves are the same either way."""

    def _needs_prior(self, scored):
        return True

    def admission_identity(self):
        return {**super().admission_identity(), 'offline_record_prior': 'full-v1'}


def make_fast_planner(arg: str, rng: random.Random, dtype: Dtype | None = None) -> Policy:
    """Release 19's planner on the encoder-v3 stem ``arg``, recomposed for speed with identical decisions.

    ``dtype`` None (an arena seat) needs the declared float32 arena dtype and is attested on the native kernels. An
    explicit dtype builds at that precision without attesting; float32 still needs the native v3 kernel."""
    from catan_ai.arena_tiles import attest, bound_dtype

    if arg not in PINS_V3:
        raise ValueError(f'the fast v3 seat serves an encoder-v3 export only, not {arg!r}')
    if dtype is None and bound_dtype() != 'float32':
        raise ValueError('the fast v3 seat requires a declared float32 arena dtype')
    bot = compose(make_planner(arg, rng, dtype, RELEASE_18), OfferMixinV3)
    if (dtype or bound_dtype()) == 'float32':
        global_forward(bot.net.inner)
    return bot if dtype else attest(bot)


def make_record_planner(arg: str, rng: random.Random, dtype: Dtype | None = None) -> Policy:
    return compose(make_fast_planner(arg, rng, dtype), FullPriorMixin)
