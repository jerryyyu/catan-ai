"""Decision-identical fast R16-VP+TO seat on the encoder-v3 value net (t16v3). Opt-in; nothing served changes.

``make_r16_vp_to_v3_fast_seat`` is ``value_swap_seat.make_r16_vp_to_v3_seat`` with the #487 / #489 speedups carried to
encoder v3:

* the lazy picker (``vpto_perf_picker.LazyPicker``): it only touches the joint prior (u158), never the value net, so
  use LazyPicker directly here. The v2 accelerated_class also installs the wrong offer scorer for v3.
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

from functools import lru_cache
import math

from catan_ai import encoding as enc
from catan_ai.numeric import csum

RESOURCES = (enc._R_BRICK, enc._R_LUMBER, enc._R_WOOL, enc._R_GRAIN, enc._R_ORE)
BANK = enc._G0_OWN_CARDS + 15      # bank estimates, one per resource (encoder v2)
HAND = 9                           # resource count, then per-resource hand, inside a 27-wide player block


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def candidates(planner, world, seat):
    """(give, get, recipient) in ``value_heuristics_r16.to_ranked`` order."""
    from catan_ai.engine import RESOURCES as ORDER
    return [(give, get, rec)
            for give in planner._gives(world.players[seat].resources)
            for get in ORDER if get not in give
            for rec, player in enumerate(world.players)
            if rec != seat and player.resources[get] >= 1]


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


def ranked(planner, view, seat):
    """``value_heuristics_r16.to_ranked`` on an encoder-v3 net, without cloning games (same result, same batches)."""
    from scripts.value_heuristics_r16 import TO_MARGIN

    net = planner.net
    world = planner._world(view)
    cands = candidates(planner, world, seat)
    if not cands:
        return []

    def extend_for(s, rows):
        with net.seat_rows(s):
            return net.rows(rows)

    probs = {}
    for s, rows in offer_batches(world, seat, cands, extend_for):
        probs[s] = [_sigmoid(float(x)) for x in net.inner.logits(rows)]
    base_us = probs[seat][0]
    best, order = {}, []
    k = dict.fromkeys(probs, 0)
    for give, get, rec in cands:
        k[seat] += 1
        k[rec] += 1
        ours = probs[seat][k[seat]] - base_us
        theirs = probs[rec][k[rec]] - probs[rec][0]
        key = (tuple(sorted((r.value, n) for r, n in give.items())), get.value)
        if key not in best:
            order.append(key)
            best[key] = None
        if ours > TO_MARGIN and theirs <= ours and (best[key] is None or ours > best[key][0]):
            best[key] = (ours, {'type': 'offer_trade', 'recipient': rec,
                                'give': {r.value: n for r, n in give.items()}, 'receive': {get.value: 1}})
    out = [best[key] for key in order if best[key] is not None]
    out.sort(key=lambda t: -t[0])
    return out


class OfferMixinV3:
    offer_identity = 'lazy-offer-v3-global-v1'

    def ranked_offers(self, view, seat):
        import time

        if self.VH != 'to':
            return super().ranked_offers(view, seat)
        stats = self._vh_state()
        started = time.perf_counter()
        offers = ranked(self, view, seat)
        stats['offer_calls'] += 1
        stats['ms'].append(1000 * (time.perf_counter() - started))
        return offers

    def admission_identity(self):
        return {**super().admission_identity(), 'offline_vpto': self.offer_identity}


def global_forward(inner):
    """Route ``inner``'s native float32 forward through ``forward_global_f32`` (same 128-row chunks, same bytes)."""
    import types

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


@lru_cache(maxsize=8)
def fast_class(base, *, record_eager=False):
    from scripts.vpto_perf_picker import LazyPicker
    from scripts.joint_rank import ServingPlanner
    if not issubclass(base, ServingPlanner):
        raise TypeError('unexpected planner')
    if record_eager:
        if issubclass(base, LazyPicker):
            raise TypeError('recording needs the original eager planner')
        return type('RecordedVPTOv3', (OfferMixinV3, base), {'offer_identity': 'eager-offer-v3-global-v1'})
    return type('OfflineVPTOv3', (OfferMixinV3, base, LazyPicker), {})


def make_fast_planner(arg, rng, dtype=None, *, global_kernel=True, record_eager=False, horizon=False):
    """The stock v3 VP+TO planner (``make_planner`` on ``make_r16_vp_to_v3_seat``'s base), recomposed in place.

    Set record_eager only for an eager recording control. Lazy scoring can preserve decisions while
    omitting priors and changing final score labels. Keep the original Torch scorer for exact records.

    ``dtype`` None (a seat) needs the declared float32 arena dtype: built and attested by ``make_planner``, then the
    value net is bound to ``forward_global_f32`` and attested again. An explicit ``dtype`` (the float64 / float32
    qualification traces, ``traces``) builds at that dtype without attesting; float32 binds the global kernel and
    fails closed without the native v3 kernel, float64 runs NumPy (patched offers and lazy picker only).

    ``horizon`` True composes ``horizon_h2.H2Mixin`` in front of the fast planner (``make_r19_h2_fast_seat``): the lazy
    picker and the global kernel serve it unchanged; its two-turn offers replace the patched one-step offer rows (with
    ``horizon_h2.ENABLED`` False the mixin defers to them, so the seat is the fast seat move for move)."""
    from catan_ai.arena_tiles import attest, bound_dtype
    from scripts.value_swap_seat import FACTORY_BASES, PINS_V3, make_planner

    if arg not in PINS_V3:
        raise ValueError(f'the fast v3 seat serves an encoder-v3 export only, not {arg!r}')
    if dtype is None and global_kernel and bound_dtype() != 'float32':
        raise ValueError('the fast v3 seat requires a declared float32 arena dtype')
    bot = make_planner(arg, rng, dtype, base=FACTORY_BASES['make_r16_vp_to_v3_seat'])
    if bot.VH != 'to' or bot.read_history is not None or not hasattr(bot.net, 'seat_rows'):
        raise ValueError('expected the counted VP+TO factory on a v3 net with observation history')
    if record_eager and (not global_kernel or (dtype or bound_dtype()) != 'float32'):
        raise ValueError('eager recording requires the float32 global kernel')
    if record_eager and horizon:
        raise ValueError('the eager recording control is the plain fast seat, not the horizon seat')
    bot.__class__ = fast_class(type(bot), record_eager=record_eager)
    if horizon:
        from scripts.horizon_h2 import attach as attach_h2
        attach_h2(bot)
    if global_kernel and (dtype or bound_dtype()) == 'float32':
        global_forward(bot.net.inner)
        if dtype is None:
            attest(bot)
    return bot


def traces(stem: str, seed: int, games: int, dtype: str, horizon: bool = False) -> list[str]:
    """``value_swap_seat.traces`` for the fast seat itself: per-game action-trace sha256 of seeded self-play of four
    fast planners built at ``dtype`` (``openhex_arena.bind_tiles`` qualification; never the stock seat's traces)."""
    import hashlib
    import json
    import random

    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    out = []
    for s in range(seed, seed + games):
        game = Game.new([f'value-swap-{i}' for i in range(4)], s)
        bots = [make_fast_planner(stem, random.Random(s * 17 + i + 1), dtype, horizon=horizon) for i in range(4)]
        digest = hashlib.sha256()
        while game.winner is None and game.turn < 1000:
            seat = game.current
            action = bots[seat].choose(Observation.for_policy(game, seat, bots[seat]), seat)
            digest.update(json.dumps([seat, action], sort_keys=True).encode())
            game.apply(seat, action)
        digest.update(json.dumps([game.winner, game.turn]).encode())
        out.append(digest.hexdigest())
    return out


def make_r16_vp_to_v3_fast_seat(*, client, color, seed, arg, counting: bool = True):
    """Arena plugin factory: ``make_r16_vp_to_v3_seat`` with the fast planner; same counted bridge, seat seed and
    derived seeds (``decide_counted.policy_seat`` on the Release 14 policy)."""
    import random

    from tools.openhex.decide_counted import R14_POLICY, policy_seat

    make_fast_planner(arg, random.Random(0))   # fail closed at seat construction

    def factory(derived_seed):
        return make_fast_planner(arg, random.Random(derived_seed))

    return policy_seat(R14_POLICY, client=client, color=color, seed=seed, counting=counting, factory=factory)


def make_r19_h2_fast_seat(*, client, color, seed, arg, counting: bool = True):
    """Arena plugin factory: the fast seat with the two-turn horizon (scripts/horizon_h2.py, experiments/r19-h2-gs-dev.json);
    same counted bridge, seat seed and derived seeds as ``make_r16_vp_to_v3_fast_seat``."""
    import random

    from tools.openhex.decide_counted import R14_POLICY, policy_seat

    make_fast_planner(arg, random.Random(0), horizon=True)   # fail closed at seat construction

    def factory(derived_seed):
        return make_fast_planner(arg, random.Random(derived_seed), horizon=True)

    return policy_seat(R14_POLICY, client=client, color=color, seed=seed, counting=counting, factory=factory)


# Fast v3 factories the arena admits (scripts/openhex_arena._swap_seat): name -> horizon flag.
FAST_FACTORIES = {'make_r16_vp_to_v3_fast_seat': False, 'make_r19_h2_fast_seat': True}
