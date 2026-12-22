"""Release 22's search-recording seat (experiments/value-data-r22-500k.json).

Release 22 is the fast v3 seat on value-c02v with ``r20_closer_dc``'s arm C rules. This seat plays the same moves and keeps
the full u158 prior on every pick (``vpto_perf_record_priors``), so recorded search labels are complete.

``vpto_perf_record_priors.make_record_planner`` is looked up at call time, so the producer's opt-ins
(``onpolicy_rows.view_context_planners``: rotated contexts #580, native rows #641) apply underneath. Two of them replace
methods on the planner instance, which would bypass arm C's own overrides. ``compose`` therefore moves them below the rules:

* native setup and offer ranking become a class layer that ``CloserDCMixin`` calls through ``super()``, so denial and stop8
  still decide which offers are ranked;
* belief-filled opponent rows wrap the rotated ``seat_rows`` instead of being hidden by it.

    plugin:scripts.r22_record:make_r22_record_seat:checkpoints/value-c02v
"""
from contextlib import contextmanager

STEM = 'checkpoints/value-c02v'   # openhex_daemon.LADDER_VALUE_SWAP['r22']
ARM = 'C'                         # openhex_daemon.LADDER_CLOSER_ARM['r22']


def _under_rules(bot):
    """Move the native planner's instance methods into a class below the rules."""
    from scripts.value_placement import SETUP
    setup, offers = bot.choose, vars(bot).pop('ranked_offers')

    class NativeLayer(type(bot)):
        def choose(self, view, seat):
            return setup(view, seat) if view.phase in SETUP else super().choose(view, seat)

        def ranked_offers(self, view, seat):
            return offers(view, seat)

    bot.__class__ = NativeLayer


def _belief(net):
    """``belief_net_class`` for a net with an instance ``seat_rows``: the same filled rows on that call's context."""
    from scripts.r20_closer_dc import belief_net_class, expected_cards, fill_rows
    if 'seat_rows' not in vars(net):
        net.__class__ = belief_net_class(type(net))
        return
    switch = net.seat_rows

    @contextmanager
    def seat_rows(seat):
        with switch(seat):
            if seat != net.view.seat:
                ctx = getattr(net.rows, 'reference', net.rows).ctx
                expected, p_vp = expected_cards(net.view, seat)
                net.rows = lambda rows: fill_rows(rows, ctx, expected, p_vp)   # ``switch`` restores net.rows
                net.belief_rows += 1
            yield net

    net.belief_rows = 0
    net.seat_rows = seat_rows


def compose(bot):
    from scripts.r20_closer_dc import flags_class
    from scripts.vpto_trade_rules import rebind_choose
    if 'ranked_offers' in vars(bot):
        _under_rules(bot)
    bot.__class__ = flags_class(type(bot), ARM)
    rebind_choose(bot)
    _belief(bot.net)
    bot._cd_state()
    return bot


def make_record_planner(arg, rng, dtype=None):
    from scripts import vpto_perf_record_priors as rp
    if arg != STEM:
        raise ValueError(f'the Release 22 record seat serves {STEM} only, not {arg!r}')
    return compose(rp.make_record_planner(arg, rng, dtype))


def traces(stem, seed, games, dtype):
    """Per-game action-trace digests of four record planners, as ``r20_closer_dc.traces`` hashes them."""
    import hashlib
    import json
    import random

    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    out = []
    for s in range(seed, seed + games):
        game = Game.new([f'value-swap-{i}' for i in range(4)], s)
        bots = [make_record_planner(stem, random.Random(s * 17 + i + 1), dtype) for i in range(4)]
        digest = hashlib.sha256()
        while game.winner is None and game.turn < 1000:
            seat = game.current
            action = bots[seat].choose(Observation.for_policy(game, seat, bots[seat]), seat)
            digest.update(json.dumps([seat, action], sort_keys=True).encode())
            game.apply(seat, action)
        digest.update(json.dumps([game.winner, game.turn]).encode())
        out.append(digest.hexdigest())
    return out


def make_r22_record_seat(*, client, color, seed, arg, counting: bool = True):
    """Arena plugin factory: the screened Release 22 seat's bridge and derived seeds, with the record planner."""
    import random

    from tools.openhex.decide_counted import R14_POLICY, policy_seat
    make_record_planner(arg, random.Random(0))   # fail closed at seat construction
    return policy_seat(R14_POLICY, client=client, color=color, seed=seed, counting=counting,
                       factory=lambda derived: make_record_planner(arg, random.Random(derived)))
