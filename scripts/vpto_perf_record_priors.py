"""Offline v3 planner for full search labels. Install the recorder after construction.

The fast seat skips prior scoring for decisive picks. The action is unchanged
but the recorder then samples a fill or emits no prior, losing paired examples.
Leave the fast seat and all declared producers unchanged.
"""
from scripts.vpto_perf_v3 import make_fast_planner

# Producer opt-ins (onpolicy_rows ``perf`` block), set per worker before a game. Off: the stock record planner.
# view_context: #580's rotation of the bound v3 context across seat switches (scripts/vpto_perf_view_context.install,
# verify=False once a byte-identical producer smoke qualified it).
OPTIONS = {'view_context': False}


class _FullPrior:
    def _argmax(self, scored):
        # Inside LazyPicker._pick only. Reuse root tokens and the same prior
        # for the road-biased pass. LazyPicker clears both in its finally.
        if self.context is not None and self.prior is None:
            moves = self.context.actions
            self.prior = moves, self.scores(self.context, moves, True)
        return super()._argmax(scored)

    def admission_identity(self):
        return {**super().admission_identity(), 'offline_record_prior': 'full-v1'}


def make_record_planner(arg, rng, dtype=None):
    """Retain the fast factory's bound float32 and native kernel checks. ``dtype`` as ``make_fast_planner`` (None: a
    seat under the declared float32 arena dtype; explicit: the float64 / float32 qualification traces)."""
    bot = make_fast_planner(arg, rng) if dtype is None else make_fast_planner(arg, rng, dtype)
    bot.__class__ = type('OfflineRecordV3', (_FullPrior, type(bot)), {})
    if OPTIONS['view_context']:
        from scripts.vpto_perf_view_context import install
        install(bot.net, verify=False)
    return bot


def traces(stem: str, seed: int, games: int, dtype: str) -> list[str]:
    """``vpto_perf_v3.traces`` for the record seat itself (``openhex_arena.bind_tiles`` qualification)."""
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


def make_r16_vp_to_v3_record_seat(*, client, color, seed, arg, counting: bool = True):
    """Arena plugin factory: ``vpto_perf_v3.make_r16_vp_to_v3_fast_seat`` with the record planner; same counted
    bridge, seat seed and derived seeds. For search recording (experiments/value-data-r19-500k.json): the moves are the
    fast seat's and every pick carries the full u158 prior, so recorded search labels equal the stock seat's."""
    import random

    from tools.openhex.decide_counted import R14_POLICY, policy_seat

    make_record_planner(arg, random.Random(0))   # fail closed at seat construction

    def factory(derived_seed):
        return make_record_planner(arg, random.Random(derived_seed))

    return policy_seat(R14_POLICY, client=client, color=color, seed=seed, counting=counting, factory=factory)
