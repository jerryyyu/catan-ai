"""Release 21 with one of u158's two jobs changed: the u158 ablation screen's arms (experiments/u158-ablation-gs.json).

Combo arm D (#636, ``vpto_head_beam.make_r20_head_noprior_seat``) changed both jobs at once on Release 20 and lost
1.19 pp: the c01 search head proposed the beam plans instead of u158, and the first-move nudge was dropped. Each arm
here changes one of them on Release 21 (Release 20 + ``r20_closer_dc`` arm C):

* ``make_r21_no_nudge_seat``: u158 proposes the plans; the capped first-move penalty is zero (``prior='none'``);
* ``make_r21_head_proposes_seat``: the c01 head proposes the plans (``beam='head'``, width, depth and scale as arm D);
  u158 still gives the first-move penalty.

The build is ``vpto_head_beam.make_head_beam_planner`` with Release 21's flags composed in front exactly as
``r20_closer_dc.make_closer_planner`` composes them on the stock fast seat. With both jobs left to u158 it plays
Release 21 move for move (tests/test_r21_u158_ablation.py). u158 is loaded in both arms.

    plugin:scripts.r21_u158_ablation:make_r21_no_nudge_seat:checkpoints/value-c01vm
    plugin:scripts.r21_u158_ablation:make_r21_head_proposes_seat:checkpoints/value-c01vm
"""
from __future__ import annotations

STEM = 'checkpoints/value-c01vm'   # Release 21's value net (openhex_daemon.LADDER_VALUE_SWAP['r21'])
CLOSER_ARM = 'C'                   # Release 21's flags (openhex_daemon.LADDER_CLOSER_ARM['r21'])
# factory -> (who proposes the beam plans, who gives the first-move nudge)
ARMS = {'make_r21_no_nudge_seat': ('u158', 'none'), 'make_r21_head_proposes_seat': ('head', 'u158')}


def make_ablation_planner(arg, rng, dtype=None, *, beam='u158', prior='u158'):
    from scripts import r20_closer_dc as cd
    from scripts.vpto_head_beam import make_head_beam_planner
    from scripts.vpto_trade_rules import rebind_choose
    if arg != STEM:
        raise ValueError(f'the u158 ablation seats serve Release 21 ({STEM}) only, not {arg!r}')
    bot = make_head_beam_planner(arg, rng, dtype, beam=beam, prior=prior)
    bot.__class__ = cd.flags_class(type(bot), CLOSER_ARM)
    rebind_choose(bot)
    bot.net.__class__ = cd.belief_net_class(type(bot.net))
    bot._cd_state()
    return bot


def play(stem: str, seed: int, dtype: str, beam: str, prior: str, on_decision=None):
    """One seeded native self-play game of four seats, every move through ``Game.apply``: (trace sha256, bots)."""
    import hashlib
    import json
    import random

    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    game = Game.new([f'value-swap-{i}' for i in range(4)], seed)
    bots = [make_ablation_planner(stem, random.Random(seed * 17 + i + 1), dtype, beam=beam, prior=prior)
            for i in range(4)]
    digest = hashlib.sha256()
    while game.winner is None and game.turn < 1000:
        seat = game.current
        obs = Observation.for_policy(game, seat, bots[seat])
        action = bots[seat].choose(obs, seat)
        if on_decision is not None:
            on_decision(obs, seat, action)
        digest.update(json.dumps([seat, action], sort_keys=True).encode())
        game.apply(seat, action)
    digest.update(json.dumps([game.winner, game.turn]).encode())
    return digest.hexdigest(), bots


def traces(stem: str, seed: int, games: int, dtype: str, beam: str, prior: str) -> list[str]:
    """``r20_closer_dc.traces`` for this seat itself (``openhex_arena.bind_tiles`` qualification)."""
    return [play(stem, s, dtype, beam, prior)[0] for s in range(seed, seed + games)]


def _seat(factory_name, *, client, color, seed, arg, counting=True):
    import random

    from tools.openhex.decide_counted import R14_POLICY, policy_seat
    beam, prior = ARMS[factory_name]
    make_ablation_planner(arg, random.Random(0), beam=beam, prior=prior)   # fail closed at seat construction

    def factory(derived_seed):
        return make_ablation_planner(arg, random.Random(derived_seed), beam=beam, prior=prior)

    return policy_seat(R14_POLICY, client=client, color=color, seed=seed, counting=counting, factory=factory)


def make_r21_no_nudge_seat(*, client, color, seed, arg, counting: bool = True):
    """Arena plugin factory: Release 21 without the first-move nudge; u158 still proposes."""
    return _seat('make_r21_no_nudge_seat', client=client, color=color, seed=seed, arg=arg, counting=counting)


def make_r21_head_proposes_seat(*, client, color, seed, arg, counting: bool = True):
    """Arena plugin factory: Release 21 with the c01 head proposing the beam plans; u158 still nudges."""
    return _seat('make_r21_head_proposes_seat', client=client, color=color, seed=seed, arg=arg, counting=counting)
