"""One reused DEV fixture for paired raw-critic plan outcomes, never a strength screen."""
from copy import deepcopy
from dataclasses import replace
import math

from catan_ai.engine import Game
from catan_ai.local_checkpoint import select_parameter_checkpoint
from catan_ai.observation import Observation
from scripts.joint_native_critic import NativeCritic, critic, first, polished

ARMS = ('t12s', 'native', 'zero')


def disagreement(arms):
    """First maximum is the planner tie rule. No hidden state in the returned record."""
    if set(arms) != set(ARMS):
        raise ValueError('missing critic')
    plans = [seq for seq, _, _ in arms['t12s']]
    picks = {}
    for name, rows in arms.items():
        if [seq for seq, _, _ in rows] != plans:
            raise ValueError('different candidate menus')
        if any(math.isnan(value) or value == -math.inf for _, value, _ in rows):
            raise ValueError('bad critic score')
        if rows:
            picks[name] = max(range(len(rows)), key=lambda i: rows[i][1])
    if not picks or all(first(plans[i]) == first(plans[picks['t12s']]) for i in picks.values()):
        return None
    return {name: plans[i] for name, i in picks.items()}


def complete_disagreement(arms, seat):
    """Rank only plans ready for a forced handoff, without looking at the real game."""
    def eligible(world):
        # Engine actions phase always offers end_turn. Other phases may require
        # e.g. free roads even after the final action in a scored sequence.
        return world.winner == seat or (
            world.winner is None and world.current == seat and world.phase == 'actions'
        )

    filtered = {name: [] for name in ARMS}
    if set(arms) != set(ARMS):
        raise ValueError('missing critic')
    for group in zip(*(arms[name] for name in ARMS), strict=True):
        plan = group[0][0]
        if any(seq != plan for seq, _, _ in group):
            raise ValueError('different candidate menus')
        if any(math.isnan(v) or v == -math.inf for _, v, _ in group):
            raise ValueError('bad critic score')
        if len({eligible(world) for _, _, world in group}) != 1:
            raise ValueError('different handoff eligibility')
        if eligible(group[0][2]):
            for name, row in zip(ARMS, group, strict=True):
                filtered[name].append(row)
    if not any(not row[0] for row in filtered['t12s']):
        raise ValueError('missing immediate handoff')
    return disagreement(filtered)


class Probe(NativeCritic):
    observing = False
    fork = None

    def _score_sequences(self, view, seat, seqs, base_world=None):
        rows = super()._score_sequences(view, seat, seqs, base_world)
        if self.observing and self.fork is None and self.prior is not None and base_world is not None:
            arms = {'t12s': rows}
            for name, obs in (('native', view), ('zero', replace(view, setup_index=0))):
                arms[name] = polished.score(critic(), obs, seqs, base_world, view.events)
            self.fork = complete_disagreement(arms, seat)
        return rows


def fork_bots(bots):
    # Only share immutable evaluation weights. Copy all mutable planner state and RNG.
    weights = {id(net): net for bot in bots for net in (bot.model, bot.net, bot.setup_net)}
    return deepcopy(bots, weights)


def commit_plan(game, plan):
    branch = game.clone(copy_rng=True, copy_events=True)
    actor = branch.current
    if branch.phase != 'actions' or branch.winner is not None:
        raise ValueError('expected an active action phase')
    for move in [*plan, {'type': 'end_turn'}]:
        if branch.winner is not None:
            break
        if (branch.current != actor or branch.turn != game.turn
                or move not in branch.legal_actions(actor)):
            raise ValueError('invalid plan continuation')
        branch.apply(actor, move)
    if branch.winner is None and branch.turn != game.turn + 1:
        raise ValueError('missing handoff')
    return branch


def finish(game, bots):
    for _ in range(10000):
        if game.winner is not None:
            return dict(winner=game.winner, turns=game.turn)
        actor = game.current
        bot = bots[actor]
        view = Observation.for_policy(game, actor, bot)
        game.apply(actor, bot.choose(view, actor))
    raise ValueError('truncated continuation')


def fixture():
    select_parameter_checkpoint()
    # Reuse #316. Diagnostic only. No seed sweep, model fitting or production changes.
    seed = 172
    game = Game.new(list('abcd'), seed)
    bots = [Probe(seed*17+i+1, use_polish=False) for i in range(4)]
    for _ in range(5000):
        actor = game.current
        bot = bots[actor]
        view = Observation.for_policy(game, actor, bot)
        if game.turn >= 40 and game.phase == 'actions':
            # Keep the actual bots untouched until a decision to advance the trunk.
            probe = fork_bots([bot])[0]
            probe.observing = True
            probe.choose(view, actor)
            if probe.fork is not None:
                outcomes = {}
                for name, plan in probe.fork.items():
                    branch = commit_plan(game, plan)
                    outcomes[name] = finish(branch, fork_bots(bots))
                moves = [first(probe.fork[k]) for k in ARMS]
                return dict(seed=seed, turn=game.turn, actor=actor,
                            first_move_groups=[moves.index(a) for a in moves],
                            moves={k: first(v)['type'] for k, v in probe.fork.items()}, outcomes=outcomes)
        game.apply(actor, bot.choose(view, actor))
        if game.winner is not None:
            break
    raise ValueError('no disagreement in the fixture')
