"""One native picker intervention per seat on an unchanged four-player T12s trunk.

The caller owns declarations, board isolation, model identity and inference.
Measure the first action emitted by choose(), including redirects. All later
decisions use the ordinary continuation policy. No forced plan suffix.
"""

from dataclasses import replace
import json
import math

from catan_ai.observation import Observation
from scripts.joint_native_critic import NativeCritic, polished
from scripts.joint_plan_fork import finish, fork_bots


def eligible(rows):
    """Decide on the control menu before evaluating the candidate."""
    if any(value == math.inf or world.winner is not None for _, value, world in rows):
        return False
    if any(not math.isfinite(value) for _, value, _ in rows):
        raise ValueError("invalid control logit")
    return len(rows) >= 2 and any(not plan for plan, _, _ in rows) and any(plan for plan, _, _ in rows)


class ActionProbe(NativeCritic):
    candidate = None
    inspected = False

    def _score_sequences(self, view, seat, seqs, base_world=None):
        rows = super()._score_sequences(view, seat, seqs, base_world)
        if self.candidate is None or self.prior is None or base_world is None or not eligible(rows):
            return rows
        if self.inspected:
            raise ValueError("multiple picker interventions")
        self.inspected = True
        other = polished.score(self.candidate, replace(view, setup_index=0), seqs, base_world, view.events)
        if [r[0] for r in rows] != [r[0] for r in other] or any(not math.isfinite(r[1]) for r in other):
            raise ValueError("changed menu or invalid candidate logit")
        return other


def control_planners(seed, policy):
    """A homogeneous native T12s trunk. Keep policy weights separate from the candidate critic."""
    if policy not in ("hybrid158", "full500"):
        raise ValueError("unknown policy")
    bots = [ActionProbe(seed * 17 + i + 1, use_polish=False) for i in range(4)]
    if policy == "full500":
        import torch
        from scripts import joint_full500 as full

        cfg = json.loads(full.SPEC.read_bytes())
        if any(bot.cfg != cfg["picker"] for bot in bots):
            raise ValueError("Full500 picker mismatch")
        # #405 student() mutates the lru-cached model. Revalidate the export
        # on disk and never alias that cache, even if the student loaded first.
        with torch.random.fork_rng(devices=[]):
            model = full.field.load.__wrapped__("runs/u500", full.SPEC).requires_grad_(False)
        for bot in bots:
            bot.model = model
            bot.joint_sha256 = cfg["artifacts"]["joint"]["npz_sha256"]
    return bots


def choose_once(bot, view, seat, model):
    """Retain post-choice planner state, but remove the replacement critic before continuation."""
    if bot.use_polish or bot.audit is not None or bot.candidate is not None or bot.inspected or model is None:
        raise ValueError("expected clean control")
    bot.candidate = model
    try:
        action = bot.choose(view, seat)
        if not isinstance(action, dict) or not action.get("type"):
            raise ValueError("invalid emitted action")
        return action, bot.inspected
    finally:
        bot.candidate = None
        bot.inspected = False


def continuation(game, bots, actor_bot, action):
    """The acting copy has consumed choose(). Other seats retain pre-decision state."""
    seat = game.current
    if actor_bot is bots[seat] or actor_bot.candidate is not None or actor_bot.inspected:
        raise ValueError("unsafe branch actor")
    branch = game.clone(copy_rng=True, copy_events=True)
    others = fork_bots(bots)
    others[seat] = actor_bot
    branch.apply(seat, action)
    return finish(branch, others)


def board(game, bots, model, *, first_turn):
    """Advance the supplied trunk normally. Count agreement and absent opportunities as zero."""
    if (
        len(bots) != 4
        or len(game.players) != 4
        or model is None
        or not game.record_events
        or game.winner is not None
        or any(
            not isinstance(b, ActionProbe)
            or b.model is model
            or b.joint_sha256 != bots[0].joint_sha256
            or b.use_polish
            or b.audit is not None
            or b.candidate is not None
            or b.inspected
            for b in bots
        )
    ):
        raise ValueError("expected four native control planners")
    results = [None] * 4
    for step in range(10000):
        seat = game.current
        bot = bots[seat]
        view = Observation.for_policy(game, seat, bot)
        intervention = None
        if game.turn >= first_turn and game.phase == "actions" and results[seat] is None:
            actor = fork_bots([bot])[0]
            alternative, inspected = choose_once(actor, view, seat, model)
            if inspected:
                intervention = alternative
        action = bot.choose(view, seat)
        if intervention is not None:
            changed = action != intervention
            outcome = continuation(game, bots, actor, intervention) if changed else None
            results[seat] = dict(
                seat=seat,
                turn=game.turn,
                step=step,
                control=action["type"],
                candidate=intervention["type"],
                changed=changed,
                outcome=outcome,
            )
        game.apply(seat, action)
        if game.winner is not None:
            delta = 0
            for i, row in enumerate(results):
                if row is None:
                    continue
                if not row["changed"]:
                    row["outcome"] = dict(winner=game.winner, turns=game.turn)
                delta += int(row["outcome"]["winner"] == i) - int(game.winner == i)
            return dict(winner=game.winner, turns=game.turn, decisions=results, lift=delta / 4)
    raise ValueError("truncated trunk")
