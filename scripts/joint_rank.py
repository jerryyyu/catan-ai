"""The hybrid picker: the t12s planner, its plans extended by a policy network's beam and reranked by its prior.

The network sees real public history; the value net keeps the planner's card-counted world. One pick encodes the root
once, and the prior is computed only when it could change the move (``decisive``).
"""
from collections.abc import Callable, Sequence
from dataclasses import replace
import math
from typing import Any

import torch

from catan_ai.observation import Observation
from catan_ai.openhex_tuned import OpenHexTunedP1T12sPlanner
from scripts.joint_inputs import BoardEncoder, joint_inputs

Action = dict[str, Any]
Plan = list[Action]
Scored = tuple[Plan, float, Any]                     # plan, value-net logit, world after it
Rank = Callable[[Observation, Sequence[Action]], list[float]]
END: Action = {'type': 'end_turn'}
DETERMINISTIC = {'build_road', 'build_city', 'build_settlement', 'bank_trade'}
DETERMINISTIC_CARDS = {'road_building', 'year_of_plenty'}


def first(seq: Plan | None) -> Action:
    return seq[0] if seq else END


def adjust(scored: list[Scored], moves: Sequence[Action], scores: list[float], cfg: dict) -> list[Scored]:
    """Penalize each distinct first move once, independent of continuation length."""
    if len(moves) != len(scores) or not all(map(math.isfinite, scores)):
        raise ValueError('invalid policy scores')
    if not scored:
        return []
    priors = [scores[moves.index(first(seq))] for seq, _, _ in scored]
    peak = max(priors)
    return [(seq, value - min(cfg['max_penalty'], cfg['prior_weight'] * (peak - prior)), world)
            for (seq, value, world), prior in zip(scored, priors, strict=True)]


def decisive(scored: list[Scored], cap: float) -> bool:
    """Whether no prior (a penalty of at most ``cap``) can change the first move or its continuation."""
    if not scored:
        return True
    best, peak, _ = max(scored, key=lambda row: row[1])
    # A shared penalty can round an earlier, slightly worse continuation up to a tie.
    # Each subtraction rounds by at most half an ulp at the larger endpoint magnitude.
    margin = math.ulp(abs(peak) + cap)
    return all(value < peak - cap if first(path) != first(best) else value == peak or value < peak - margin
               for path, value, _ in scored)


def predictable(move: Action) -> bool:
    return move['type'] in DETERMINISTIC or (
        move['type'] == 'play_development' and move['card'] in DETERMINISTIC_CARDS)


def irrelevant(moves: Sequence[Action], width: int) -> bool:
    """Whether scores cannot matter: nothing extends the beam, and a lone purchase survives the cut anyway."""
    buys = sum(m['type'] == 'buy_development' for m in moves)
    return not any(map(predictable, moves)) and (buys == 0 or (buys == 1 and len(moves) <= width))


def continuations(view: Observation, options: Sequence[Action], scores: list[float], rank: Rank, scorer,
                  width: int, depth: int) -> list[Plan]:
    """Complete deterministic paths, purchase boundaries, or the one path that wins now."""
    seat = view.seat
    root = scorer._world(view)
    root.rolled = view.rolled
    root.setup_index = view.setup_index
    if any(a['type'] == 'buy_development' for a in view.actions):
        root.deck = ['unknown']
    frontier: list[tuple[float, Any, Plan, Observation]] = [(0., root, [], view)]
    leaves: list[Plan] = []
    for step in range(depth + 1):
        children = []
        for score, world, path, obs in frontier:
            legal = world.legal_actions(seat)
            if END in obs.actions and END in legal:
                leaves.append(path)
            if step == depth:
                continue
            moves = obs.actions if path else options
            values = rank(obs, moves) if path else scores
            for i in sorted(range(len(moves)), key=values.__getitem__, reverse=True)[:width]:
                move = moves[i]
                if move not in legal or move not in obs.actions:
                    continue
                if move['type'] == 'buy_development':
                    leaves.append([*path, move])
                    continue
                if not predictable(move):
                    continue
                child = world.clone()
                child.apply(seat, move)
                if child.winner == seat:
                    return [[*path, move]]
                if child.current != seat or child.phase not in ('actions', 'free_roads'):
                    continue
                after = Observation.from_game(child, seat, include_events=False)
                # The projected bank cannot prove later acquisition legality.
                # Reconsider these on the next real observation.
                allowed = tuple(a for a in after.actions
                                if a['type'] != 'bank_trade' and a.get('card') != 'year_of_plenty')
                if allowed:
                    players = tuple(p if j == seat else view.players[j] for j, p in enumerate(after.players))
                    after = replace(after, actions=allowed, players=players,
                                    events=(*obs.events, dict(seat=seat, action=move)))
                    children.append((score + values[i], child, [*path, move], after))
        frontier = sorted(children, key=lambda item: -item[0])[:width]
    return leaves


class ServingPlanner(OpenHexTunedP1T12sPlanner):
    """``OpenHexTunedP1T12sPlanner`` with the policy network in its plan search; ``neural = False`` turns it off."""

    neural = True
    joint_sha256: str                              # set by hybrid_serving.make_hybrid
    prior: tuple[Sequence[Action], list[float]] | None = None
    context: Observation | None = None              # the view with real public history, during a neural pick only
    tokens = None

    def __init__(self, rng, model, cfg, read_history=None, net=None):
        super().__init__(rng, net)
        self.model, self.cfg, self.read_history = model, cfg, read_history

    def scores(self, view: Observation, moves: Sequence[Action], root: bool) -> list[float]:
        """Log-probabilities of ``moves``. The root encoding is kept for the rest of the pick."""
        if view.phase not in ('setup_settlement', 'setup_road'):
            view = replace(view, setup_index=0)     # the post-setup input the network was trained on
        data = joint_inputs(view, candidates=moves, encoder=self.encoder)
        tokens = self.tokens if root else None
        if tokens is None:
            tokens = self.model.encode(torch.from_numpy(data['graph']).unsqueeze(0), torch.tensor([data['history']]))
            if root:
                self.tokens = tokens
        actions = torch.tensor([data['actions']])
        mask = torch.ones(actions.shape[:2], dtype=torch.bool)
        return self.model.policy_logits(tokens, actions, mask).log_softmax(-1)[0].tolist()

    @torch.inference_mode()
    def _pick(self, view, seat):
        if not self.neural:
            return super()._pick(view, seat)
        if self.model.training or self.context is not None or next(self.model.parameters()).device.type != 'cpu':
            raise ValueError('requires non-reentrant CPU inference')
        self.encoder = BoardEncoder()
        self.context = replace(view, events=view.events if self.read_history is None else self.read_history())
        try:
            return super()._pick(view, seat)
        finally:
            self.prior = self.tokens = self.context = self.encoder = None

    def _openhex_sequences(self, view, seat):
        """The planner's own plans, then the network's beam plans it lacks."""
        plans = super()._openhex_sequences(view, seat)
        moves = [a for a in view.actions if predictable(a) or a['type'] == 'buy_development']
        if self.context is None or not moves:
            return plans
        width, history = self.cfg['width'], self.context.events

        def rank(obs, options):
            if irrelevant(options, width):
                return [0.] * len(options)
            return self.scores(replace(obs, events=history + obs.events[len(view.events):]), options, False)

        root = [0.] * len(moves) if irrelevant(moves, width) else self.scores(self.context, moves, True)
        for plan in continuations(view, moves, root, rank, self, width, self.cfg['depth']):
            if plan and plan not in plans:
                plans.append(plan)
        return plans

    def _needs_prior(self, scored: list[Scored]) -> bool:
        return not decisive(scored, self.cfg['max_penalty'])

    def _argmax(self, scored):
        # The expansion override also calls this, outside a pick: it keeps its original score units.
        if self.context is not None and self.prior is None and self._needs_prior(scored):
            self.prior = self.context.actions, self.scores(self.context, self.context.actions, True)
        return super()._argmax(scored if self.prior is None else adjust(scored, *self.prior, self.cfg))
