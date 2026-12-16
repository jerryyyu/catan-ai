"""Option A (experiments/t15c-frozen-head.json): the frozen-trunk t15c plan-ranking head replaces u158 in both roles.

The served planner (``joint_rank.ServingPlanner`` under every Release 14-16 mixin) reads the 409k u158 graph
transformer in exactly two places, both through ``model_scores`` (``joint_beam``):

1. **proposals**: ``UnionPlanner._extend`` -> ``joint_union.union_paths`` -> ``joint_beam.continuations``, a 4-wide,
   5-deep beam over our remaining deterministic moves, ranked by ``rank(obs, moves)`` (u158 log-softmax per move);
2. **nudge**: ``RankedPlanner._prior_scores``, the capped first-move re-rank prior (``joint_rank.adjust``, <= .15).

Nothing else in the chain (DevCardMixin, TradeAnswerMixin, ValueHeuristicMixin, ValuePlacementMixin, the counted
bridge) reads ``self.model``. This module replaces both calls with the tiles head and builds the release without ever
loading u158:

* **nudge**: ``tiles_prior_seat.TilesPriorMixin`` unchanged (#467 arm D): first-move logits = logsumexp of the head's
  plan scores over the scored plan afterstates.
* **proposals**: ``HeadOnlyMixin._extend`` runs the same ``joint_beam.continuations`` (same width, depth, legality,
  purchase and win handling, same leaf merge as ``union_paths``) with ``head_move_scores`` as its ranker. The head ranks
  afterstates, not moves, so each candidate move is scored by the head on the afterstate it leads to from the beam
  node's world (the root ``_world`` exactly as ``continuations`` builds it, replayed along the node's path, which the
  child observation carries in its appended events). A development purchase scores as T12s scores it (deck-prior
  weighted mean over ``purchase_variants``' non-winning rows); an immediate win gets the top score. Moves the beam can
  never expand (not ``predictable`` and not a purchase) or that do not replay get a floor 30 nats below the lowest
  scored move, so they sort last; u158 could spend beam slots on them, the head does not. Scores are log-softmax
  normalized over the scored moves, so path scores sum per-step log probabilities as before.
* **no u158**: ``release14_without_u158`` builds ``compose(ServingPlanner, D1+D2)`` with ``model=None`` after the same
  ``hybrid_serving`` dependency and torch checks ``resolve`` runs, without reading ``checkpoints/u158.npz``;
  ``_beam_scores`` raises if anything still reaches the joint model.

The value net (t15c, ``self.net``) is untouched: the head was trained on a frozen t15c trunk (value bit-identical by
construction) and runs as its own small torch module on the same afterstate rows.
"""
from __future__ import annotations

from dataclasses import dataclass

# experiments/t15c-frozen-head.json output; pinned PENDING in tiles_prior_seat.PINS until the declared training run.
HEAD = 'runs/t15c-frozen-head-v1/t15c_frozen.pt'
FLOOR = 30.0   # nats below the lowest scored move for moves the beam cannot expand


class JointModelForbidden(RuntimeError):
    """Raised if the u158 joint policy is reached from a head-only seat."""


def release14_without_u158(rng):
    """The Release 14 planner (``devcard_planner.make(DEVCARD['planner_hybrid_158k_d12'])``) with ``model=None``.

    Same class composition, picker, read_history and pinned-dependency / torch checks as ``hybrid_serving.resolve``,
    but the u158 export is never read or built."""
    from catan_ai import hybrid_serving as hs
    from catan_ai.bots import DEVCARD
    from catan_ai.devcard_planner import compose
    hs._verify_dependencies()
    import torch
    if torch.__version__.split('+')[0] != hs.TORCH_VERSION:
        raise ValueError('unverified torch version')
    from scripts.joint_rank import ServingPlanner
    bot = compose(ServingPlanner, DEVCARD['planner_hybrid_158k_d12'])(rng, None, hs.PICKER.copy(), None)
    bot.joint_sha256 = None
    return bot


def beam_root(planner, view):
    """The root world exactly as ``joint_beam.continuations`` builds it (``_world`` is a pure function of ``view``)."""
    root = planner._world(view)
    root.rolled = view.rolled
    root.setup_index = view.setup_index
    if any(a['type'] == 'buy_development' for a in view.actions):
        root.deck = ['unknown']
    return root


def head_move_scores(head, view, seat, node_world, path, moves):
    """Per-move log-softmax scores from the head on each move's afterstate from ``node_world`` (reached by ``path``)."""
    from catan_ai.pv_search import _replay
    from scripts.joint_beam import predictable
    from scripts.tiles_prior_seat import plan_rows
    scored, at = [], []
    for i, move in enumerate(moves):
        if not (predictable(move) or move['type'] == 'buy_development'):
            continue
        replayed = _replay(node_world.clone(), seat, [move])
        if replayed is None:
            continue
        scored.append(([*path, move], None, replayed[0]))
        at.append(i)
    if not scored:
        return [0.0] * len(moves)
    spans = plan_rows(view, seat, scored)
    flat = [x for rows, _ in spans for x in rows]
    s = head.scores(flat) if flat else []
    raw, k = [], 0
    for rows, weights in spans:
        n = len(rows)
        raw.append(None if not n else sum(w * v for w, v in zip(weights, s[k:k + n])) / sum(weights))
        k += n
    finite = [v for v in raw if v is not None]
    top = (max(finite) + 10.0) if finite else 0.0   # an immediate win outranks every scored move
    raw = [top if v is None else v for v in raw]
    peak = max(raw)
    import math
    norm = peak + math.log(sum(math.exp(v - peak) for v in raw))
    out = [min(raw) - norm - FLOOR] * len(moves)
    for i, v in zip(at, raw):
        out[i] = v - norm
    return out


@dataclass
class _Beam:
    view: object
    root: object
    events: int


class HeadOnlyMixin:
    """In front of ``tiles_prior_seat.TilesPriorMixin``: the beam proposals come from the head too (no u158)."""

    def admission_identity(self):
        ident = super().admission_identity()
        ident.update(joint_policy='none (u158 not loaded)', beam_ranker='tiles head', prior='tiles head')
        return ident

    def _beam_scores(self, obs, moves):
        raise JointModelForbidden('head-only seat reached the u158 beam ranker')

    def _extend(self, view, base):
        from catan_ai.pv_search import _replay
        from scripts.joint_beam import continuations
        from scripts.joint_union import eligible
        moves = [a for a in view.actions if eligible(a)]
        if not moves:
            return base
        seat, beam = view.seat, _Beam(view, beam_root(self, view), len(view.events))

        def rank(obs, options):
            path = [e['action'] for e in obs.events[beam.events:]]
            node = beam.root if not path else _replay(beam.root.clone(), seat, path)
            if node is None or (path and node[1]):
                raise ValueError('beam node does not replay from the root')
            world = beam.root if not path else node[0]
            return head_move_scores(self.tiles_head, view, seat, world, path, options)

        _, extra, _ = continuations(view, moves, rank(view, moves), rank, self, self.cfg['width'], self.cfg['depth'])
        result = list(base)
        for plan in extra:
            if plan and plan not in result:
                result.append(plan)
        return result


_CLASSES: dict = {}


def attach_head_only(bot, head):
    """Recompose a built u158-free planner with ``HeadOnlyMixin`` + ``TilesPriorMixin`` in front (as ``attach_head``)."""
    from scripts.joint_rank import RankedPlanner
    from scripts.tiles_prior_seat import TilesPriorMixin
    base = type(bot)
    if not issubclass(base, RankedPlanner):
        raise ValueError('the head-only seat needs a ranked (joint_rank) planner')
    if bot.model is not None:
        raise ValueError('head-only seat built on a planner that holds the joint model')
    if base not in _CLASSES:
        _CLASSES[base] = type(f'HeadOnly_{base.__name__}', (HeadOnlyMixin, TilesPriorMixin, base), {})
    bot.__class__ = _CLASSES[base]
    bot.tiles_head = head
    bot.tiles_head_sha256 = getattr(head, 'sha256', None)
    return bot
