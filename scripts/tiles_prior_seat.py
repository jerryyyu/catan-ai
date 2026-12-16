"""Opt-in seat: Release 13 with the tiles plan-ranking head as its capped re-rank prior (experiments/tiles-policy-head.json).

Release 13 (``hybrid_serving.make_hybrid``) is ``joint_rank.ServingPlanner``: the 158k unified policy feeds two calls,
the beam continuations added to the plan menu (``_beam_scores``) and the capped first-move re-rank prior
(``_prior_scores``, read by ``RankedPlanner._argmax`` through ``joint_rank.adjust``: penalty
``min(.15, .05 * (peak - prior))`` over the scored plans' first moves). This seat swaps only the second: the menu, the
beam, T12s, the road bias, the cap, the weight, the pins and every other decision stay Release 13's. No production
default, release pin or pinned dependency changes (``hybrid_serving._runtime`` still verifies them).

The head ranks plans by their afterstates, which exist only after T12s scored the menu, so the prior is built at the
first ranked ``_argmax`` of a decision from the scored worlds: plan score = weighted mean head output over its encoder
rows (``encode_world``; a development purchase uses ``purchase_variants``' non-winning rows and weights, exactly the
rows T12s scored), first-move score = logsumexp over its plans, normalized over the scored first moves (only
differences enter ``adjust``). Moves no plan starts with get the minimum (never read: ``adjust`` looks up only scored
plans' first moves). A plan that wins at once has no rows; its move gets the maximum (its value is infinite anyway).

``prior='u158'`` builds the unchanged ServingPlanner path (the equivalence control in the tests).

    plugin:scripts.tiles_prior_seat:make:runs/tiles-policy-head-v1/<arm>.pt

The argument must be a ``PINS`` key whose bytes match; weights stay local (no committed weights).
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]

# A pin whose checkpoint does not exist yet (its offline bar has not passed); never a sha256.
PENDING = 'pending: sha256 to be bound after the offline gate passes'

# checkpoint path (relative to the checkout) -> sha256. Filled after the declared training run, before any screen.
PINS: dict[str, str] = {
    # experiments/r16-models-dev.json arm D (Release 16 + this head): the t15c arm of experiments/tiles-policy-head.json
    # (Ultra ~/catan-rank/runs/tiles-policy-head-v1/t15c.pt; kept by Jerry's amendment despite its value-retention FAIL).
    'runs/tiles-policy-head-v1/t15c.pt': 'fed93b266ff51bba0889a892fb8f144530c96ae62a4b498edac4fbcbcbc0e41d',
    # experiments/t15c-frozen-head.json (option A): plan-ranking head on the FROZEN t15c trunk, replacing u158 in both
    # roles (scripts/frozen_head_seat.py). Pending until the declared Ultra training run and its offline gates.
    'runs/t15c-frozen-head-v1/t15c_frozen.pt': PENDING,
}


class RankHead:
    """The trained head in torch (CPU, float32): ``scores(rows)`` -> one float per raw encoder row."""

    def __init__(self, blob):
        import torch
        from scripts.train_tiles_policy import make_policy_net
        torch.set_num_threads(1)
        self.torch = torch
        net = make_policy_net(torch, blob.get('size'))
        net.value.load_state_dict(blob['state'])
        net.rank.load_state_dict(blob['rank_state'])
        self.net = net.eval()
        self.mean, self.sd = blob['mean'].float(), blob['sd'].float()

    def scores(self, rows):
        torch = self.torch
        with torch.no_grad():
            x = (torch.as_tensor(rows, dtype=torch.float32) - self.mean) / self.sd
            return self.net(x)[1].double().tolist()


def load_head(path: str) -> RankHead:
    if path not in PINS:
        raise ValueError(f'unpinned tiles prior checkpoint {path!r}')
    if PINS[path].startswith('pending'):
        raise ValueError(f'{path}: {PENDING}')
    full = ROOT / path
    if PINS[path] != hashlib.sha256(full.read_bytes()).hexdigest():
        raise ValueError(f'unpinned or mismatched tiles prior checkpoint {path!r}')
    import torch
    head = RankHead(torch.load(full, weights_only=False, map_location='cpu'))
    head.sha256 = PINS[path]
    return head


def plan_rows(view, seat, scored):
    """[(rows, weights)] per scored plan, the encoder rows T12s scored for it (empty for an immediate win)."""
    from catan_ai.encoding import encode_world
    from catan_ai.purchase_scoring import deck_prior, purchase_variants
    out, prior = [], None
    for seq, _value, world in scored:
        if world.winner == seat:
            out.append(([], []))
        elif any(a['type'] == 'buy_development' for a in seq):
            prior = deck_prior(view, seat) if prior is None else prior
            v = [(w, x) for w, won, x in purchase_variants(world, seat, view, prior=prior) if not won]
            out.append(([x for _, x in v], [w for w, _ in v]))
        else:
            out.append(([encode_world(world, seat)], [1.0]))
    return out


def head_prior(head, view, seat, scored, moves):
    """First-move scores over ``moves`` (natural-log units, normalized over the scored first moves)."""
    spans = plan_rows(view, seat, scored)
    flat = [x for rows, _ in spans for x in rows]
    s = head.scores(flat) if flat else []
    at, plan = 0, []
    for rows, weights in spans:
        k = len(rows)
        plan.append(None if not k else sum(w * v for w, v in zip(weights, s[at:at + k])) / sum(weights))
        at += k
    groups = {}
    for (seq, _v, _w), score in zip(scored, plan, strict=True):
        if score is not None:
            groups.setdefault(moves.index(seq[0] if seq else {'type': 'end_turn'}), []).append(score)
    logit = {m: max(v) + math.log(sum(math.exp(u - max(v)) for u in v)) for m, v in groups.items()}
    if logit:
        peak = max(logit.values())
        norm = peak + math.log(sum(math.exp(v - peak) for v in logit.values()))
        logit = {m: v - norm for m, v in logit.items()}
    lo, hi = (min(logit.values()), max(logit.values())) if logit else (0.0, 0.0)
    out = [logit.get(i, lo) for i in range(len(moves))]
    for (seq, _v, _w), score in zip(scored, plan, strict=True):
        if score is None:  # an immediate win: no rows, no penalty
            out[moves.index(seq[0] if seq else {'type': 'end_turn'})] = hi
    return out


class TilesPriorMixin:
    """In front of a ``joint_rank.RankedPlanner`` subclass: the capped re-rank prior comes from ``tiles_head`` over the
    scored plan afterstates instead of the 158k model (menu, beam, value net and cap unchanged)."""

    tiles_head = None
    tiles_head_sha256 = None
    _decision = None

    def admission_identity(self):
        ident = super().admission_identity()
        ident['tiles_prior_sha256'] = self.tiles_head_sha256
        return ident

    def _prior_scores(self, context, moves):
        return None  # placeholder: built from the scored worlds at the first ranked argmax

    def _pick(self, view, seat, fixed=True):
        self._decision = (view, seat, None)
        try:
            return super()._pick(view, seat, fixed)
        finally:
            self._decision = None

    def _argmax(self, scored):
        if self.prior is not None and self._decision is not None:
            view, seat, cached = self._decision
            moves = self.prior[0]
            if cached is None:  # the raw and road-biased calls share worlds and first moves
                cached = head_prior(self.tiles_head, view, seat, scored, list(moves))
                self._decision = (view, seat, cached)
            self.prior = (moves, cached)
        return super()._argmax(scored)


def planner_class(head=None):
    """``ServingPlanner`` whose re-rank prior is ``head`` (None: the unchanged Release 13 path)."""
    from scripts.joint_rank import ServingPlanner

    if head is None:
        return ServingPlanner
    return type('TilesPriorPlanner', (TilesPriorMixin, ServingPlanner), {'tiles_head': head})


_HEAD_CLASSES: dict = {}


def attach_head(bot, head):
    """Recompose a built planner (Release 16: the Release 15 planner with ``TradeAnswerMixin``) in place with
    ``TilesPriorMixin`` in front: constructor, RNG draws, value net and trade answers untouched; only the re-rank prior
    changes. The head is per instance (``bot.tiles_head``)."""
    from scripts.joint_rank import RankedPlanner
    base = type(bot)
    if not issubclass(base, RankedPlanner):
        raise ValueError('the tiles prior needs a ranked (joint_rank) planner')
    if base not in _HEAD_CLASSES:
        _HEAD_CLASSES[base] = type(f'TilesPrior_{base.__name__}', (TilesPriorMixin, base), {})
    bot.__class__ = _HEAD_CLASSES[base]
    bot.tiles_head = head
    bot.tiles_head_sha256 = getattr(head, 'sha256', None)
    return bot


def make_planner(path: str | None, rng, model=None):
    """Release 13 with the tiles head at ``path`` as prior (``None``: Release 13 itself), same picker and pins."""
    from catan_ai import hybrid_serving as hs
    planner, served_model, digest = hs.resolve(hs.PRIMARY)
    cls = planner if path is None else planner_class(load_head(path))
    if not issubclass(cls, planner):
        raise ValueError('tiles prior seat does not wrap the served planner')
    bot = cls(rng, served_model if model is None else model, hs.PICKER.copy(), None)
    bot.joint_sha256 = digest
    return bot


def game_id(seed: int, color: str) -> str:
    """Invert ``arena.participant_seed`` (any slot, non-wrapping block) to the arena game id."""
    return f'arena-{seed // 16}-r{seed // 4 % 4}-{color}'


def make(*, client, color, seed, arg):
    """Arena plugin factory: the same ``SeatDriver`` + recording ``Bridge`` an ``ours:`` seat gets."""
    from catan_ai.hybrid_serving import PRIMARY
    from catan_ai.local_checkpoint import select_parameter_checkpoint
    from tools.openhex.arena import _recording_bridge
    from tools.openhex.client import SeatDriver

    select_parameter_checkpoint()
    make_planner(arg, random.Random(0))  # fail closed at seat construction

    def factory(derived_seed):
        select_parameter_checkpoint()
        return make_planner(arg, random.Random(derived_seed))

    bridge = _recording_bridge()(PRIMARY, seed=seed, factory=factory)
    return SeatDriver(client, bridge, game_id(seed, color))
