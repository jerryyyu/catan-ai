"""Release 20's fast seat with the c01 search head in u158's two roles: beam proposals and the capped re-rank prior.

Opt-in screen seats; nothing served changes. The base is ``vpto_perf_v3.make_fast_planner`` on the Release 20 value
net (``checkpoints/value-c01vm``; any ``PINS_V3`` stem is accepted, as for every fast seat), which is decision-identical
to Release 20's ``make_r16_vp_to_v3_seat``. u158 (``planner_hybrid_158k``'s joint policy) has exactly two jobs there:

1. Beam proposals (``LazyPicker._extend`` -> ``joint_union.union_paths`` -> ``joint_beam.continuations``): from the
   root, a frontier of at most ``width`` (4) partial plans is grown for ``depth`` (5) steps. At each frontier node the
   node's moves are ranked by u158 log-probabilities (root: the eligible moves, i.e. builds, bank trades, road
   building / year of plenty and dev-card buys; deeper: every allowed action of the projected afterstate except bank
   trades and year of plenty), the top ``width`` are expanded (a buy becomes a leaf, a non-deterministic move is
   skipped, a deterministic one is applied), children are scored by the cumulative log-probability of their path, the
   best ``width`` children form the next frontier, and every path at which ``end_turn`` is legal is a plan. The plans
   are appended to the production menu (``candidate_sequences`` + roads + dev-card plays), which the value net scores.
   ``joint_picker_speed.irrelevant`` skips u158 (all-zero scores) where no child could enter the frontier.
2. The capped re-rank prior (``LazyPicker._argmax`` -> ``joint_rank.adjust``): a first-move penalty
   ``min(0.15, 0.05 x (peak - prior))``, computed only on non-``decisive`` picks.

This module replaces them independently (``BEAMS`` x ``PRIORS``):

* beam ``head``: the same ``union_paths`` / ``continuations`` call, same width, depth, frontier rule, leaf rule and
  ``irrelevant`` skip; only the per-node move scores change. Each scorable move of a node gets the head score of the
  plan it makes (node path + move; ``end_turn`` = the node path itself, i.e. stop here), computed exactly as the
  head scores a searched plan: the plan's afterstate rows as the value net would receive them
  (``_score_sequences`` with the value net short-circuited, so buys get their deck-prior variant rows, immediate
  wins no row) tiled by ``search_record.tile``, rebuilt as the head was trained (``vpto_head_prior.v3_rows``,
  frozen c01v trunk, head), weighted mean per plan. The node's scores are ``log_softmax(BEAM_SCALE x score)`` over its
  scorable moves, so the frontier still accumulates path log-probabilities (now of the head read as a policy).
  An immediate win scores ``WIN`` (above every log-probability; ``continuations`` returns it on expansion); a move
  with no deterministic afterstate (knight, monopoly, a refused replay) scores ``UNSCORABLE`` (it never takes a slot
  a scorable move could take; u158 could spend slots on them, and ``continuations`` skips them anyway).
  Cost: these node rows are extra trunk forwards (u158 never value-scored intermediate states); ``hb_stats`` counts
  them per decision.
* prior ``head-raw`` / ``head-cal``: ``vpto_head_prior.HeadPriorMixin`` (#627) unchanged, its first-move log scores
  multiplied by 1 (raw) or ``PRIOR_SCALE`` (calibrated: the head's within-pick spread matched to u158's on recorded
  decisions, ``scripts/head_beam_offline.py``); ``none``: a zero prior (``adjust`` subtracts exactly 0.0, so the
  pick is value + bonuses only); ``u158``: the fast seat's own.

With beam and prior both off u158 (``head`` + a non-``u158`` prior) the release is built with ``hybrid_serving.resolve``
deferred in the constructing thread only (as ``value_swap_seat`` defers legacy nets): the planner class and pins are
the release's own, but u158's npz is never read, ``JointModel`` is never constructed, and ``bot.model`` is
``AbsentU158``, which raises on any use. With both roles ``u158`` the seat is the fast seat itself (byte-identical
traces, ``tests/test_vpto_head_beam.py``).

    plugin:scripts.vpto_head_beam:make_r20_head_full_cal_seat:checkpoints/value-c01vm
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
import functools
import hashlib
import json
import math
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

R20_STEM = 'checkpoints/value-c01vm'
BEAMS = ('u158', 'head')
PRIORS = ('u158', 'head-raw', 'head-cal', 'none')
# Head-score multipliers (the head's T=0.03 logits are ~33x a value logit; u158's are policy log-probabilities).
# PRIOR_SCALE: pooled within-pick SD of u158's first-move log-prior over the scored first moves divided by the head's,
# on 241 non-decisive GS-table picks of 500 (scripts/head_beam_offline.py calibrate, seeds 23700000.., clean f032c7b,
# float32; receipt docs/results/head-beam-calibrate.json: u158 SD 2.058, head raw SD 3.383). BEAM_SCALE: the same
# constant (one calibration for both roles). Fixed before any arm's readout.
PRIOR_SCALE = 0.6085570939403947
BEAM_SCALE = PRIOR_SCALE
WIN = 1.0
UNSCORABLE = -1e9
IDENTITY = 'head-beam-v1'

# factory -> (beam, prior)
ARMS = {
    'make_r20_head_full_cal_seat': ('head', 'head-cal'),     # both roles, calibrated prior (the u158-free seat)
    'make_r20_head_full_raw_seat': ('head', 'head-raw'),     # both roles, raw prior (saturates the 0.15 cap)
    'make_r20_head_noprior_seat': ('head', 'none'),          # head beam, no nudge (control: does the nudge matter?)
    'make_r20_head_prior_cal_seat': ('u158', 'head-cal'),    # prior role only, calibrated (#627 + the scale)
}


# ------------------------------------------------------------------------------------------------ u158 deferred
class AbsentU158:
    """``bot.model`` of a seat that never loads u158: any use raises."""

    def __getattr__(self, name):
        raise RuntimeError(f'u158 is not loaded in this seat ({name})')

    def __call__(self, *args, **kwargs):
        raise RuntimeError('u158 is not loaded in this seat')


def _install_resolve() -> ContextVar:
    """Wrap ``catan_ai.hybrid_serving.resolve`` once per process; return the wrapper's ContextVar (True: the release
    resolves without its weights in this thread's context)."""
    from catan_ai import hybrid_serving as hs
    with hs.__dict__.setdefault('_head_beam_install_lock', threading.Lock()):
        current = hs.resolve
        flag = getattr(current, '_head_beam_no_u158', None)
        if flag is not None:
            return flag
        flag = ContextVar('head_beam_no_u158', default=False)

        @functools.wraps(current)
        def resolve(name):
            if flag.get():
                return _resolve_without_weights(name)
            return current(name)

        resolve._head_beam_no_u158 = flag
        resolve._head_beam_original = current
        hs.resolve = resolve
        return flag


def _resolve_without_weights(name):
    """``hybrid_serving.resolve(PRIMARY)`` minus the weights: the committed meta pin, the pinned dependencies and torch
    version are checked as the release checks them; the npz is never opened."""
    from catan_ai import hybrid_serving as hs
    if name != hs.PRIMARY:
        raise ValueError(f'the u158-free seat defers only {hs.PRIMARY}, not {name}')
    stem, digest, meta_digest = hs.RELEASES[name]
    meta = (hs.CHECKPOINTS / f'{stem}.meta.json').read_bytes()
    if hashlib.sha256(meta).hexdigest() != meta_digest or json.loads(meta)['npz_sha256'] != digest:
        raise ValueError(f'{name}: release meta mismatch')
    hs._verify_dependencies()
    import torch
    if torch.__version__.split('+')[0] != hs.TORCH_VERSION:
        raise ValueError('unverified torch version')
    from scripts.joint_rank import ServingPlanner
    return ServingPlanner, AbsentU158(), digest


@contextmanager
def no_u158():
    flag = _install_resolve()
    token = flag.set(True)
    try:
        yield
    finally:
        flag.reset(token)


# ------------------------------------------------------------------------------------------------ head beam
def node_scores(plan_scores, scale):
    """Per-move beam values from per-move plan head scores (float, ``math.inf`` = immediate win, None = no plan):
    ``log_softmax(scale x score)`` over the finite ones, ``WIN`` for wins, ``UNSCORABLE`` for the rest."""
    finite = [scale * s for s in plan_scores if s is not None and math.isfinite(s)]
    norm = 0.0
    if finite:
        peak = max(finite)
        norm = peak + math.log(sum(math.exp(v - peak) for v in finite))
    out = []
    for s in plan_scores:
        if s is None or s == -math.inf:
            out.append(UNSCORABLE)
        elif s == math.inf:
            out.append(WIN)
        else:
            out.append(scale * s - norm)
    return out


def plan_score(spec, s):
    """The head's plan score from its row spec (``vpto_head_prior.head_prior``'s weighted mean); inf for a win."""
    if spec is None:
        return math.inf
    live = [(w, k) for w, won, k in spec if not won]
    if not live:
        return math.inf
    return sum(w * s[k] for w, k in live) / sum(w for w, _ in live)


class HeadBeamMixin:
    """In front of the fast v3 planner (``head_beam_class``): u158's beam scorer and/or re-rank prior replaced."""

    beam_mode = 'u158'
    prior_mode = 'u158'
    prior_scale = 1.0
    beam_scale = 1.0
    search_head = None
    _rows_only = None
    hb_stats = None
    hb_record = None   # offline check: a dict filled per ranked pick (beam plans, prior, pick), else None

    def admission_identity(self):
        out = super().admission_identity()
        out['head_beam'] = {'identity': IDENTITY, 'beam': self.beam_mode, 'prior': self.prior_mode,
                            'beam_scale': self.beam_scale if self.beam_mode == 'head' else None,
                            'prior_scale': self.prior_scale if self.prior_mode.startswith('head') else None,
                            'u158_loaded': not isinstance(self.model, AbsentU158),
                            'search_head': None if self.search_head is None else dict(self.search_head.identity)}
        return out

    # -- prior
    def _pick(self, view, seat, fixed=True):
        rec = self.hb_record
        if rec is not None and fixed and self.ranking and self.enabled:
            rec.clear()
        if self.prior_mode.startswith('head'):
            pick = super()._pick(view, seat, fixed)   # HeadPriorMixin: capture, then the head prior
        else:
            from scripts.vpto_head_prior import HeadPriorMixin
            pick = super(HeadPriorMixin, self)._pick(view, seat, fixed)
        if rec is not None and fixed and self.ranking and self.enabled:
            rec['pick'] = pick
        return pick

    def _head_scores(self, scored):
        return [self.prior_scale * s for s in super()._head_scores(scored)]

    def _argmax(self, scored):
        if self.prior_mode == 'none' and self.context is not None and self.prior is None:
            from scripts.vpto_perf_picker import decisive
            if not decisive(scored, self.cfg['max_penalty']):   # where u158 would be read: a zero prior instead
                self.prior = self.context.actions, [0.0] * len(self.context.actions)
        out = super()._argmax(scored)
        rec = self.hb_record
        if rec is not None and self.context is not None and 'prior' not in rec and self.prior is not None:
            moves, scores = self.prior
            rec['prior'] = {'moves': [_key(m) for m in moves], 'scores': list(scores),
                            'first_moves': [_key(seq[0] if seq else {'type': 'end_turn'}) for seq, _v, _w in scored]}
        return out

    # -- beam
    def _logits(self, rows):
        if self._rows_only is not None:
            self._rows_only.append(list(rows))
            return [0.0] * len(rows)
        return super()._logits(rows)

    def _extend(self, view, base):
        if self.beam_mode != 'head':
            out = super()._extend(view, base)
            if self.hb_record is not None:
                self.hb_record['menu'] = (len(base), [list(p) for p in out])
            return out
        from scripts.joint_picker_speed import irrelevant
        from scripts.joint_union import union_paths
        from scripts.vpto_head_prior import bound_context
        if self.read_history is not None:
            raise ValueError('the head beam expects the counted seat (observation history)')
        history = self.context.events if self.context is not None else view.events
        width, depth = self.cfg['width'], self.cfg['depth']
        state = {'world': self._world(view), 'ctx': bound_context(self), 'cache': {}, 'history': len(history)}
        stats = self._hb_stats()
        started = time.perf_counter()
        nodes0, rows0 = stats['nodes'], stats['rows']

        def rank(obs, moves, root=False):
            if irrelevant(moves, width):
                return [0.] * len(moves)
            path = [] if root else self._path_of(obs, state['history'], view.seat)
            return self._head_rank(view, path, moves, state)

        out = union_paths(view, base, history, self, rank, width, depth,
                          initial=lambda moves: rank(self.context, moves, True))
        stats['decisions'] += 1
        stats['ms'].append(1000 * (time.perf_counter() - started))
        stats['nodes_per'].append(stats['nodes'] - nodes0)
        stats['rows_per'].append(stats['rows'] - rows0)
        if self.hb_record is not None:
            self.hb_record['menu'] = (len(base), [list(p) for p in out])
        return out

    def _hb_stats(self):
        if self.hb_stats is None:
            self.hb_stats = {'decisions': 0, 'nodes': 0, 'rows': 0, 'ms': [], 'nodes_per': [], 'rows_per': []}
        return self.hb_stats

    @staticmethod
    def _path_of(obs, history_len, seat):
        """The node's partial plan: the events ``continuations`` appended to the root's (``dict(seat, action)``)."""
        path = []
        for e in obs.events[history_len:]:
            if set(e) != {'seat', 'action'} or e['seat'] != seat:
                raise ValueError('unexpected beam node event')
            path.append(e['action'])
        return path

    def _head_rank(self, view, path, moves, state):
        from scripts.joint_beam import predictable
        plans, slots = [], []
        for m in moves:
            if m['type'] == 'end_turn' and path:
                plan = list(path)
            elif m['type'] == 'buy_development' or predictable(m):
                plan = [*path, m]
            else:
                slots.append(None)
                continue
            slots.append(len(plans))
            plans.append(plan)
        scores = self._plan_head_scores(view, plans, state)
        self.hb_stats['nodes'] += 1
        return node_scores([None if i is None else scores[i] for i in slots], self.beam_scale)

    def _plan_head_scores(self, view, plans, state):
        """Head plan scores (None: the replay refused the plan) with a per-decision cache keyed by the plan."""
        from scripts.search_record import tile
        from scripts.vpto_head_prior import HeadPriorMixin, v3_rows
        cache = state['cache']
        keys = [json.dumps(p, sort_keys=True) for p in plans]
        todo, seen = [], set()
        for k, p in zip(keys, plans):
            if k not in cache and k not in seen:
                seen.add(k)
                todo.append(p)
        if todo:
            self._rows_only = []
            try:
                scored = super(HeadPriorMixin, self)._score_sequences(view, view.seat, todo, state['world'])
            finally:
                calls, self._rows_only = self._rows_only, None
            rows, specs = tile(view, view.seat, scored, [(r, [0.0] * len(r)) for r in calls], None)
            s = self.search_head.scores(v3_rows(rows, state['ctx'])) if rows else []
            self.hb_stats['rows'] += len(rows)
            done = {}
            for (seq, _v, _w), spec in zip(scored, specs, strict=True):
                done[json.dumps(seq, sort_keys=True)] = plan_score(spec, s)
            for k in seen:
                cache[k] = done.get(k)
        return [cache[k] for k in keys]


def _key(action):
    return json.dumps(action, sort_keys=True)


# ------------------------------------------------------------------------------------------------ build
def _lazy_picker():
    from scripts.joint_union import UnionPlanner
    from scripts.vpto_perf_picker import LazyPicker

    class HeadLazyPicker(LazyPicker):
        """``LazyPicker`` that, without u158, sets the ranked pick's context without touching the model."""

        def _pick(self, view, seat, fixed=True):
            if not isinstance(self.model, AbsentU158) or not fixed or not self.ranking or not self.enabled:
                return super()._pick(view, seat, fixed)
            if self.context is not None:
                raise ValueError('requires non-reentrant inference')
            self.context = replace(view, events=view.events if self.read_history is None else self.read_history())
            try:
                return UnionPlanner._pick(self, view, seat, fixed)
            finally:
                self.prior = self.tokens = self.context = self.encoder = None

        def _prior_scores(self, context, moves):
            if isinstance(self.model, AbsentU158):
                raise RuntimeError('u158 is not loaded in this seat (eager prior)')
            return super()._prior_scores(context, moves)

        def _beam_scores(self, obs, moves):
            if isinstance(self.model, AbsentU158):
                raise RuntimeError('u158 is not loaded in this seat (eager beam)')
            return super()._beam_scores(obs, moves)

    return HeadLazyPicker


@functools.lru_cache(maxsize=8)
def head_beam_class(fast):
    """The fast class ``(OfferMixinV3, base, LazyPicker)`` recomposed as
    ``(HeadBeamMixin, HeadPriorMixin, OfferMixinV3, base, HeadLazyPicker)``."""
    from scripts.vpto_head_prior import HeadPriorMixin
    from scripts.vpto_perf_picker import LazyPicker
    from scripts.vpto_perf_v3 import OfferMixinV3
    bases = fast.__bases__
    if len(bases) != 3 or bases[0] is not OfferMixinV3 or bases[2] is not LazyPicker:
        raise TypeError('the head beam wraps the fast (lazy picker) v3 planner')
    mixin = type('HeadBeam', (HeadBeamMixin, HeadPriorMixin), {})
    return type('HeadBeamVPTOv3', (mixin, OfferMixinV3, bases[1], _picker()), {})


@functools.lru_cache(maxsize=1)
def _picker():
    return _lazy_picker()


def scales():
    """(beam_scale, prior_scale) from the committed calibration receipt; raises when it is missing."""
    if PRIOR_SCALE is None or BEAM_SCALE is None:
        raise ValueError('the head-beam calibration constants are not set')
    return BEAM_SCALE, PRIOR_SCALE


def make_head_beam_planner(arg, rng, dtype=None, *, beam='head', prior='head-cal', record=False):
    """``vpto_perf_v3.make_fast_planner(arg, rng, dtype)`` (same build, float32 attestation and global kernel) with
    u158's roles given to the head as ``beam`` x ``prior``. Without u158 in either role it is never loaded."""
    if beam not in BEAMS or prior not in PRIORS:   # before any torch import: the refusal needs no torch
        raise ValueError(f'unknown head-beam arm {beam!r} x {prior!r}')
    import torch
    from scripts.vpto_head_prior import load_head
    from scripts.vpto_perf_v3 import make_fast_planner
    torch.set_num_threads(1)   # as hybrid_serving._model; the u158-free seat never runs it
    defer = beam != 'u158' and prior != 'u158'

    def build():
        return make_fast_planner(arg, rng) if dtype is None else make_fast_planner(arg, rng, dtype)

    if defer:
        with no_u158():
            bot = build()
        if not isinstance(bot.model, AbsentU158):
            raise ValueError('u158 loaded in the u158-free seat')
        bot.joint_sha256 = None
    else:
        bot = build()
    bot.__class__ = head_beam_class(type(bot))
    bot.beam_mode, bot.prior_mode = beam, prior
    if beam == 'head' or prior.startswith('head'):
        beam_scale, prior_scale = scales() if (beam == 'head' or prior == 'head-cal') else (1.0, 1.0)
        bot.search_head = load_head()
        bot.beam_scale = beam_scale
        bot.prior_scale = prior_scale if prior == 'head-cal' else 1.0
    if record:
        bot.hb_record = {}
    return bot


def traces(stem: str, seed: int, games: int, dtype: str, beam: str, prior: str) -> list[str]:
    """``vpto_perf_v3.traces`` for this seat itself (``openhex_arena.bind_tiles`` qualification)."""
    import random

    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    out = []
    for s in range(seed, seed + games):
        game = Game.new([f'value-swap-{i}' for i in range(4)], s)
        bots = [make_head_beam_planner(stem, random.Random(s * 17 + i + 1), dtype, beam=beam, prior=prior)
                for i in range(4)]
        digest = hashlib.sha256()
        while game.winner is None and game.turn < 1000:
            seat = game.current
            action = bots[seat].choose(Observation.for_policy(game, seat, bots[seat]), seat)
            digest.update(json.dumps([seat, action], sort_keys=True).encode())
            game.apply(seat, action)
        digest.update(json.dumps([game.winner, game.turn]).encode())
        out.append(digest.hexdigest())
    return out


def _seat(arm, *, client, color, seed, arg, counting=True):
    import random

    from tools.openhex.decide_counted import R14_POLICY, policy_seat
    beam, prior = ARMS[arm]
    make_head_beam_planner(arg, random.Random(0), beam=beam, prior=prior)   # fail closed at seat construction

    def factory(derived_seed):
        return make_head_beam_planner(arg, random.Random(derived_seed), beam=beam, prior=prior)

    return policy_seat(R14_POLICY, client=client, color=color, seed=seed, counting=counting, factory=factory)


def make_r20_head_full_cal_seat(*, client, color, seed, arg, counting: bool = True):
    """Arena plugin factory: the head in both roles (beam + calibrated prior); u158 never loaded."""
    return _seat('make_r20_head_full_cal_seat', client=client, color=color, seed=seed, arg=arg, counting=counting)


def make_r20_head_full_raw_seat(*, client, color, seed, arg, counting: bool = True):
    """Arena plugin factory: the head in both roles (beam + raw prior); u158 never loaded."""
    return _seat('make_r20_head_full_raw_seat', client=client, color=color, seed=seed, arg=arg, counting=counting)


def make_r20_head_noprior_seat(*, client, color, seed, arg, counting: bool = True):
    """Arena plugin factory: the head beam and no re-rank prior (value + bonuses only); u158 never loaded."""
    return _seat('make_r20_head_noprior_seat', client=client, color=color, seed=seed, arg=arg, counting=counting)


def make_r20_head_prior_cal_seat(*, client, color, seed, arg, counting: bool = True):
    """Arena plugin factory: the u158 beam with the calibrated head prior (#627's role, rescaled)."""
    return _seat('make_r20_head_prior_cal_seat', client=client, color=color, seed=seed, arg=arg, counting=counting)
