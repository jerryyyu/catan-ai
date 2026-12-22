"""Arena seats for a joint policy + value checkpoint (``joint_pv``), admitted by ``scripts/openhex_arena.py``.

    plugin:scripts.joint_pv_seats:make_policy_seat:STEM   the policy alone: its best legal move, no search
    plugin:scripts.joint_pv_seats:make_search_seat:STEM   Release 21's search on the checkpoint's two networks
    plugin:scripts.joint_pv_seats:make_search_c01vm_seat:STEM   the same with c01vm kept as the value
    plugin:scripts.joint_pv_seats:make_search_served_seat:STEM  the release's search and value net (the one the policy
        artifact names as ``served``), with the policy in u158's two roles

The search seat is Release 21 (``r20_closer_dc`` arm C: closer, leader denial, value discards, trade checks) with two
swaps: the policy half replaces u158 both as beam proposer and as the first-move prior (weight 0.05, cap 0.15, width 4
and depth 5 as released), and the value half replaces c01vm wherever that net scores (afterstates, offers, answers,
discards, placement). ``STEM`` is a ``joint_pv_export`` artifact; its npz is checked against its metadata on load.

Both seats see the counted bridge's filtered view and nothing else.
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import joint_pv as jp  # noqa: E402

STEM = 'checkpoints/value-c01vm'   # Release 21's value net, whose slot the value half takes
FACTORIES = {'make_policy_seat': 'policy', 'make_search_seat': 'search',
             'make_search_c01vm_seat': 'search-c01vm', 'make_search_served_seat': 'search-served'}


def world_of(view):
    """The planner's card-counted projection of ``view`` (public history estimates of the other hands)."""
    from catan_ai.unified_planner import UnifiedPlanner
    return UnifiedPlanner._world(None, view)


class PolicyOnly:
    """The policy half played directly. ``temperature`` 0 takes the best legal action."""

    needs_history = True

    def __init__(self, path, rng, temperature=0.0):
        self.net, self.rng, self.temperature = jp.load(path), rng, temperature
        self.turn, self.made = None, []

    def scored(self, view, seat):
        if view.turn != self.turn:
            self.turn, self.made = view.turn, []
        opts = jp.options(view, seat, self.made)
        if len(opts) == 1:
            return opts, [0.0]
        self.row = jp.input_row(view, world_of(view), self.made)
        p, _ = jp.logits(self.net, [self.row])
        return opts, jp.log_softmax([float(p[0, i]) for i in opts])

    def choose(self, view, seat):
        opts, logp = self.scored(view, seat)
        keys = list(opts)
        if self.temperature and len(keys) > 1:
            peak = max(logp)
            pick = self.rng.choices(range(len(keys)), [2.718281828459045 ** ((v - peak) / self.temperature)
                                                       for v in logp])[0]
        else:
            pick = max(range(len(keys)), key=logp.__getitem__)
        self.picked = keys[pick]
        action = dict(opts[self.picked])
        if action['type'] == 'offer_trade':
            self.made.append(self.picked - jp.OFFER)
        return action


class JointPriorMixin:
    """In front of the fast v3 planner: the joint policy scores beam and root moves where u158 did."""

    joint_net = None

    def admission_identity(self):
        return {**super().admission_identity(), 'joint_policy': 'proposer+prior'}

    def _extend(self, view, base):
        out = super()._extend(view, base)
        self._joint_new = [p for p in out if p not in base]
        return out

    def _pick(self, view, seat, fixed=True):
        """The release's pick; ``joint_stats`` counts plans only the policy proposed, and picks among them."""
        self._joint_new = []
        pick = super()._pick(view, seat, fixed)
        stats = self.__dict__.setdefault('joint_stats', {'picks': 0, 'proposed': 0, 'picked_proposed': 0})
        stats['picks'] += 1
        stats['proposed'] += len(self._joint_new)
        stats['picked_proposed'] += bool(pick) and pick in self._joint_new
        return pick

    def _joint_world(self, view):
        """The root decision's counted world; at a beam step its opponents' hands stand (our own plan moves no card
        of theirs, and the step's synthetic events carry no counts)."""
        from catan_ai.tactical import public_projection
        root = self.context
        if getattr(self, '_joint_root', (None,))[0] is not root:
            self._joint_root = root, self._world(root)
        world = self._joint_root[1]
        if view is root:
            return world
        child = public_projection(view)
        for s, player in enumerate(child.players):
            if s != view.seat:
                player.resources = world.players[s].resources
        return child

    def scores(self, view, moves, root):
        """Log probabilities over ``moves``. The root's logits and its own offers are cached together: beam steps are
        scored between the root's two uses and must not change it (Codex on #648)."""
        cached = self.tokens if root else None
        if cached is None:
            made = [k for k in map(_made_key, getattr(self, '_oh_made', [])
                                   if getattr(self, '_oh_turn', None) == view.turn else []) if k is not None]
            row = jp.input_row(view, self._joint_world(view), made)
            cached = jp.logits(self.joint_net, [row])[0][0], tuple(sorted(jp.legal_offers(view, view.seat, made)))
            if root:
                self.tokens = cached
        logits, legal = cached
        out = [float(logits[jp.action_index(m, view.seat)]) if jp.action_index(m, view.seat) is not None else -20.0
               for m in moves]
        offers = [float(logits[i]) for i in legal]
        if offers:   # the search offers when its plan is to end the turn: the policy's offer mass is end-turn mass
            for j, m in enumerate(moves):
                if m['type'] == 'end_turn':
                    out[j] = jp.log_sum_exp([out[j], *offers])
        return jp.log_softmax(out)


def _made_key(key):
    give, receive = json.loads(key)
    return jp.offer_key(give, receive)


@lru_cache(maxsize=8)
def joint_class(base):
    from scripts.vpto_perf_picker import LazyPicker
    if not issubclass(base, LazyPicker):
        raise TypeError('the joint policy replaces the lazy picker\'s prior')
    return type('Joint' + base.__name__, (JointPriorMixin, base), {})


@lru_cache(maxsize=4)
def value_net(stem, dtype='float32'):
    """The checkpoint's value half: float32 on the native v3 kernel (global-token forward) as the fast seat binds it,
    or float64 NumPy (the arena's matched control)."""
    from scripts.vpto_perf_v3 import global_forward
    from tiles_value_v3 import TilesValueNetV3
    net = TilesValueNetV3.from_arrays(*jp.value_arrays(jp.load(stem)), dtype=dtype)
    return global_forward(net) if dtype == 'float32' else net


def make_search_planner(stem, rng, dtype=None, joint_value=True, value=STEM):
    """``dtype`` as ``r20_closer_dc.make_closer_planner``: None is an arena seat (float32, attested)."""
    from catan_ai.arena_tiles import attest
    from scripts.r20_closer_dc import make_closer_planner
    from scripts.vpto_trade_rules import rebind_choose
    bot = make_closer_planner(value, rng, dtype, 'C')
    bot.__class__ = joint_class(type(bot))
    bot.joint_net = jp.load(stem)
    bot.joint_identity = {**identity(stem), 'value': 'joint' if joint_value else value}
    rebind_choose(bot)
    if joint_value:
        bot.net.inner = value_net(stem, dtype or 'float32')
    return bot if dtype else attest(bot)


def identity(stem) -> dict:
    """What a joint seat ran: the artifact, its action space and the policy half's kernel."""
    import torch
    return {'npz_sha256': jp.artifact_sha256(stem), 'actions': jp.N_ACTIONS, 'policy_kernel': 'torch-cpu-float32',
            'torch': torch.__version__}


def make_planner(kind, stem, rng, dtype=None):
    if kind == 'search-served':
        served = jp.served_stem(stem)
        if served is None:
            raise ValueError(f'{stem} names no served value net')
        return make_search_planner(stem, rng, dtype, joint_value=False, value=served)
    if kind.startswith('search'):
        return make_search_planner(stem, rng, dtype, joint_value=kind == 'search')
    bot = PolicyOnly(stem, rng)
    bot.joint_identity = identity(stem)
    return bot


def traces(kind, stem, seed, games, dtype):
    """Per-game action-trace sha256 of seeded native self-play of four of this seat (``openhex_arena.bind_tiles``).
    The policy seat has one kernel, so its two traces check that it replays exactly."""
    import hashlib

    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    out = []
    for s in range(seed, seed + games):
        game = Game.new([f'value-swap-{i}' for i in range(4)], s)
        bots = [make_planner(kind, stem, random.Random(s * 17 + i + 1), dtype) for i in range(4)]
        digest = hashlib.sha256()
        while game.winner is None and game.turn < 1000:
            seat = game.current
            action = bots[seat].choose(Observation.for_policy(game, seat, bots[seat]), seat)
            digest.update(json.dumps([seat, action], sort_keys=True).encode())
            game.apply(seat, action)
        digest.update(json.dumps([game.winner, game.turn]).encode())
        out.append(digest.hexdigest())
    return out


def _seat(kind, *, client, color, seed, arg):
    from tools.openhex.decide_counted import R14_POLICY, policy_seat
    make_planner(kind, arg, random.Random(0))   # fail closed at seat construction
    return policy_seat(R14_POLICY, client=client, color=color, seed=seed,
                       factory=lambda s: make_planner(kind, arg, random.Random(s)))


def make_policy_seat(*, client, color, seed, arg):
    return _seat('policy', client=client, color=color, seed=seed, arg=arg)


def make_search_seat(*, client, color, seed, arg):
    return _seat('search', client=client, color=color, seed=seed, arg=arg)


def make_search_c01vm_seat(*, client, color, seed, arg):
    return _seat('search-c01vm', client=client, color=color, seed=seed, arg=arg)


def make_search_served_seat(*, client, color, seed, arg):
    return _seat('search-served', client=client, color=color, seed=seed, arg=arg)
