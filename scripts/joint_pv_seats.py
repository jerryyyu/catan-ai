"""Arena seats for a joint policy + value checkpoint (``joint_pv``).

    plugin:scripts.joint_pv_seats:make_policy_seat:CKPT            the policy alone: its best legal move, no search
    plugin:scripts.joint_pv_seats:make_search_seat:CKPT[|OPTION..] Release 21's search on the checkpoint's networks

The search seat is Release 21 (``r20_closer_dc`` arm C: closer, leader denial, value discards, trade checks) with two
swaps: the policy half replaces u158 both as beam proposer and as the first-move prior, and the value half replaces
c01vm wherever that net scores (afterstates, offers, answers, discards, placement). ``prior=u158`` or ``value=c01vm``
keeps the release's own half; ``weight=W`` and ``cap=C`` change the prior's strength (release: 0.05 and 0.15).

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

STEM = 'checkpoints/value-c01vm'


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
        p, _ = jp.logits(self.net, [jp.input_row(view, world_of(view), self.made)])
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
        action = dict(opts[keys[pick]])
        if action['type'] == 'offer_trade':
            self.made.append(keys[pick] - jp.OFFER)
        return action


class JointPriorMixin:
    """In front of the fast v3 planner: the joint policy scores beam and root moves where u158 did."""

    joint_net = None

    def admission_identity(self):
        return {**super().admission_identity(), 'joint_policy': 'proposer+prior'}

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
        logits = self.tokens if root else None
        if logits is None:
            made = [k for k in map(_made_key, getattr(self, '_oh_made', [])
                                   if getattr(self, '_oh_turn', None) == view.turn else []) if k is not None]
            row = jp.input_row(view, self._joint_world(view), made)
            logits = jp.logits(self.joint_net, [row])[0][0]
            if root:
                self.tokens = logits
            self._joint_offers = sorted(jp.legal_offers(view, view.seat, made))
        out = [float(logits[jp.action_index(m, view.seat)]) if jp.action_index(m, view.seat) is not None else -20.0
               for m in moves]
        offers = [float(logits[i]) for i in self._joint_offers]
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
def value_net(path):
    """The checkpoint's value half on the native float32 v3 kernel (global-token forward), as the fast seat binds."""
    from scripts.vpto_perf_v3 import global_forward
    from tiles_value_v3 import TilesValueNetV3
    return global_forward(TilesValueNetV3.from_arrays(*jp.value_arrays(jp.load(path)), dtype='float32'))


def parse(arg):
    path, *rest = arg.split('|')
    opts = dict(prior='joint', value='joint', weight=None, cap=None)
    for item in rest:
        k, v = item.split('=')
        if k not in opts:
            raise ValueError(f'unknown joint seat option {item!r}')
        opts[k] = float(v) if k in ('weight', 'cap') else v
    return path, opts


def make_search_planner(arg, rng, dtype=None):
    from scripts.r20_closer_dc import make_closer_planner
    from scripts.vpto_trade_rules import rebind_choose
    path, opts = parse(arg)
    bot = make_closer_planner(STEM, rng, dtype, 'C')
    if opts['prior'] == 'joint':
        bot.__class__ = joint_class(type(bot))
        bot.joint_net = jp.load(path)
        rebind_choose(bot)
    if opts['value'] == 'joint':
        bot.net.inner = value_net(path)
    bot.cfg = {**bot.cfg, 'prior_weight': opts['weight'] or bot.cfg['prior_weight'],
               'max_penalty': opts['cap'] or bot.cfg['max_penalty']}
    return bot


def _seat(factory, *, client, color, seed):
    from tools.openhex.decide_counted import R14_POLICY, policy_seat
    return policy_seat(R14_POLICY, client=client, color=color, seed=seed, factory=factory)


def make_policy_seat(*, client, color, seed, arg):
    path, _, temperature = arg.partition('|t=')
    return _seat(lambda s: PolicyOnly(path, random.Random(s), float(temperature or 0)), client=client, color=color,
                 seed=seed)


def make_search_seat(*, client, color, seed, arg):
    return _seat(lambda s: make_search_planner(arg, random.Random(s)), client=client, color=color, seed=seed)
