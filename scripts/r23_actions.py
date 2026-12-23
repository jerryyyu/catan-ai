"""Release 22 with two value nets: c02v for whole plans, as today, and an every-action net for offers and replies.

    plugin:scripts.r20_closer_dc:make_r23_actions_seat:checkpoints/value-c02v          arm D: ``trades``
    plugin:scripts.r20_closer_dc:make_r23_actions_robber_seat:checkpoints/value-c02v   arm E: ``trades`` and ``robber``

The every-action net (``MIDDLE``, from ``td_actions``) reads positions inside turns better than c02v and ends of turns
slightly worse (#662), so it scores only decisions taken inside a turn, each row at its true moment (``turn_phase``):

    our offers          our rows ACT, a recipient's rows WAIT
    replies             our rows WAIT, the proposer's rows ACT

Plan search, discards, placement and every rule stay on c02v, unchanged. The two nets' values never meet in one
comparison: an offer or a reply is judged against "no trade" scored in the same block by the same net, and an offer is
only looked for once plan search has chosen to end the turn, a fixed order that compares no values.

``robber``: after a 7 (not a knight plan the search is following), every legal hex and victim is scored by the same net:
our P(win) with the robber there and one card taken, averaged over the victim's counted hand; our rows ACT. Highest wins;
ties keep the lower hex, then the lower victim. Release 22 uses its hand-written position score, ours minus a share of
the strongest rival's. Leader denial stays: while some rival is a threat (``r20_closer_dc.threat``), only choices that
block or rob a threat are considered, if there are any. #466 tried a value-net robber on Release 16 with another rule
(ours minus the best rival's P(win)) and rows posed as the end of a turn: -0.12 pp, lower bound -1.21.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.turn_phase import ACT, WAIT, posed_net_class  # noqa: E402

IDENTITY = 'r23-two-nets-v1'
MIDDLE = 'checkpoints/value-c02m'
# npz and meta sha256 of the every-action net; it is no full value net, so it is not in value_swap_seat.PINS_V3
MIDDLE_PINS = ('1591cc83fd8748b49a37c0a12b3daaef5d59dd8d6f8e7694e08909a32cd87416',
               '57dbf33a5c45c6e57d69de35bb3c66e65f1a8d117ed4c08951125684affb603b')


@lru_cache(maxsize=4)
def middle_net(dtype):
    """The pinned every-action net at ``dtype``, on the same kernel as the seat's own net."""
    import hashlib
    from scripts.vpto_perf_v3 import global_forward
    from tiles_value_v3 import TilesValueNetV3
    npz, meta = ((ROOT / f'{MIDDLE}.{kind}').read_bytes() for kind in ('npz', 'meta.json'))
    if (hashlib.sha256(npz).hexdigest(), hashlib.sha256(meta).hexdigest()) != MIDDLE_PINS:
        raise ValueError(f'{MIDDLE}: not the pinned every-action net')
    net = TilesValueNetV3(str(ROOT / MIDDLE), dtype=dtype, _meta_bytes=meta, _npz_bytes=npz)
    return global_forward(net) if dtype == 'float32' else net


def robber_options(planner, view, seat):
    """[(hex, victim or None, [(weight, world)])] for a robber or steal decision, on the counted world."""
    from scripts.value_heuristics_r16 import _steal_worlds
    world = planner._world(view)
    steals = sorted({a['victim'] for a in view.actions if a['type'] == 'steal'})
    if steals:
        return [(world.robber_tile, v, _steal_worlds(world, seat, v)) for v in steals]
    out = []
    for tile in sorted({a['tile'] for a in view.actions if a['type'] == 'move_robber'}):
        moved = world.clone()
        moved.robber_tile = tile
        victims = planner._victims(moved, seat, tile)
        out += [(tile, v, _steal_worlds(moved, seat, v)) for v in victims] or [(tile, None, [(1., moved)])]
    return out


def denying(view, options, threats):
    """The options that rob a threat or stand on its production; all of them when none does."""
    if not threats:
        return options
    owner = {v: s for s, p in enumerate(view.players) for v in (*p.settlements, *p.cities)}
    hit = [o for o in options if o[1] in threats
           or any(owner.get(v) in threats for v in view.board.tiles[o[0]].vertices)]
    return hit or options


def robber_action(planner, view, seat, threats):
    from scripts.value_heuristics_r16 import probs
    options = denying(view, robber_options(planner, view, seat), threats)
    with planner.net.posing({seat: ACT}):
        p = iter(probs(planner, [(w, seat) for _, _, worlds in options for _, w in worlds]))
    scores = [sum(weight * next(p) for weight, _ in worlds) for _, _, worlds in options]
    tile, victim, _ = options[max(range(len(options)), key=lambda i: (scores[i], -i))]
    if any(a['type'] == 'steal' for a in view.actions):
        return next(dict(a) for a in view.actions if a['type'] == 'steal' and a['victim'] == victim)
    return next(dict(a) for a in view.actions if a['type'] == 'move_robber' and a['tile'] == tile)


class ActionsMixin:
    """In front of Release 22's planner class; ``ACTIONS`` empty is Release 22 move for move."""

    ACTIONS: frozenset = frozenset()

    def admission_identity(self):
        return {**super().admission_identity(), 'actions': f'{IDENTITY}: {"+".join(sorted(self.ACTIONS)) or "off"}, {MIDDLE} {MIDDLE_PINS[0][:16]}'}

    def middle_identity(self):
        """The every-action net as it is loaded: weights, precision and kernel. Sealed at admission."""
        from catan_ai.arena_tiles import identity
        from types import SimpleNamespace
        ran = identity(SimpleNamespace(net=self.net.middle))
        return {'npz_sha256': self.net.middle.meta['npz_sha256'], 'dtype': ran['tiles_dtype'], 'kernel': ran['tiles_kernel']}

    def ranked_offers(self, view, seat):
        if 'trades' not in self.ACTIONS:
            return super().ranked_offers(view, seat)
        with self.net.posing({s: ACT if s == seat else WAIT for s in range(4)}):
            return super().ranked_offers(view, seat)

    def choose(self, view, seat):
        if 'trades' in self.ACTIONS and view.phase == 'trade_response' and view.trade_offer is not None:
            with self.net.posing({seat: WAIT, view.trade_offer['owner']: ACT}):
                return super().choose(view, seat)
        followed = self.dev_stats['d2_followed']
        action = super().choose(view, seat)
        if ('robber' in self.ACTIONS and action['type'] in ('move_robber', 'steal') and view.rolled == 7
                and self.dev_stats['d2_followed'] == followed):
            from scripts.r20_closer_dc import threats
            new = robber_action(self, view, seat, threats(view, seat))
            self.actions_stats['robber'] += 1
            self.actions_stats['robber_changed'] += new != action
            return new
        return action


@lru_cache(maxsize=16)
def actions_class(base, flags):
    return type(f'Actions_{"_".join(flags)}_{base.__name__}', (ActionsMixin, base), {'ACTIONS': frozenset(flags)})


def attach(bot, flags, attested=False):
    """Recompose a built arm C planner in place (``r20_closer_dc.make_closer_planner``)."""
    from scripts.vpto_trade_rules import rebind_choose
    bot.net.__class__ = posed_net_class(type(bot.net))
    bot.net.middle = middle_net(bot.net.dtype_name)
    bot.__class__ = actions_class(type(bot), tuple(flags))
    bot.actions_stats = {'robber': 0, 'robber_changed': 0}
    ran = bot.middle_identity()
    if attested and (ran['dtype'], ran['kernel']) != ('float32', 'accelerate'):
        raise ValueError(f'declared float32 Accelerate, but the every-action net runs {ran}')
    return rebind_choose(bot)
