"""Opt-in private offline seats. Insert root reuse *below* the D1+D2 split."""
from types import FunctionType

from catan_ai.devcard_planner import DevCardMixin
from scripts.vpto_perf_prod_root import _replay, _siblings, oh


class _SharedRoot(oh.OpenHexTunedPlanner):
    def _score_sequences(self, view, seat, seqs, base_world=None):
        score = oh.OpenHexTunedPlanner._score_sequences
        if len(seqs) <= 1:
            return score(self, view, seat, seqs, base_world)
        hook = _siblings(self._root_verify, self._root_counts)
        local = FunctionType(score.__code__, dict(score.__globals__, _replay=hook))
        return local(self, view, seat, seqs, base_world)


def install(bot, *, verify=False):
    """Keep existing mixins in place. Reject any other scoring chain."""
    old = type(bot)
    if (not isinstance(bot, DevCardMixin) or not bot.D1 or not bot.D2
            or '_score_sequences' in vars(bot) or oh._replay is not _replay
            or isinstance(bot, _SharedRoot)):
        raise ValueError('expected a fresh D1+D2 planner')
    cls = type('RootProbe', (old, _SharedRoot), {})
    scorers = [c for c in cls.__mro__ if '_score_sequences' in vars(c)]
    if (scorers != [DevCardMixin, _SharedRoot, oh.OpenHexTunedPlanner]
            or tuple(c for c in cls.__mro__[1:] if c is not _SharedRoot) != old.__mro__):
        raise ValueError('unexpected scorer order')
    bot.__class__ = cls
    bot._root_verify = verify
    bot._root_counts = [0, 0]
    return bot._root_counts
