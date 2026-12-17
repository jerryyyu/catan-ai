"""Offline R13 only. Reuse the engine's legal list across clones of one counted root."""
from types import FunctionType
from weakref import ref

from catan_ai import openhex_tuned as oh
from catan_ai.pv_search import _replay
from scripts.vpto_perf_prod_lean import LeanPlanner


def _siblings(verify, counts):
    # One closure per _score_sequences invocation. Its only inputs are fresh
    # clones of base_world (or base_world itself for the empty sequence).
    legal = None

    def replay(world, seat, seq):
        nonlocal legal
        if not seq or seq[0]['type'] == 'buy_development':
            return _replay(world, seat, seq)
        if legal is None:
            legal = world.legal_actions(seat)
            counts[0] += 1
        else:
            counts[1] += 1
            if verify and legal != world.legal_actions(seat):
                raise RuntimeError('different sibling legality')
        if seq[0] not in legal:
            return None
        world.apply_trusted(seat, seq[0])
        # Descendant legality and hidden deck purchase handling stay stock.
        return _replay(world, seat, seq[1:]) if len(seq) > 1 else (world, False)

    return replay


def install(bot, *, verify=False):
    """Bind only this private bot. Never replace the module-level replay hook."""
    score = oh.OpenHexTunedPlanner._score_sequences
    if (type(bot) is not LeanPlanner or '_score_sequences' in vars(bot)
            or bot._score_sequences.__func__ is not score or oh._replay is not _replay):
        raise ValueError('expected a fresh R13 LeanPlanner')
    counts = [0, 0]

    # A bound method on the instance would retain its native model until cyclic GC.
    owner = ref(bot)

    def scoped(view, seat, seqs, base_world=None):
        self = owner()
        if self is None:
            raise ReferenceError("released planner")
        if len(seqs) <= 1:
            return score(self, view, seat, seqs, base_world)
        # Keep the original scoring code, current race hook and model calls.
        # No shared mutable cache, including during nested scoring.
        local = FunctionType(score.__code__, dict(score.__globals__, _replay=_siblings(verify, counts)))
        return local(self, view, seat, seqs, base_world)

    bot._score_sequences = scoped
    return counts
