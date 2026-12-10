"""Hybrid arena opponent: the daddy-o clone's top-k candidates re-ranked by T9's value (a 1-step lookahead).

Per decision the clone (``tools/openhex/clone.py``) builds and scores its candidates exactly as it does when it
plays. Then:

* afterstate decisions (``AFTER_DECISIONS``: setup settlement and road, roll, actions, free roads, robber): if
  the clone's argmax is an afterstate candidate, the hybrid takes the ``K`` best afterstate candidates by clone
  score (ties to enumeration order) and plays the one whose afterstate T9's value net (the pinned
  ``checkpoints/value_tiles_va_t9``, ``clone.load_t9``) rates highest, ties to the better clone score. Every
  afterstate is the clone's: encoder-v2 features of the position after the candidate on the served planner's
  card-counted world (``UnifiedPlanner._world``), a development purchase as the deck-prior mixture of its card
  variants (``pv_search``'s purchase encoding), ``end_turn``/``roll`` as the position itself. A candidate that
  wins immediately is played first.
* offers: when the clone's argmax in the actions phase is a trade proposal, the hybrid proposes it (the clone's
  offer head, scored jointly with the afterstates, decides whether and what to offer).
* steal, discard, trade responses and settling our own offers: the clone's heads, unchanged.

The value net only ever sees the clone's candidate rows, which are built from the seat's filtered view through
the ladder bridge (``reconstruct``), so the hybrid reads nothing but its client.

Plugin (``tools/openhex/arena.py`` contract): ``plugin:tools.openhex.hybrid:make[:<clone checkpoint stem>]``;
the stem defaults to ``DEFAULT_STEM`` (``runs/openhex-clone-v1/daddy-o/clone``, local, never committed).
"""
from __future__ import annotations

from pathlib import Path

from . import clone

K = 4
DEFAULT_STEM = 'runs/openhex-clone-v1/daddy-o/clone'
AFTER_DECISIONS = ('setup_settlement', 'setup_road', 'roll', 'actions', 'free_roads', 'robber')
WIN_FLAG = 12   # clone 'after' feature index of the immediate-win flag


class HybridPolicy(clone.ClonePolicy):
    """``ClonePolicy`` whose afterstate choices are the T9-best of the clone's top ``k``."""

    def __init__(self, model, featurizer=None, seed: int = 0, k: int = K):
        super().__init__(model, featurizer, seed)
        if k < 1:
            raise clone.CloneError('k must be >= 1')
        self.k = k
        self.stats.update({'reranked': 0, 'overrides': 0, 'immediate_wins': 0})

    def pick(self, decision, obs, seat, **kw) -> clone.Candidate:
        cands = self.feat.build(decision, obs, seat, **kw)
        if not cands:
            raise clone.CloneError(f'no candidates for {decision}')
        self.stats['decisions'] += 1
        scores = self.model.scores(cands)
        best = clone.argmax(scores)
        if decision not in AFTER_DECISIONS or cands[best].head != 'after':
            return cands[best]
        return cands[self.rerank(cands, scores)]

    def rerank(self, cands, scores) -> int:
        after = [i for i, c in enumerate(cands) if c.head == 'after']
        wins = [i for i in after if cands[i].f[WIN_FLAG]]
        if wins:
            self.stats['immediate_wins'] += 1
            return max(wins, key=lambda i: (scores[i], -i))
        top = sorted(after, key=lambda i: (-scores[i], i))[:self.k]
        if len(top) == 1:
            return top[0]
        values = [float(v) for v in self.feat.t9.logits([cands[i].x for i in top])]
        self.stats['reranked'] += 1
        choice = top[clone.argmax(values)]   # ties: the first, i.e. the better clone score
        if choice != top[0]:
            self.stats['overrides'] += 1
        return choice


def make(client=None, color=None, seed=0, arg=None):
    """Arena plugin factory: ``plugin:tools.openhex.hybrid:make[:<clone checkpoint stem>]``."""
    from .arena import _recording_bridge
    stem = Path(arg or DEFAULT_STEM)
    stem = stem if stem.is_absolute() else clone.ROOT / stem
    model = clone.load_model(stem)
    featurizer = clone.Featurizer()
    bridge = _recording_bridge()(f'hybrid:{model.name}:k{K}', seed=seed,
                                 factory=lambda s: HybridPolicy(model, featurizer, s, K))
    return clone._driver_class()(client, bridge, f'hybrid-{color}-{seed}')


__all__ = ['AFTER_DECISIONS', 'DEFAULT_STEM', 'HybridPolicy', 'K', 'make']
