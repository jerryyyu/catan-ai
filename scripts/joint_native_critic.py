"""Research-only native Hybrid158 scorer. No changes to the serving registry."""
from dataclasses import replace
from functools import lru_cache
import random

from catan_ai import hybrid_serving as serving
from scripts import joint_polished as polished
from scripts.artifact_guard import sha256
from scripts.joint_rank import ServingPlanner, first

# Exact exported artifacts of the #305 screen, including the #304 fit receipt.
META = '26f9a5d6b03171bbedf2a5fdf0afbdd2fdfc1c48f5468a9f54e7ee583a0a1ad3'
WEIGHTS = 'dc9dfe30f3017aca1278b94576a6a374c8710829705548fe1bbea134e59594b9'


@lru_cache(maxsize=1)
def critic():
    if sha256(polished.STEM+'.meta.json') != META or sha256(polished.STEM+'.npz') != WEIGHTS:
        raise ValueError('unverified value polish')
    # Load after verifying the files, even if a different experiment populated the cache.
    polished.value_model.cache_clear()
    return polished.value_model()


class NativeCritic(ServingPlanner):
    """Keep the release policy, native observations and card counting in both arms."""

    def __init__(self, seed, *, use_polish, audit=None):
        planner, model, digest = serving.resolve(serving.PRIMARY)
        if planner is not ServingPlanner:
            raise ValueError('native control changed')
        super().__init__(random.Random(seed), model, serving.PICKER.copy(), None)
        self.joint_sha256 = digest
        self.use_polish = use_polish
        self.audit = audit
        self.calls = 0

    def _score_sequences(self, view, seat, seqs, base_world=None):
        if self.prior is None or base_world is None:
            return super()._score_sequences(view, seat, seqs, base_world)
        if view.seat != seat or not view.events or view.setup_index != 8:
            raise ValueError('expected native acting-seat history after setup')
        self.calls += 1
        control = candidate = None
        if not self.use_polish or self.audit is not None:
            control = super()._score_sequences(view, seat, seqs, base_world)
        if self.use_polish or self.audit is not None:
            candidate = polished.score(critic(), view, seqs, base_world, view.events)
        if self.audit is not None:
            # Counterfactual feature only. Never feed this view to the policy or the engine.
            zero = polished.score(critic(), replace(view, setup_index=0), seqs, base_world, view.events)
            arms = (control, candidate, zero)
            paths = [[s for s, _, _ in arm] for arm in arms]
            if not paths[0] == paths[1] == paths[2]:
                raise ValueError('unmatched legal plans')
            # Raw critic ranks, before either prior penalties or road adjustments.
            picks = tuple(max(range(len(arm)), key=lambda i: arm[i][1]) for arm in arms)
            self.audit.append((picks, tuple(first(paths[0][i]) for i in picks)))
        return candidate if self.use_polish else control
