"""Offline only. Retain the torch planner and replace just its lazy scoring calls."""
from functools import lru_cache

from scripts import vpto_perf_query as query
from scripts.vpto_perf_picker import LazyPicker, screened_context


class NativeScores:
    def scores(self, view, moves, root):
        if self.context is None or self.encoder is None:
            raise ValueError('native scoring outside lazy picker')
        from tools.openhex import u158_accel as native
        result = native.model_scores(self.joint_engine, screened_context(view), moves, encoder=self.encoder)
        self.native_score_calls += 1
        return result

    def admission_identity(self):
        return dict(super().admission_identity(), lazy_backend='u158-accelerate-f32',
                    lazy_binary=self.joint_engine.receipt['binary_sha256'])


@lru_cache(maxsize=8)
def _compose(cls):
    if cls.scores is not LazyPicker.scores:
        raise ValueError('unexpected scoring path')
    return type('NativeLazy', (NativeScores, cls), {})


def planner(role, seed):
    from tools.openhex import u158_accel as native
    bot = query.planner(role, seed, False)
    release = next((name for name, (_, sha, _) in native.RELEASES.items() if sha == bot.joint_sha256), None)
    if release is None:
        raise ValueError('unknown joint model')
    engine = native.AccelJointModel.from_release(release)
    if not engine.has_accelerate or engine.digest != bot.joint_sha256:
        raise ValueError('unqualified native model')
    bot.joint_engine = engine
    bot.native_score_calls = 0
    bot.__class__ = _compose(type(bot))
    return bot


def vpto(*, client, color, seed, arg):
    if arg != query.stack.STEM:
        raise ValueError('unexpected checkpoint')

    def factory(derived_seed):
        return planner('vpto', derived_seed)

    factory(0)
    return query.stack.policy_seat(query.stack.R14_POLICY, client=client, color=color, seed=seed,
                                   counting=True, factory=factory)
