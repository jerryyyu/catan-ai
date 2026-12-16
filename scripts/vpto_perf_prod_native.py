"""Opt-in local latency comparison. Retain the serving model for the normal fallback path."""
from functools import lru_cache


class NativeScoring:
    def scores(self, view, moves, root):
        from scripts.joint_rank import screened_context
        from tools.openhex.u158_accel import model_scores
        if self.context is None or self.encoder is None:
            raise RuntimeError('native scores outside the lazy picker')
        values = model_scores(self.joint_native, screened_context(view), moves, encoder=self.encoder)
        self.native_calls += 1
        return values


@lru_cache(maxsize=4)
def compose(cls):
    from scripts.vpto_perf_picker import LazyPicker
    if cls.scores is not LazyPicker.scores:
        raise ValueError('unexpected score implementation')
    return type('NativeLazySeat', (NativeScoring, cls), {})


def attach(bot):
    from tools.openhex.u158_accel import AccelJointModel, RELEASES
    cls = compose(type(bot))
    key = next((k for k, (_, digest, _) in RELEASES.items() if digest == bot.joint_sha256), None)
    if key is None:
        raise ValueError('unknown joint digest')
    model = AccelJointModel.from_release(key)
    if model.digest != bot.joint_sha256 or not model.has_accelerate:
        raise ValueError('wrong native model')
    bot.joint_native = model
    bot.native_calls = 0
    bot.__class__ = cls
