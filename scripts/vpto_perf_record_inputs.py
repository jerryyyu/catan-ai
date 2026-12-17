"""Optional single-observation inference for the eager offline recorder."""
from functools import lru_cache

import torch

from catan_ai.unified_history import history_ids
from scripts.joint_inputs import BoardEncoder, joint_inputs
from scripts.joint_picker_speed import irrelevant
from scripts.joint_rank import screened_context
from scripts.vpto_perf_record import make_record_planner


class _Inputs(BoardEncoder):
    # Recompute all events, including hypothetical continuations and late rolls.
    history = staticmethod(history_ids)


@torch.inference_mode()
def _scores(model, view, moves, encoder, root):
    if not moves or model.training:
        raise ValueError('expected a nonempty inference menu')
    inputs = joint_inputs(view, candidates=moves, encoder=encoder)
    device = next(model.parameters()).device
    graph = torch.from_numpy(inputs['graph']).unsqueeze(0).to(device)
    history = torch.tensor([inputs['history']], dtype=torch.long, device=device)
    actions = torch.tensor([inputs['actions']], dtype=torch.long, device=device)
    legal = torch.ones(actions.shape[:2], dtype=torch.bool, device=device)
    if (root and root['model'] is model and torch.equal(root['graph'], graph)
            and torch.equal(root['history'], history)):
        tokens = root['tokens']
    else:
        tokens = model.encode(graph, history)
        if root is not None and not root:
            root.update(model=model, graph=graph, history=history, tokens=tokens)
    return model.policy_logits(tokens, actions, legal).log_softmax(-1)[0].tolist()


class _Single:
    def _prior_scores(self, context, moves):
        if self._record_root is None or not moves:
            return super()._prior_scores(context, moves)
        return _scores(self.model, screened_context(context), moves, self._inputs, self._record_root)

    def _beam_scores(self, obs, moves):
        if self._record_root is None or not moves:
            return super()._beam_scores(obs, moves)
        if irrelevant(moves, self.cfg['width']):
            return [0.] * len(moves)
        return _scores(self.model, screened_context(obs), moves, self._inputs, self._record_root)


@lru_cache(maxsize=8)
def _compose(base):
    return type('SingleRecordV3', (_Single, base), {})


def make_single_planner(arg, rng, *, build_dir):
    """One instance per game and seat. Preserve all recording hooks and full priors."""
    bot = make_record_planner(arg, rng, build_dir=build_dir)
    bot.__class__ = _compose(type(bot))
    bot._inputs = _Inputs()
    return bot
