"""Matched deterministic shortlist ablation inside the incumbent P1+E+T picker."""

import torch

from .openhex_tuned import OpenHexTunedP1Planner
from .pv_search import _replay, served_sequences
from .unified_graph import DETERMINISTIC_PLAN_ACTIONS, decision_inputs
from .unified_t13_policy import PROPOSAL_BUDGET, _deterministic, _key, load_model, model_identity


GRAPH_SHA256 = '7cbce88c3fbd8e4356adf2ee7354c2bc32f2afcbb5fa1de064988e067a0d41b4'


class T13ShortlistPlanner(OpenHexTunedP1Planner):
    E = T = True
    A = False

    def __init__(self, graph, rng):
        super().__init__(rng)
        torch.set_num_threads(1)
        self.proposal_model = None
        if graph:
            pin = self._graph_identity()
            self.proposal_model = load_model(pin['path'], pin['sha256'], 'graph', pin['declaration_sha256'])

    @staticmethod
    def _graph_identity():
        pin = model_identity('graph')
        if pin['sha256'] != GRAPH_SHA256:
            raise ValueError('shortlist DEV requires the frozen T13 graph checkpoint')
        return pin

    def admission_identity(self):
        return {**super().admission_identity(), 'shortlist_budget': PROPOSAL_BUDGET,
                'shortlist_graph': self._graph_identity() if self.proposal_model is not None else None}

    @torch.inference_mode()
    def _graph_rank(self, view, actions):
        visible = decision_inputs(view, view.events)
        context = self.proposal_model.encode(torch.tensor([visible['graph']], dtype=torch.float32),
                                             torch.tensor([visible['history']]))
        by_key = {_key(action): features for action, features in zip(view.actions, visible['actions'])}
        if actions.keys() - by_key.keys():
            raise ValueError('shortlist starts must be present in the encoded legal actions')
        encoded = torch.tensor([[by_key[key] for key in actions]])
        scores = self.proposal_model.policy_logits(context, encoded, torch.ones(encoded.shape[:2], dtype=torch.bool))[0]
        return sorted(actions, key=dict(zip(actions, scores.tolist())).__getitem__, reverse=True)

    def _openhex_sequences(self, view, seat):
        rows = served_sequences(self, view, seat)
        actions = {_key(action): action for action in view.legal_actions(seat)
                   if action['type'] in DETERMINISTIC_PLAN_ACTIONS}
        if not actions:
            return [[]] + [seq for _, seq in rows[:self.K]]

        continuations = {_key(seq[0]): seq for _, seq in rows if _deterministic(seq) and _key(seq[0]) in actions}
        plans = {**continuations}
        plans.update((key, [action]) for key, action in actions.items() if key not in plans)
        common = [[]] + [seq for _, seq in rows[:self.K] if not _deterministic(seq)]
        world = self._world(view)
        winners = []
        for key, plan in plans.items():
            for seq in (plan[:1], plan):
                result = _replay(world.clone(), seat, seq)
                if result is not None and result[0].winner == seat:
                    winners.append((key, seq))
                    break
        for key, seq in winners:
            common.append(seq)
            del plans[key]

        ranked = self._graph_rank(view, plans) if self.proposal_model is not None and plans else list(plans)
        selected = set(ranked[:PROPOSAL_BUDGET])
        # Stable scorer order when the same plans are selected.
        return common + [plan for key, plan in plans.items() if key in selected]
