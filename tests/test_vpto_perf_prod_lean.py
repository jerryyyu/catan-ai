"""Offline native-only serving guardrails."""
from dataclasses import dataclass
import math
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import vpto_perf_prod_lean as lean


def test_no_torch_import():
    subprocess.run([sys.executable, '-c', 'import sys; import scripts.vpto_perf_prod_lean; '
                    'assert "torch" not in sys.modules'], cwd=Path(__file__).resolve().parents[1], check=True)


def test_release_guards():
    with pytest.raises(ValueError):
        lean.seat('planner_hybrid_205', 0)
    cls = lean._r14()
    from catan_ai.devcard_planner import DevCardMixin
    assert cls.D1 and cls.D2 and cls.__mro__[1:3] == (DevCardMixin, lean.LeanPlanner)


def test_rounded_tie():
    road = {'type': 'build_road'}
    rows = [([road], math.nextafter(0.01, 0), None), ([road, road], 0.01, None)]
    assert not lean.decisive(rows, 0.25)


@dataclass
class View:
    actions: list
    events: tuple = ()


def test_prior_deferred_until_second_pick_and_cleared(monkeypatch):
    from catan_ai.openhex_tuned import OpenHexTunedP1T12sPlanner
    planner = object.__new__(lean.LeanPlanner)
    planner.enabled = True
    planner.cfg = {'max_penalty': 0.25, 'prior_weight': 1., 'width': 2}
    reads = []
    planner.read_history = lambda: reads.append(True) or ('public',)
    road = {'type': 'build_road'}
    view = View([{'type': 'end_turn'}, road])

    def prior(context, moves):
        assert context.events == ('public',) and moves == view.actions
        return [-1., 0.]

    def pick(self, view, seat, fixed):
        assert self._beam_scores(view, [{'type': 'buy_development'}]) == [0.]
        assert self._argmax([([], 1., None), ([road], 0., None)])[0] == []
        assert self.prior_calls == 0
        close = [([], 1., None), ([road], 0.9, None)]
        assert self._argmax(close)[0] == [road]
        assert self._argmax(close)[0] == [road]
        raise RuntimeError('synthetic failure')

    planner._prior_scores = prior
    monkeypatch.setattr(OpenHexTunedP1T12sPlanner, '_pick', pick)
    with pytest.raises(RuntimeError, match='synthetic failure'):
        planner._pick(view, 0)
    assert reads == [True] and planner.prior_calls == 1
    assert planner._context is planner.prior is None
    assert planner._board_encoder.board is None
