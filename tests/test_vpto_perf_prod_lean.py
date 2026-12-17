"""Offline native-only serving guardrails."""
from dataclasses import dataclass
import math
import os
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


def test_rank_parity():
    pytest.importorskip('torch')
    from scripts import joint_rank
    road = {'type': 'build_road'}
    moves = [road, {'type': 'end_turn'}]
    scored = [([], 0.9, None), ([road], 1., None), ([road, road], 0.8, None)]
    for scores in ([0., -1.], [-20., 0.], [0., 0.]):
        assert lean._adjust(scored, moves, scores, lean.PICKER) == joint_rank.adjust(
            scored, moves, scores, lean.PICKER)
    with pytest.raises(ValueError):
        lean._adjust(scored, moves, [math.nan, 0.], lean.PICKER)


def test_union_matches_training_with_public_history(monkeypatch):
    pytest.importorskip('torch')
    from scripts import joint_union

    @dataclass
    class Obs(View):
        phase: str = 'actions'
        setup_index: int = 8

    road = {'type': 'build_road'}
    buy = {'type': 'buy_development'}
    view = Obs([road, buy, {'type': 'end_turn'}], ('estimated',))
    planner = object.__new__(lean.LeanPlanner)
    planner.model = planner._board_encoder = None
    planner.cfg = lean.PICKER
    planner._context = lean.replace(view, events=('public',))
    calls = []

    def score(model, obs, moves, *, encoder):
        calls.append((obs.setup_index, obs.events, moves))
        return [-1., 0.]

    def expand(root, moves, scores, policy, scorer, width, depth):
        assert root is view and scorer is planner and (width, depth) == (4, 5)
        assert moves == [road, buy] and scores == [-1., 0.]
        policy(lean.replace(root, events=root.events + ('simulation',)), moves)
        return None, [[], [road], [buy], [buy]], False

    monkeypatch.setattr(lean.native, 'model_scores', score)
    monkeypatch.setattr(lean, 'continuations', expand)
    monkeypatch.setattr(joint_union, 'continuations', expand)
    base = [[road]]
    actual = planner._extend(view, base)
    expected = joint_union.union_paths(view, base, ('public',), planner, planner._beam_scores, 4, 5)
    assert actual == expected == [[road], [buy]] and base == [[road]]
    assert calls == [(0, ('public',), [road, buy]), (0, ('public', 'simulation'), [road, buy])] * 2
    assert view.setup_index == 8 and view.events == ('estimated',)


@pytest.mark.skipif(sys.platform != 'darwin' or not all(
    (Path(__file__).resolve().parents[1] / 'checkpoints' / f'{stem}.npz').exists()
    for stem in ('u158', 'value_tiles_va_t12s', 'value_tiles_va_p1', 'value_tiles_va_t9')),
    reason='requires local release weights and Accelerate')
def test_native_release_choices_without_torch(tmp_path):
    subprocess.run([sys.executable, '-c', """
import sys
from pathlib import Path
from catan_ai.engine import Game
from catan_ai.observation import Observation
from scripts.vpto_perf_prod_lean import seat

for name in ('planner_hybrid_158k', 'planner_hybrid_158k_d12'):
    bot = seat(name, 7, build_dir=Path(sys.argv[1]))
    assert bot.admission_identity()['u158_accelerate']
    game = Game.new(list('abcd'), 42)
    for _ in range(100):
        if game.winner is not None:
            break
        player = game.current
        view = Observation.for_policy(game, player, bot)
        action = bot.choose(view, player)
        assert action in view.actions or action['type'] == 'offer_trade'
        game.apply(player, action)
    assert bot.prior_calls and bot.beam_calls
    assert 'torch' not in sys.modules
    bot.model.close()
""", str(tmp_path / 'native')], env={**os.environ, 'CATAN_ENGINE': 'python',
                                       'CATAN_PARAMETER_MODEL': str(Path(__file__).resolve().parents[1]
                                                                    / 'checkpoints/planner_parameter.json')},
                   cwd=Path(__file__).resolve().parents[1], check=True)


@pytest.mark.parametrize('d12', [False, True])
def test_active_only_keeps_p1_and_t12s(monkeypatch, tmp_path, d12):
    from hashlib import sha256
    from catan_ai import openhex_tuned as tuned, value_arms_serving as arms
    cls = lean._without_t9(d12)
    assert issubclass(cls, lean.LeanPlanner)
    if d12:
        assert cls.D1 and cls.D2
    stem = tmp_path / 'value_tiles_va_t9'
    meta = (arms.CHECKPOINTS / 'value_tiles_va_t9.meta.json').read_bytes()
    stem.with_suffix('.meta.json').write_bytes(meta)
    monkeypatch.setattr(arms, 'CHECKPOINTS', tmp_path)
    monkeypatch.setitem(arms.RELEASE_NPZ, 't9', sha256(b'pinned').hexdigest())
    seen = []

    def load(stem, pins, arm):
        seen.append(arm)
        return arm

    monkeypatch.setattr(tuned, '_load_pinned', load)
    monkeypatch.setattr(arms, '_load_pinned', load)
    monkeypatch.setattr(tuned, 'load_acceptance', lambda: {})
    monkeypatch.setattr(arms.AcceptanceOfferPlanner, '__init__', lambda self, rng: setattr(self, 'rng', rng))
    bot = object.__new__(cls)
    init = tuned.OpenHexTunedP1T12sPlanner.__init__
    with pytest.raises(FileNotFoundError):
        init(bot, 42)
    stem.with_suffix('.npz').write_bytes(b'changed')
    with pytest.raises(ValueError, match='T9 weights'):
        init(bot, 42)
    stem.with_suffix('.npz').write_bytes(b'pinned')
    seen.clear()
    init(bot, 42)
    assert seen == ['t12s', 'p1']
    assert (bot.net, bot.setup_net, bot.rng) == ('t12s', 'p1', 42)
    stem.with_suffix('.meta.json').write_bytes(meta + b' ')
    with pytest.raises(ValueError, match='T9 metadata'):
        init(bot, 42)
