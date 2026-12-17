"""Compare the offline offer input builder with the full clone-and-encode path."""

import pytest

from catan_ai import encoding as enc
from catan_ai.engine import Game, RESOURCES
from scripts.vpto_perf import offer_rows


@pytest.mark.parametrize('actor', range(4))
def test_offer_inputs(actor):
    np = pytest.importorskip('numpy')
    world = Game.new(list('abcd'), 42)
    for s, player in enumerate(world.players):
        for j, r in enumerate(RESOURCES):
            player.resources[r] = 2 + j + (0 if s == actor else (s + 1) / 7)
    before = [p.resources.copy() for p in world.players]
    a, b, c = RESOURCES[:3]
    offers = [(give, c, rec) for rec in reversed(range(4)) if rec != actor
              for give in ({a: 1}, {a: 2}, {a: 1, b: 1})]
    for candidates in ([], offers[:2], offers):
        ref = [enc.encode_world(world, actor)]
        ref.extend(enc.encode_world(world, s) for s in sorted({r for _, _, r in candidates}))
        for give, get, rec in candidates:
            child = world.clone()
            me, other = child.players[actor].resources, child.players[rec].resources
            for resource, count in give.items():
                me[resource] -= count
                other[resource] += count
            me[get] += 1
            other[get] -= 1
            ref.extend(enc.encode_world(child, s) for s in (actor, rec))
        got = offer_rows(world, actor, candidates)
        assert got.tobytes() == np.asarray(ref, np.float32).tobytes()
        assert before == [p.resources for p in world.players]


def test_offers_match_full_oracle_and_ignore_hidden_hands():
    from dataclasses import replace
    from types import SimpleNamespace

    np = pytest.importorskip('numpy')
    from catan_ai.observation import Observation
    from catan_ai.openhex_tuned import OpenHexTunedPlanner
    from catan_ai.unified_planner import UnifiedPlanner
    from scripts.value_heuristics_r16 import to_ranked
    from scripts.vpto_perf import ranked

    # A nonconstant value function with ties between recipients.
    def logits(rows):
        return np.asarray(rows, dtype=np.float32)[:, enc._OFF_PLAYERS + 11]

    class Planner:
        _gives = staticmethod(OpenHexTunedPlanner._gives)
        _world = UnifiedPlanner._world
        net = SimpleNamespace(logits=logits)
        _logits = staticmethod(logits)

    planner = Planner()
    game = Game.new(list('abcd'), 72)
    game.players[0].resources[RESOURCES[0]] = 2
    outputs = []
    for resource, card in ((RESOURCES[1], 'knight'), (RESOURCES[2], 'monopoly')):
        for player in game.players[1:]:
            player.resources = {r: 5 if r == resource else 0 for r in RESOURCES}
            player.development = [(card, 1)]
        view = replace(Observation.from_game(game, 0),
                       events=({'action': {'type': 'end_turn'}, 'seat': 0, 'counts': [2, 5, 5, 5]},))
        outputs.append(ranked(planner, view, 0))
        assert outputs[-1] == to_ranked(planner, view, 0)
    assert outputs[0] and outputs[0] == outputs[1]
    assert all(offer['recipient'] == 1 for _, offer in outputs[0])


def test_raw_row_digest_sees_hidden_middle_element():
    from scripts.vpto_perf_bench import row_digest

    np = pytest.importorskip('numpy')
    x = np.zeros(1324, dtype=np.float16)
    row = (42, 0, 'ours', x, 1)
    before = row_digest([row])
    x[650] = 1
    assert row_digest([row]) != before


def test_prior_bound_is_strict_and_compared_by_first_move():
    pytest.importorskip('torch')
    from scripts.vpto_perf_picker import decisive

    road = {'type': 'build_road', 'edge': (1, 2)}
    root = ([road], 1., None)
    assert decisive([root, ([], .84, None)], .15)
    assert not decisive([root, ([], .85, None)], .15)
    assert decisive([root, ([road, {'type': 'buy_development'}], .99, None)], .15)


def test_class_composition_preserves_devcard_and_placement():
    pytest.importorskip('torch')
    from catan_ai.devcard_planner import DevCardMixin
    from scripts.joint_rank import ServingPlanner
    from scripts.value_placement import ValuePlacementMixin
    from scripts.vpto_perf import OfferMixin
    from scripts.vpto_perf_picker import accelerated_class, LazyPicker

    class Stack(ValuePlacementMixin, DevCardMixin, ServingPlanner):
        pass

    cls = accelerated_class(Stack)
    assert cls._pick is DevCardMixin._pick
    assert cls.choose is ValuePlacementMixin.choose
    assert cls.ranked_offers is OfferMixin.ranked_offers
    assert cls.mro().index(DevCardMixin) < cls.mro().index(LazyPicker) < cls.mro().index(ServingPlanner)


@pytest.mark.parametrize('as_candidate', [True, False])
@pytest.mark.parametrize('declared', [True, False])
def test_benchmark_plugin_cannot_bypass_arena_admission(as_candidate, declared):
    from scripts import openhex_arena as cli
    from scripts.vpto_perf_bench import FAST

    seats = [FAST, 'ours:planner']
    if not as_candidate:
        seats.reverse()
    cfg = dict(role='dev', matchups=[dict(candidate=seats[0], opponents=[seats[1]] * 3)])
    if declared:
        cfg.update(tiles_dtype='float32', tiles_accel=True, tiles_qualification=dict(seed=1, games=1))
    with pytest.raises(cli.AdmissionRefused, match='benchmark.only'):
        cli.bind_tiles(cfg, environ={'CATAN_TILES_ACCEL': '1'}, trace=lambda *a: pytest.fail('unexpected trace'))


def test_prior_rounding_can_change_followed_continuation():
    import math
    pytest.importorskip('torch')
    from scripts.vpto_perf_picker import decisive

    road = {'type': 'build_road', 'edge': (1, 2)}
    peak = -.9375
    lower = math.nextafter(peak, -math.inf)
    cap = .125
    # A different first action supplies the highest prior. Equal penalties can round two continuations to a tie.
    assert lower - cap == peak - cap
    assert not decisive([([road], lower, None), ([road, {'type': 'buy_development'}], peak, None),
                         ([], -2., None)], cap)
